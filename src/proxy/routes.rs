//! OpenAI-compatible HTTP / SSE proxy routes built on Axum.

use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::header::{
    AUTHORIZATION, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE, HOST, ORIGIN, RETRY_AFTER,
};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, options, post};
use axum::{Json, Router};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use crate::config::ResolvedAuth;
use crate::supervisor::{
    ModelLease, OptimizeStartParams, Supervisor, SupervisorError, TimingsSample,
};

#[derive(Clone)]
pub struct ProxyState {
    pub supervisor: Arc<Supervisor>,
    pub client: reqwest::Client,
    auth: Arc<ResolvedAuth>,
}

impl ProxyState {
    pub fn new(supervisor: Arc<Supervisor>) -> anyhow::Result<Self> {
        let auth = supervisor.resolve_auth()?;
        Self::with_auth(supervisor, auth)
    }

    pub fn with_auth(supervisor: Arc<Supervisor>, auth: ResolvedAuth) -> anyhow::Result<Self> {
        // IMPORTANT: No overall request timeout — long generations and SSE streams must not be cut off.
        // Disable system proxies and redirects so prompts are never leaked off-host.
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            supervisor,
            client,
            auth: Arc::new(auth),
        })
    }
}

const DASHBOARD_HTML: &str = include_str!("../assets/dashboard.html");
const ADMIN_MAX_BODY_BYTES: usize = 1024 * 1024; // 1 MiB
const V1_MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (multimodal base64 payloads)
const DASHBOARD_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

pub fn build_router(state: ProxyState) -> Router {
    let admin_routes = Router::new()
        .route("/admin/status", get(admin_status_handler))
        .route("/admin/load", post(admin_load_handler))
        .route("/admin/unload", post(admin_unload_handler))
        .route(
            "/admin/calibration/reset",
            post(admin_calibration_reset_handler),
        )
        .route("/admin/profiles", get(admin_profiles_handler))
        .route("/admin/profiles/reset", post(admin_profiles_reset_handler))
        .route("/admin/predict", get(admin_predict_handler))
        .route("/admin/lock", post(admin_lock_handler))
        .route("/admin/unlock", post(admin_unlock_handler))
        .route("/admin/preset", post(admin_preset_handler))
        .route("/admin/models/rescan", post(admin_models_rescan_handler))
        .route(
            "/admin/discover/recommended",
            get(admin_discover_recommended_handler),
        )
        .route("/admin/discover/search", get(admin_discover_search_handler))
        .route(
            "/admin/discover/inspect",
            get(admin_discover_inspect_handler),
        )
        .route("/admin/downloads", get(admin_downloads_handler))
        .route(
            "/admin/downloads/start",
            post(admin_downloads_start_handler),
        )
        .route(
            "/admin/downloads/cancel",
            post(admin_downloads_cancel_handler),
        )
        .route("/admin/optimize/start", post(admin_optimize_start_handler))
        .route("/admin/optimize/status", get(admin_optimize_status_handler))
        .route(
            "/admin/optimize/cancel",
            post(admin_optimize_cancel_handler),
        )
        .layer(DefaultBodyLimit::max(ADMIN_MAX_BODY_BYTES));

    let v1_routes = Router::new()
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{model}", get(get_model_handler))
        .route(
            "/v1/chat/completions",
            post(proxy_completion_handler).options(v1_cors_preflight_handler),
        )
        .route(
            "/v1/completions",
            post(proxy_completion_handler).options(v1_cors_preflight_handler),
        )
        .route(
            "/v1/embeddings",
            post(proxy_completion_handler).options(v1_cors_preflight_handler),
        )
        .route(
            "/tokenize",
            post(proxy_completion_handler).options(v1_cors_preflight_handler),
        )
        .route("/v1/models", options(v1_cors_preflight_handler))
        .layer(DefaultBodyLimit::max(V1_MAX_BODY_BYTES));

    Router::new()
        .route("/", get(dashboard_handler))
        .route("/ui", get(ui_redirect_handler))
        .route("/health", get(health_handler))
        .merge(admin_routes)
        .merge(v1_routes)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .with_state(state)
}

async fn dashboard_handler() -> impl IntoResponse {
    (
        [
            (CONTENT_TYPE, "text/html; charset=utf-8"),
            (CACHE_CONTROL, "no-store"),
            (HeaderName::from_static("x-frame-options"), "DENY"),
            (HeaderName::from_static("x-content-type-options"), "nosniff"),
            (HeaderName::from_static("referrer-policy"), "no-referrer"),
            (
                HeaderName::from_static("content-security-policy"),
                DASHBOARD_CSP,
            ),
        ],
        Html(DASHBOARD_HTML),
    )
}

async fn ui_redirect_handler() -> Redirect {
    Redirect::temporary("/")
}

/// Constant-time comparison using fixed-length SHA-256 digests (does not leak secret length).
pub fn constant_time_eq(provided: &[u8], expected: &[u8]) -> bool {
    let provided_hash = Sha256::digest(provided);
    let expected_hash = Sha256::digest(expected);
    let mut diff: u8 = 0;
    for (pb, eb) in provided_hash.iter().zip(expected_hash.iter()) {
        diff |= pb ^ eb;
    }
    diff == 0
}

fn extract_auth_token(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth_val) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = auth_val.trim();
        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            let tok = trimmed[7..].trim();
            if !tok.is_empty() {
                return Some(tok);
            }
        }
    }
    if let Some(api_key_val) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let tok = api_key_val.trim();
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    None
}

fn parse_host_and_port(raw: &str) -> Option<(&str, Option<u16>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &trimmed[..=end + 1]; // includes brackets e.g. "[::1]"
        let after = &rest[end + 1..];
        if after.is_empty() {
            return Some((host, None));
        }
        let port_str = after.strip_prefix(':')?;
        let port: u16 = port_str.parse().ok()?;
        return if port > 0 {
            Some((host, Some(port)))
        } else {
            None
        };
    }
    match trimmed.rsplit_once(':') {
        Some((h, port_str)) if !h.contains(':') => {
            let port: u16 = port_str.parse().ok()?;
            if port > 0 {
                Some((h, Some(port)))
            } else {
                None
            }
        }
        _ => Some((trimmed, None)),
    }
}

fn is_allowed_loopback_host_name(host: &str) -> bool {
    host == "127.0.0.1" || host == "[::1]" || host.eq_ignore_ascii_case("localhost")
}

fn is_allowed_loopback_host_header(raw: &str) -> bool {
    parse_host_and_port(raw).is_some_and(|(h, _)| is_allowed_loopback_host_name(h))
}

fn is_allowed_loopback_origin(origin_raw: &str, host_header: Option<&str>) -> bool {
    let trimmed = origin_raw.trim();
    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("HTTP://"))
    else {
        return false;
    };
    if rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return false;
    }
    let Some((o_host, o_port)) = parse_host_and_port(rest) else {
        return false;
    };
    if !is_allowed_loopback_host_name(o_host) {
        return false;
    }
    if let Some(h_raw) = host_header {
        if let Some((_, Some(expected_port))) = parse_host_and_port(h_raw) {
            return o_port == Some(expected_port);
        }
    }
    true
}

fn is_json_content_type(raw: &str) -> bool {
    let media_type = raw.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

fn is_admin_json_post_route(path: &str) -> bool {
    matches!(
        path,
        "/admin/load"
            | "/admin/lock"
            | "/admin/preset"
            | "/admin/profiles/reset"
            | "/admin/downloads/start"
            | "/admin/downloads/cancel"
            | "/admin/optimize/start"
    )
}

fn has_non_empty_content_length(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .is_some_and(|n| n > 0)
}

fn check_csrf_headers(headers: &HeaderMap, method: &Method, path: &str) -> Option<Response> {
    if !matches!(
        *method,
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    ) {
        return None;
    }

    if let Some(sfs) = headers.get("sec-fetch-site") {
        let Ok(val) = sfs.to_str() else {
            return Some(openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "invalid Sec-Fetch-Site header".to_string(),
            ));
        };
        let lower = val.trim().to_ascii_lowercase();
        if lower != "same-origin" && lower != "none" {
            return Some(openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross-site request blocked by CSRF protection".to_string(),
            ));
        }
    }

    let host_header = headers.get(HOST).and_then(|v| v.to_str().ok());
    if let Some(origin) = headers.get(ORIGIN) {
        let Ok(origin_str) = origin.to_str() else {
            return Some(openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "invalid Origin header".to_string(),
            ));
        };
        if !is_allowed_loopback_origin(origin_str, host_header) {
            return Some(openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross-origin request blocked by CSRF protection".to_string(),
            ));
        }
    }

    if *method == Method::POST && is_admin_json_post_route(path) {
        if let Some(ct) = headers.get(CONTENT_TYPE) {
            let ok = ct.to_str().ok().is_some_and(is_json_content_type);
            if !ok {
                return Some(openai_error(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "invalid_request_error",
                    "Content-Type must be application/json".to_string(),
                ));
            }
        } else if has_non_empty_content_length(headers) {
            return Some(openai_error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                "Content-Type: application/json is required for JSON POST requests".to_string(),
            ));
        }
    }

    None
}

async fn auth_middleware(State(state): State<ProxyState>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if path == "/health" {
        return next.run(req).await;
    }

    let is_ui = path == "/" || path == "/ui";
    let is_admin = path == "/admin" || path.starts_with("/admin/");
    let is_v1 = path == "/v1" || path.starts_with("/v1/") || path == "/tokenize";
    let is_loopback_bind =
        crate::config::is_loopback_host(&state.supervisor.app_config().server.host);

    // DNS Rebinding protection: validate Host header on loopback/local-protected routes.
    if (is_ui || is_admin || is_v1) && (state.auth.admin_localhost_only || is_loopback_bind) {
        if let Some(host_val) = req.headers().get(HOST) {
            let ok = host_val
                .to_str()
                .ok()
                .is_some_and(is_allowed_loopback_host_header);
            if !ok {
                return openai_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "invalid Host header (blocked against DNS rebinding)".to_string(),
                );
            }
        }
    }

    if is_ui {
        if state.auth.admin_localhost_only {
            // Fail closed: reject dashboard HTML when ConnectInfo<SocketAddr> is missing or non-loopback.
            let is_loopback = req
                .extensions()
                .get::<ConnectInfo<SocketAddr>>()
                .is_some_and(|ConnectInfo(addr)| addr.ip().to_canonical().is_loopback());
            if !is_loopback {
                return openai_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "Web UI is restricted to loopback addresses".to_string(),
                );
            }
        }
        return next.run(req).await;
    }

    if is_admin {
        if state.auth.admin_localhost_only {
            if req.headers().contains_key("x-forwarded-for")
                || req.headers().contains_key("forwarded")
            {
                return openai_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "forwarded proxy headers are rejected on localhost-only admin endpoints"
                        .to_string(),
                );
            }
            // Fail closed: reject /admin/* when ConnectInfo<SocketAddr> is missing or non-loopback.
            let is_loopback = req
                .extensions()
                .get::<ConnectInfo<SocketAddr>>()
                .is_some_and(|ConnectInfo(addr)| addr.ip().to_canonical().is_loopback());
            if !is_loopback {
                return openai_error(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "admin endpoints are restricted to loopback addresses".to_string(),
                );
            }
        }

        if let Some(resp) = check_csrf_headers(req.headers(), req.method(), path) {
            return resp;
        }

        let expected = state
            .auth
            .admin_api_key
            .as_deref()
            .or(state.auth.api_key.as_deref());
        if let Some(secret) = expected {
            let ok = extract_auth_token(req.headers())
                .is_some_and(|tok| constant_time_eq(tok.as_bytes(), secret.as_bytes()));
            if !ok {
                return openai_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "invalid or missing API key for admin endpoint".to_string(),
                );
            }
        }
    } else if is_v1 {
        if *req.method() == Method::OPTIONS {
            return next.run(req).await;
        }
        if state.auth.api_key.is_none() {
            if let Some(resp) = check_csrf_headers(req.headers(), req.method(), path) {
                return resp;
            }
        }
        if let Some(secret) = state.auth.api_key.as_deref() {
            let ok = extract_auth_token(req.headers())
                .is_some_and(|tok| constant_time_eq(tok.as_bytes(), secret.as_bytes()));
            if !ok {
                return openai_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "invalid or missing API key".to_string(),
                );
            }
        }
    }

    next.run(req).await
}

#[derive(Debug, Default, Deserialize)]
struct LoadQuery {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct UnloadQuery {
    #[serde(default)]
    force: bool,
}

#[derive(Debug, Default, Deserialize)]
struct CalibrationResetQuery {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ProfileResetQuery {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PredictQuery {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct LockParams {
    #[serde(default)]
    minutes: Option<u64>,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PresetQuery {
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    unload_active: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct DiscoverSearchQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct DiscoverInspectQuery {
    #[serde(default)]
    repo: Option<String>,
    #[serde(default)]
    probe_top: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct DownloadCancelRequest {
    id: String,
    #[serde(default)]
    cleanup: bool,
}

async fn admin_models_rescan_handler(State(state): State<ProxyState>) -> Response {
    match state.supervisor.rescan_models().await {
        Ok(summary) => {
            Json(serde_json::to_value(summary).unwrap_or_else(|e| json!({"error": e.to_string()})))
                .into_response()
        }
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("local rescan failed: {e:#}"),
        ),
    }
}

async fn admin_discover_recommended_handler(State(state): State<ProxyState>) -> Response {
    let vram = Arc::clone(state.supervisor.vram_provider());
    let gpu_idx = state.supervisor.app_config().solver.gpu_index;
    let hw = tokio::task::spawn_blocking(move || {
        crate::hardware::HardwareProfile::collect(
            vram.as_ref(),
            &crate::host::RealHostTelemetry,
            gpu_idx,
        )
    })
    .await;
    let (gpu_name, tier) = match hw {
        Ok(profile) => (
            profile.selected_gpu().map(|g| g.name.clone()),
            profile.primary_vram_tier(),
        ),
        Err(_) => (None, crate::hardware::VramTier::CpuOnly),
    };
    let models = crate::discovery::curated_recommendations(tier);
    let dl_snap = state.supervisor.downloader().snapshot().await;
    Json(json!({
        "gpu_name": gpu_name,
        "vram_tier": tier,
        "vram_tier_label": tier.display_label(),
        "download_dir_configured": dl_snap.download_dir_configured,
        "free_disk_bytes": dl_snap.free_disk_bytes,
        "scan_dirs_count": state.supervisor.catalog().scan_dirs().len(),
        "models": models,
    }))
    .into_response()
}

async fn admin_discover_search_handler(
    State(state): State<ProxyState>,
    Query(query): Query<DiscoverSearchQuery>,
) -> Response {
    let q = query.q.unwrap_or_default();
    let limit = query.limit.unwrap_or(15).clamp(1, 50);
    match state.supervisor.hf_client().search_models(&q, limit).await {
        Ok(repos) => Json(json!({
            "query": q,
            "count": repos.len(),
            "repos": repos,
        }))
        .into_response(),
        Err(e) => openai_error(StatusCode::BAD_GATEWAY, "upstream_error", format!("{e:#}")),
    }
}

async fn admin_discover_inspect_handler(
    State(state): State<ProxyState>,
    Query(query): Query<DiscoverInspectQuery>,
) -> Response {
    let Some(repo) = query
        .repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing required query parameter 'repo'".to_string(),
        );
    };
    if let Err(e) = crate::discovery::huggingface::validate_repo_id(repo) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        );
    }

    let probe_top = query.probe_top.unwrap_or(4).min(12);
    let vram = Arc::clone(state.supervisor.vram_provider());
    let solver_cfg = state.supervisor.app_config().solver.clone();
    let gpu_idx = solver_cfg.gpu_index;
    let hw = match tokio::task::spawn_blocking(move || {
        crate::hardware::HardwareProfile::collect(
            vram.as_ref(),
            &crate::host::RealHostTelemetry,
            gpu_idx,
        )
    })
    .await
    {
        Ok(h) => h,
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("hardware probe failed: {e}"),
            );
        }
    };
    let history = state.supervisor.profile_store().history_snapshot();
    match state
        .supervisor
        .hf_client()
        .inspect_repo(repo, probe_top, &hw, &solver_cfg, &history)
        .await
    {
        Ok(res) => {
            Json(serde_json::to_value(res).unwrap_or_else(|e| json!({"error": e.to_string()})))
                .into_response()
        }
        Err(e) => openai_error(StatusCode::BAD_GATEWAY, "upstream_error", format!("{e:#}")),
    }
}

async fn admin_downloads_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let snap = state.supervisor.downloader().snapshot().await;
    Json(serde_json::to_value(snap).unwrap_or_else(|e| json!({"error": e.to_string()})))
}

async fn admin_downloads_start_handler(State(state): State<ProxyState>, body: Bytes) -> Response {
    let req: crate::discovery::DownloadStartRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON body for /admin/downloads/start: {e}"),
            );
        }
    };
    let repo = req.repo.trim();
    let quant = req.quant.trim();
    if let Err(e) = crate::discovery::huggingface::validate_repo_id(repo) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        );
    }
    if quant.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "field 'quant' must not be empty".to_string(),
        );
    }
    if state.supervisor.downloader().download_dir().is_none() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "configuration_error",
            "download_dir is not configured; set [discovery] download_dir or scan_dirs in config.toml".to_string(),
        );
    }

    let (quants, mmprojs) = match state.supervisor.hf_client().fetch_repo_tree(repo).await {
        Ok(t) => t,
        Err(e) => {
            return openai_error(StatusCode::BAD_GATEWAY, "upstream_error", format!("{e:#}"));
        }
    };
    let Some(matched_quant) = quants
        .into_iter()
        .find(|q| q.quant_name.eq_ignore_ascii_case(quant))
    else {
        return openai_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("quant '{quant}' not found in repository '{repo}'"),
        );
    };
    let mut files = matched_quant.files;
    if req.include_mmproj {
        let selected = match req
            .mmproj_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(mp) => mmprojs
                .into_iter()
                .find(|m| m.path == mp || m.filename == mp),
            None => mmprojs.into_iter().next(),
        };
        if let Some(mp) = selected {
            files.push(mp);
        }
    }

    match state.supervisor.downloader().enqueue(
        repo.to_string(),
        matched_quant.quant_name,
        files,
        req.include_mmproj,
        None,
    ) {
        Ok(job) => (
            StatusCode::ACCEPTED,
            Json(serde_json::to_value(job).unwrap_or_else(|e| json!({"error": e.to_string()}))),
        )
            .into_response(),
        Err(e) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        ),
    }
}

async fn admin_downloads_cancel_handler(State(state): State<ProxyState>, body: Bytes) -> Response {
    let req: DownloadCancelRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON body for /admin/downloads/cancel: {e}"),
            );
        }
    };
    match state
        .supervisor
        .downloader()
        .cancel(req.id.trim(), req.cleanup)
    {
        Ok(job) => {
            Json(serde_json::to_value(job).unwrap_or_else(|e| json!({"error": e.to_string()})))
                .into_response()
        }
        Err(e) => openai_error(StatusCode::NOT_FOUND, "not_found", format!("{e:#}")),
    }
}

async fn admin_optimize_start_handler(State(state): State<ProxyState>, body: Bytes) -> Response {
    let params: OptimizeStartParams = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON body for /admin/optimize/start: {e}"),
            );
        }
    };
    if params.model.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "field 'model' must not be empty".to_string(),
        );
    }
    match state.supervisor.start_optimization(params).await {
        Ok(report) => (
            StatusCode::ACCEPTED,
            Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()}))),
        )
            .into_response(),
        Err(err) => map_supervisor_error(err),
    }
}

async fn admin_optimize_status_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let snap = state.supervisor.optimization_status();
    Json(serde_json::to_value(snap).unwrap_or_else(|e| json!({"error": e.to_string()})))
}

async fn admin_optimize_cancel_handler(State(state): State<ProxyState>) -> Response {
    match state.supervisor.cancel_optimization() {
        Ok(report) => (
            StatusCode::ACCEPTED,
            Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()}))),
        )
            .into_response(),
        Err(err) => map_supervisor_error(err),
    }
}

async fn admin_preset_handler(
    State(state): State<ProxyState>,
    Query(query): Query<PresetQuery>,
    body: Bytes,
) -> Response {
    let trimmed = body.trim_ascii();
    let mut preset_specified = false;
    let mut preset_id: Option<String> = None;
    let mut unload_active: Option<bool> = None;

    if !trimmed.is_empty() {
        let val: serde_json::Value = match serde_json::from_slice(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid JSON body for /admin/preset: {e}"),
                );
            }
        };
        let Some(obj) = val.as_object() else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "JSON body for /admin/preset must be an object".to_string(),
            );
        };
        if let Some(p) = obj.get("preset") {
            preset_specified = true;
            if p.is_null() {
                preset_id = None;
            } else if let Some(s) = p.as_str() {
                preset_id = Some(s.to_string());
            } else {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "field 'preset' must be a string or null".to_string(),
                );
            }
        }
        if let Some(u) = obj.get("unload_active") {
            match u.as_bool() {
                Some(b) => unload_active = Some(b),
                None => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "field 'unload_active' must be a boolean".to_string(),
                    );
                }
            }
        }
    }

    if !preset_specified {
        if let Some(q_preset) = query.preset {
            preset_specified = true;
            preset_id = Some(q_preset);
        }
    }
    if !preset_specified {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing 'preset' parameter (pass JSON {\"preset\": \"...\"} or query ?preset=...)"
                .to_string(),
        );
    }

    let should_unload = unload_active.or(query.unload_active).unwrap_or(true);
    match state.supervisor.set_preset(preset_id, should_unload).await {
        Ok(report) => {
            Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
                .into_response()
        }
        Err(err) => map_supervisor_error(err),
    }
}

async fn admin_status_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let sup = Arc::clone(&state.supervisor);
    let mut status = tokio::task::spawn_blocking(move || sup.admin_status())
        .await
        .unwrap_or_else(|_| state.supervisor.admin_status());
    status.security.auth_enabled =
        state.auth.api_key.is_some() || state.auth.admin_api_key.is_some();
    status.security.admin_localhost_only = state.auth.admin_localhost_only;
    Json(serde_json::to_value(status).unwrap_or_else(|e| json!({"error": e.to_string()})))
}

async fn admin_load_handler(
    State(state): State<ProxyState>,
    Query(query): Query<LoadQuery>,
    body: Bytes,
) -> Response {
    let trimmed = body.trim_ascii();
    let mut model_id: Option<String> = None;

    if !trimmed.is_empty() {
        let val: serde_json::Value = match serde_json::from_slice(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid JSON body for /admin/load: {e}"),
                );
            }
        };
        let Some(obj) = val.as_object() else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "JSON body for /admin/load must be an object".to_string(),
            );
        };
        if let Some(m) = obj.get("model") {
            match m.as_str() {
                Some(s) => model_id = Some(s.trim().to_string()),
                None => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "field 'model' must be a string".to_string(),
                    );
                }
            }
        }
    }

    if model_id.as_deref().is_none_or(str::is_empty) {
        model_id = query.model.map(|s| s.trim().to_string());
    }

    let Some(model_id) = model_id.filter(|s| !s.is_empty()) else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing 'model' parameter (pass JSON {\"model\": \"...\"} or query ?model=...)"
                .to_string(),
        );
    };

    match state.supervisor.check_manual_load(&model_id) {
        Ok(true) => (
            StatusCode::OK,
            Json(json!({
                "status": "already_ready",
                "model": model_id,
            })),
        )
            .into_response(),
        Ok(false) => {
            let sup = Arc::clone(&state.supervisor);
            let model_task = model_id.clone();
            tokio::spawn(async move {
                match sup.acquire_with_options(&model_task, false).await {
                    Ok(lease) => {
                        drop(lease);
                    }
                    Err(err) => {
                        warn!(model = %model_task, error = %err, "background /admin/load failed");
                    }
                }
            });
            (
                StatusCode::ACCEPTED,
                Json(json!({
                    "status": "loading",
                    "model": model_id,
                })),
            )
                .into_response()
        }
        Err(err) => map_supervisor_error(err),
    }
}

async fn admin_unload_handler(
    State(state): State<ProxyState>,
    Query(query): Query<UnloadQuery>,
) -> Json<serde_json::Value> {
    let report = state.supervisor.manual_unload(query.force).await;
    Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
}

async fn admin_calibration_reset_handler(
    State(state): State<ProxyState>,
    Query(query): Query<CalibrationResetQuery>,
) -> Json<serde_json::Value> {
    let target = query
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let report = state.supervisor.reset_calibration(target).await;
    Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
}

async fn admin_profiles_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let profiles = state.supervisor.list_profiles_status();
    Json(json!({
        "profiles": profiles,
    }))
}

async fn admin_predict_handler(
    State(state): State<ProxyState>,
    Query(query): Query<PredictQuery>,
) -> Response {
    let Some(model_id) = query
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing required query parameter 'model'".to_string(),
        );
    };

    match state.supervisor.predict_model_async(model_id).await {
        Ok(report) => {
            Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
                .into_response()
        }
        Err(err) => map_supervisor_error(err),
    }
}

async fn admin_profiles_reset_handler(
    State(state): State<ProxyState>,
    Query(query): Query<ProfileResetQuery>,
    body: Bytes,
) -> Response {
    let trimmed = body.trim_ascii();
    let mut model_id: Option<String> = None;
    if !trimmed.is_empty() {
        let val: serde_json::Value = match serde_json::from_slice(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid JSON body for /admin/profiles/reset: {e}"),
                );
            }
        };
        let Some(obj) = val.as_object() else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "JSON body for /admin/profiles/reset must be an object".to_string(),
            );
        };
        if let Some(m) = obj.get("model") {
            if m.is_null() {
                model_id = None;
            } else if let Some(s) = m.as_str() {
                let s = s.trim();
                if !s.is_empty() {
                    model_id = Some(s.to_string());
                }
            } else {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "field 'model' must be a string or null".to_string(),
                );
            }
        }
    }
    if model_id.is_none() {
        model_id = query
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
    }
    let report = state.supervisor.reset_profiles(model_id.as_deref()).await;
    Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
        .into_response()
}

async fn admin_lock_handler(
    State(state): State<ProxyState>,
    Query(query): Query<LockParams>,
    body: Bytes,
) -> Response {
    let trimmed = body.trim_ascii();
    let json_params: LockParams = if trimmed.is_empty() {
        LockParams::default()
    } else {
        match serde_json::from_slice(trimmed) {
            Ok(p) => p,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid JSON body for /admin/lock: {e}"),
                );
            }
        }
    };

    let minutes = json_params.minutes.or(query.minutes);
    let reason = json_params.reason.or(query.reason);
    let report = state.supervisor.manual_lock(minutes, reason).await;
    Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
        .into_response()
}

async fn admin_unlock_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let status = state.supervisor.manual_unlock().await;
    Json(json!({
        "state": status.state_label(),
        "locked": status.locked,
        "mode": status.mode,
        "reasons": status.reasons,
        "cooldown_remaining_sec": status.cooldown_remaining_sec,
        "expires_in_sec": status.expires_in_sec,
    }))
}

#[derive(Serialize)]
struct OpenAiModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
    }))
}

async fn v1_cors_preflight_handler(headers: HeaderMap) -> Response {
    let host_header = headers.get(HOST).and_then(|v| v.to_str().ok());
    let origin_val = headers.get(ORIGIN).and_then(|v| v.to_str().ok());
    if let Some(origin) = origin_val {
        if !is_allowed_loopback_origin(origin, host_header) {
            return openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "CORS preflight rejected for non-loopback Origin".to_string(),
            );
        }
    }
    let mut resp = Response::builder().status(StatusCode::NO_CONTENT);
    if let Some(h) = resp.headers_mut() {
        if let Some(origin) = origin_val {
            if let Ok(hv) = HeaderValue::from_str(origin) {
                h.insert(HeaderName::from_static("access-control-allow-origin"), hv);
            }
        }
        h.insert(
            HeaderName::from_static("access-control-allow-methods"),
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        h.insert(
            HeaderName::from_static("access-control-allow-headers"),
            HeaderValue::from_static("Content-Type, Authorization, X-Api-Key, X-Force-Load"),
        );
        h.insert(
            HeaderName::from_static("access-control-max-age"),
            HeaderValue::from_static("600"),
        );
        h.insert(
            HeaderName::from_static("vary"),
            HeaderValue::from_static("Origin"),
        );
    }
    resp.body(Body::empty())
        .unwrap_or_else(|_| StatusCode::NO_CONTENT.into_response())
}

async fn get_model_handler(
    State(state): State<ProxyState>,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    let exists = state
        .supervisor
        .model_profiles()
        .into_iter()
        .any(|m| m.id == model_id);
    if exists {
        Json(OpenAiModelObject {
            id: model_id,
            object: "model",
            created: 0,
            owned_by: "local",
        })
        .into_response()
    } else {
        openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("model '{model_id}' not found"),
        )
    }
}

async fn list_models_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let data: Vec<OpenAiModelObject> = state
        .supervisor
        .model_profiles()
        .into_iter()
        .map(|m| OpenAiModelObject {
            id: m.id.clone(),
            object: "model",
            created: 0,
            owned_by: "local",
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

async fn proxy_completion_handler(
    State(state): State<ProxyState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON body: {e}"),
            );
        }
    };

    let active_fallback_model = if uri.path() == "/tokenize" {
        state.supervisor.active_state().await.map(|s| s.model_id)
    } else {
        None
    };
    let Some(model_id) = parsed
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or(active_fallback_model)
    else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing required string field 'model'".to_string(),
        );
    };
    let model_id = model_id.as_str();

    let force_load = headers
        .get("x-force-load")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("true"));

    // Detach model acquisition from the HTTP request lifecycle so a client disconnect or short
    // timeout during a cold start does not drop the load future or leave state stuck in `loading`.
    // Game Lock, /admin/lock, /admin/unload, and graceful shutdown still cancel it via `cancel_tx`.
    let sup = Arc::clone(&state.supervisor);
    let model_id_owned = model_id.to_string();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let res = sup.acquire_with_options(&model_id_owned, force_load).await;
        let _ = tx.send(res);
    });

    let lease = match rx.await {
        Ok(Ok(l)) => l,
        Ok(Err(err)) => return map_supervisor_error(err),
        Err(_) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("background model load task exited unexpectedly for '{model_id}'"),
            );
        }
    };

    let path = uri.path();
    let target_url = format!("{}{}", lease.base_url(), path);
    debug!(model = %model_id, url = %target_url, "forwarding request to backend");

    let mut req = state.client.post(&target_url).body(body);
    if let Some(ct) = headers.get(CONTENT_TYPE) {
        req = req.header(CONTENT_TYPE, ct);
    } else {
        req = req.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }

    // Forward only the Accept header; attach the supervisor's ephemeral backend key if set.
    if let Some(accept) = headers.get("accept") {
        req = req.header("accept", accept);
    }
    if let Some(backend_key) = lease.api_key() {
        if let Ok(mut hv) = HeaderValue::from_str(&format!("Bearer {backend_key}")) {
            hv.set_sensitive(true);
            req = req.header(AUTHORIZATION, hv);
        }
    }

    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(e) => {
            warn!(model = %model_id, url = %target_url, error = %e, "upstream backend error");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "bad_gateway",
                format!("failed to reach backend for model '{model_id}'"),
            );
        }
    };

    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream.headers().get(CONTENT_TYPE).cloned();
    let is_sse = content_type
        .as_ref()
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"));

    let mut resp_headers = HeaderMap::new();
    if let Some(ct) = content_type {
        resp_headers.insert(CONTENT_TYPE, ct);
    }
    if is_sse {
        resp_headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        // Move `ModelLease` and streaming `SseTimingsInspector` into the stream wrapper so chunks
        // pass through with zero added buffering/latency while capturing final `timings`.
        let stream = LeaseStream {
            inner: Box::pin(upstream.bytes_stream()),
            _lease: lease,
            supervisor: Arc::clone(&state.supervisor),
            model_id: model_id.to_string(),
            timings: SseTimingsInspector::new(),
            timings_recorded: false,
        };

        let mut response = Response::builder().status(status);
        if let Some(h) = response.headers_mut() {
            *h = resp_headers;
        }
        return response
            .body(Body::from_stream(stream))
            .unwrap_or_else(|e| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("failed to construct proxy response: {e}"),
                )
            });
    }

    // Non-streaming response: inspect exact JSON body for `timings` without altering bytes.
    let resp_bytes = match upstream.bytes().await {
        Ok(b) => b,
        Err(e) => {
            warn!(model = %model_id, url = %target_url, error = %e, "failed reading upstream body");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "bad_gateway",
                format!("failed reading backend response for model '{model_id}'"),
            );
        }
    };
    if let Some(sample) = extract_timings_from_json_bytes(&resp_bytes) {
        state
            .supervisor
            .record_timings_async(model_id, sample)
            .await;
    }
    drop(lease);

    let mut response = Response::builder().status(status);
    if let Some(h) = response.headers_mut() {
        *h = resp_headers;
    }
    response.body(Body::from(resp_bytes)).unwrap_or_else(|e| {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("failed to construct proxy response: {e}"),
        )
    })
}

/// Extracts `timings` (`prompt_per_second`, `predicted_per_second`, `predicted_n`) from a JSON value.
pub fn extract_timings_from_value(v: &serde_json::Value) -> Option<TimingsSample> {
    let t = v.get("timings")?;
    let prompt_per_second = t.get("prompt_per_second").and_then(|x| x.as_f64());
    let predicted_per_second = t.get("predicted_per_second").and_then(|x| x.as_f64());
    let prompt_n = t
        .get("prompt_n")
        .and_then(|x| x.as_u64())
        .or_else(|| {
            v.get("usage")
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|x| x.as_u64())
        })
        .and_then(|n| u32::try_from(n).ok());
    let predicted_n = t
        .get("predicted_n")
        .and_then(|x| x.as_u64())
        .or_else(|| {
            v.get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|x| x.as_u64())
        })
        .and_then(|n| u32::try_from(n).ok());
    if prompt_per_second.is_none()
        && predicted_per_second.is_none()
        && prompt_n.is_none()
        && predicted_n.is_none()
    {
        return None;
    }
    Some(TimingsSample {
        prompt_per_second,
        predicted_per_second,
        prompt_n,
        predicted_n,
    })
}

pub fn extract_timings_from_json_bytes(bytes: &[u8]) -> Option<TimingsSample> {
    if !contains_subslice(bytes, b"\"timings\"") {
        return None;
    }
    let val: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    extract_timings_from_value(&val)
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

const MAX_SSE_LINE_BUF: usize = 64 * 1024;

/// Streaming SSE line inspector that extracts `timings` from `data: {...}` lines
/// across arbitrary TCP chunk boundaries without buffering the full response.
#[derive(Debug, Default)]
pub struct SseTimingsInspector {
    line_buf: Vec<u8>,
    overflowed: bool,
    latest: Option<TimingsSample>,
}

impl SseTimingsInspector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &[u8]) {
        let mut start = 0usize;
        for (i, &b) in chunk.iter().enumerate() {
            if b == b'\n' {
                let segment = &chunk[start..i];
                if self.line_buf.is_empty() && !self.overflowed {
                    self.inspect_line(segment);
                } else {
                    if !self.overflowed && self.line_buf.len() + segment.len() <= MAX_SSE_LINE_BUF {
                        self.line_buf.extend_from_slice(segment);
                        let line = std::mem::take(&mut self.line_buf);
                        self.inspect_line(&line);
                        self.line_buf = line;
                    }
                    self.line_buf.clear();
                    self.overflowed = false;
                }
                start = i + 1;
            }
        }
        let tail = &chunk[start..];
        if !tail.is_empty() && !self.overflowed {
            if self.line_buf.len() + tail.len() <= MAX_SSE_LINE_BUF {
                self.line_buf.extend_from_slice(tail);
            } else {
                self.line_buf.clear();
                self.overflowed = true;
            }
        }
    }

    pub fn finish(&mut self) -> Option<TimingsSample> {
        if !self.line_buf.is_empty() && !self.overflowed {
            let line = std::mem::take(&mut self.line_buf);
            self.inspect_line(&line);
        }
        self.line_buf.clear();
        self.overflowed = false;
        self.latest
    }

    fn inspect_line(&mut self, raw: &[u8]) {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        let Some(rest) = line.strip_prefix(b"data:") else {
            return;
        };
        let payload = rest.trim_ascii();
        if payload.is_empty() || payload == b"[DONE]" {
            return;
        }
        if let Some(sample) = extract_timings_from_json_bytes(payload) {
            self.latest = Some(sample);
        }
    }
}

/// Wraps an upstream SSE byte stream while holding the `ModelLease` RAII guard.
/// Dropping this stream (EOF or client disconnect) drops both the upstream response
/// (cancelling generation) and the `ModelLease` (decrementing `active_requests`).
struct LeaseStream<S> {
    inner: Pin<Box<S>>,
    _lease: ModelLease,
    supervisor: Arc<Supervisor>,
    model_id: String,
    timings: SseTimingsInspector,
    timings_recorded: bool,
}

impl<S, E> Stream for LeaseStream<S>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    type Item = Result<Bytes, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let res = self.inner.as_mut().poll_next(cx);
        match &res {
            Poll::Ready(Some(Ok(chunk))) => {
                self.timings.feed(chunk);
            }
            Poll::Ready(None) => {
                self.flush_timings();
            }
            _ => {}
        }
        res
    }
}

impl<S> LeaseStream<S> {
    fn flush_timings(&mut self) {
        if self.timings_recorded {
            return;
        }
        self.timings_recorded = true;
        if let Some(sample) = self.timings.finish() {
            self.supervisor.record_timings(&self.model_id, sample);
        }
    }
}

impl<S> Drop for LeaseStream<S> {
    fn drop(&mut self) {
        self.flush_timings();
    }
}

fn openai_error(status: StatusCode, err_type: &str, message: String) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": err_type,
            }
        })),
    )
        .into_response()
}

fn map_supervisor_error(err: SupervisorError) -> Response {
    match err {
        SupervisorError::ModelNotFound(msg) => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("model '{msg}' not found"),
        ),
        SupervisorError::InvalidPreset(msg) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("unknown preset '{msg}'"),
        ),
        SupervisorError::GpuLocked(info) => {
            let mut resp = (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": info.message(),
                        "type": "gpu_locked",
                        "code": "gpu_locked",
                        "mode": info.mode.as_str(),
                        "reasons": info.reasons,
                    }
                })),
            )
                .into_response();
            if let Ok(val) = HeaderValue::from_str(&info.retry_after_sec.max(1).to_string()) {
                resp.headers_mut().insert(RETRY_AFTER, val);
            }
            resp
        }
        SupervisorError::OptimizingInProgress { model_id } => {
            let mut resp = (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": format!("Model optimization in progress for '{model_id}'"),
                        "type": "optimizing_in_progress",
                        "code": "optimizing_in_progress",
                    }
                })),
            )
                .into_response();
            resp.headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from_static("15"));
            resp
        }
        SupervisorError::Busy { reason } => openai_error(StatusCode::CONFLICT, "conflict", reason),
        SupervisorError::Cancelled { .. } => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "backend_unavailable",
            err.to_string(),
        ),
        SupervisorError::InsufficientVram { .. } => openai_error(
            StatusCode::INSUFFICIENT_STORAGE,
            "insufficient_vram",
            err.to_string(),
        ),
        SupervisorError::BackendStartFailed { .. } | SupervisorError::BackendTimeout { .. } => {
            openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "backend_unavailable",
                err.to_string(),
            )
        }
        SupervisorError::MetadataError { .. } | SupervisorError::GpuError(_) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            err.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_timings_from_non_stream_json() {
        let body = br#"{
            "id": "cmpl-1",
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "timings": {
                "prompt_n": 18,
                "prompt_per_second": 487.5,
                "predicted_n": 64,
                "predicted_per_second": 58.25
            }
        }"#;
        let t = extract_timings_from_json_bytes(body).expect("expected timings");
        assert_eq!(t.prompt_per_second, Some(487.5));
        assert_eq!(t.predicted_per_second, Some(58.25));
        assert_eq!(t.predicted_n, Some(64));
    }

    #[test]
    fn parses_timings_from_split_sse_chunks_without_buffering_whole_stream() {
        let mut inspector = SseTimingsInspector::new();
        inspector.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n");
        inspector.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}],\"timi");
        inspector.feed(b"ngs\":{\"prompt_per_second\":310.0,\"predicted_per_second\":46.4,\"predicted_n\":48}}\r\n\n");
        inspector.feed(b"data: [DONE]\n\n");

        let t = inspector.finish().expect("expected SSE timings");
        assert_eq!(t.prompt_per_second, Some(310.0));
        assert_eq!(t.predicted_per_second, Some(46.4));
        assert_eq!(t.predicted_n, Some(48));
    }

    #[test]
    fn handles_trailing_sse_line_without_newline() {
        let mut inspector = SseTimingsInspector::new();
        inspector.feed(br#"data: {"timings":{"prompt_per_second":120.5,"predicted_per_second":33.3,"predicted_n":40}}"#);
        let t = inspector.finish().expect("expected trailing line timings");
        assert_eq!(t.predicted_per_second, Some(33.3));
        assert_eq!(t.predicted_n, Some(40));
    }
}
