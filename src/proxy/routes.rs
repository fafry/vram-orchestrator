//! OpenAI-compatible HTTP / SSE proxy routes built on Axum.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{debug, warn};

use crate::supervisor::{ModelLease, Supervisor, SupervisorError, TimingsSample};

#[derive(Clone)]
pub struct ProxyState {
    pub supervisor: Arc<Supervisor>,
    pub client: reqwest::Client,
}

impl ProxyState {
    pub fn new(supervisor: Arc<Supervisor>) -> anyhow::Result<Self> {
        // IMPORTANT: No overall request timeout — long generations and SSE streams must not be cut off.
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self { supervisor, client })
    }
}

pub fn build_router(state: ProxyState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/admin/status", get(admin_status_handler))
        .route("/admin/unload", post(admin_unload_handler))
        .route("/admin/calibration/reset", post(admin_calibration_reset_handler))
        .route("/admin/lock", post(admin_lock_handler))
        .route("/admin/unlock", post(admin_unlock_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/chat/completions", post(proxy_completion_handler))
        .route("/v1/completions", post(proxy_completion_handler))
        .with_state(state)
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
struct LockParams {
    #[serde(default)]
    minutes: Option<u64>,
    #[serde(default)]
    reason: Option<String>,
}

async fn admin_status_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let status = state.supervisor.admin_status();
    Json(serde_json::to_value(status).unwrap_or_else(|e| json!({"error": e.to_string()})))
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
    let report = state.supervisor.reset_calibration(target);
    Json(serde_json::to_value(report).unwrap_or_else(|e| json!({"error": e.to_string()})))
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

async fn health_handler(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let active = state.supervisor.active_state().await;
    Json(json!({
        "status": "ok",
        "active_model": active.as_ref().map(|a| &a.model_id),
        "active_requests": active.as_ref().map(|a| a.active_requests).unwrap_or(0),
        "backend": active.as_ref().map(|a| &a.backend),
        "port": active.as_ref().map(|a| a.port),
    }))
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

    let Some(model_id) = parsed
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing required string field 'model'".to_string(),
        );
    };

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

    // Forward only the Accept header; Authorization is intentionally not forwarded to the local
    // llama-server (reserved for orchestrator api_key authentication in v0.4.0).
    if let Some(accept) = headers.get("accept") {
        req = req.header("accept", accept);
    }

    let upstream = match req.send().await {
        Ok(resp) => resp,
        Err(e) => {
            warn!(model = %model_id, url = %target_url, error = %e, "upstream backend error");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "bad_gateway",
                format!("failed to reach backend for model '{model_id}': {e}"),
            );
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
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
                format!("failed reading backend response for model '{model_id}': {e}"),
            );
        }
    };
    if let Some(sample) = extract_timings_from_json_bytes(&resp_bytes) {
        state.supervisor.record_timings(model_id, sample);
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
    let predicted_n = t
        .get("predicted_n")
        .and_then(|x| x.as_u64())
        .or_else(|| {
            v.get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|x| x.as_u64())
        })
        .and_then(|n| u32::try_from(n).ok());
    if prompt_per_second.is_none() && predicted_per_second.is_none() && predicted_n.is_none() {
        return None;
    }
    Some(TimingsSample {
        prompt_per_second,
        predicted_per_second,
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
        SupervisorError::ModelNotFound(msg) => {
            openai_error(StatusCode::NOT_FOUND, "invalid_request_error", format!("model '{msg}' not found"))
        }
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
        SupervisorError::Cancelled { .. } => {
            openai_error(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", err.to_string())
        }
        SupervisorError::InsufficientVram { .. } => {
            openai_error(StatusCode::INSUFFICIENT_STORAGE, "insufficient_vram", err.to_string())
        }
        SupervisorError::BackendStartFailed { .. } | SupervisorError::BackendTimeout { .. } => {
            openai_error(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", err.to_string())
        }
        SupervisorError::MetadataError { .. } | SupervisorError::GpuError(_) => {
            openai_error(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", err.to_string())
        }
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
