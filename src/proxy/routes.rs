//! OpenAI-compatible HTTP / SSE proxy routes built on Axum.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{debug, warn};

use crate::supervisor::{ModelLease, Supervisor, SupervisorError};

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

    let lease = match state.supervisor.acquire(model_id).await {
        Ok(l) => l,
        Err(err) => return map_supervisor_error(err),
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

    // Forward authorization/accept headers if present without altering the payload.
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
    }

    // Move `ModelLease` into the stream wrapper so it stays alive until EOF or client disconnect.
    let stream = LeaseStream {
        inner: Box::pin(upstream.bytes_stream()),
        _lease: lease,
    };

    let mut response = Response::builder().status(status);
    if let Some(h) = response.headers_mut() {
        *h = resp_headers;
    }
    response
        .body(Body::from_stream(stream))
        .unwrap_or_else(|e| {
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("failed to construct proxy response: {e}"),
            )
        })
}

/// Wraps an upstream byte stream while holding the `ModelLease` RAII guard.
/// Dropping this stream (EOF or client disconnect) drops both the upstream response
/// (cancelling generation) and the `ModelLease` (decrementing `active_requests`).
struct LeaseStream<S> {
    inner: Pin<Box<S>>,
    _lease: ModelLease,
}

impl<S, E> Stream for LeaseStream<S>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    type Item = Result<Bytes, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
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
