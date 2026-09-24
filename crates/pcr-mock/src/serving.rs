//! OpenAI-compatible HTTP behavior for a mock replica.
//!
//! [`router`] assembles health, metrics, cache-reset, completion, and chat-completion routes.
//! Completion handlers tokenize requests, acquire cache leases, apply synthetic delays, and return
//! either a JSON response or an SSE stream without exposing cache mechanics to the HTTP layer.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{Response, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use serde::Deserialize;
use serde_json::json;
use tokio::time::sleep;

use crate::engine::MockEngineHandle;
use crate::faults::MockFaults;
use crate::tokenizer::{ChatMessage, MockTokenizer};

/// Synthetic prefill and decode delays.
#[derive(Clone, Copy, Debug, Default)]
pub struct SyntheticLatency {
    /// Delay for each uncached prompt token.
    pub prefill_per_token: Duration,
    /// Delay for each generated token.
    pub decode_per_token: Duration,
}

/// Shared dependencies for the mock OpenAI-compatible HTTP handlers.
#[derive(Clone)]
pub(crate) struct ServingState {
    /// Cache-engine interface used for request leases and metrics.
    pub(crate) engine: MockEngineHandle,
    /// Shared one-shot and persistent HTTP fault controls.
    pub(crate) faults: Arc<MockFaults>,
    /// Per-token delays applied by completion handlers.
    pub(crate) latency: SyntheticLatency,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "one_token")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "one_token")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
}

/// Builds all mock HTTP routes with their shared serving state.
pub(crate) fn router(state: ServingState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/reset_prefix_cache", post(reset_prefix_cache))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Reports that the mock HTTP service is ready.
async fn health() -> StatusCode {
    StatusCode::OK
}

/// Returns engine counters in Prometheus text format or applies the configured stall fault.
async fn metrics(State(state): State<ServingState>) -> Response<Body> {
    if state.faults.metrics_stalled() {
        std::future::pending::<()>().await;
    }
    let metrics = state.engine.metrics();
    let body = format!(
        "# TYPE vllm_request_success_total counter\n\
         vllm_request_success_total {}\n\
         # TYPE vllm_prompt_tokens_total counter\n\
         vllm_prompt_tokens_total {}\n\
         # TYPE vllm_cached_tokens_total counter\n\
         vllm_cached_tokens_total {}\n",
        metrics.requests(),
        metrics.prompt_tokens(),
        metrics.cached_tokens()
    );
    Response::builder()
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4")
        .body(Body::from(body))
        .expect("valid metrics response")
}

/// Clears the cache and reports whether the engine published the clear event.
async fn reset_prefix_cache(State(state): State<ServingState>) -> impl IntoResponse {
    match state.engine.clear().await {
        Ok(()) => StatusCode::OK,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// Tokenizes a text prompt and delegates it to the shared completion path.
async fn completions(
    State(state): State<ServingState>,
    Json(request): Json<CompletionRequest>,
) -> Response<Body> {
    let tokens = MockTokenizer::completion(&request.prompt);
    serve_completion(state, tokens, request.max_tokens, request.stream, false).await
}

/// Renders a chat transcript and delegates it to the shared completion path.
async fn chat_completions(
    State(state): State<ServingState>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response<Body> {
    let tokens = MockTokenizer::chat(&request.messages);
    serve_completion(state, tokens, request.max_tokens, request.stream, true).await
}

/// Acquires cache blocks, applies synthetic work, and selects JSON or SSE output.
async fn serve_completion(
    state: ServingState,
    token_ids: Vec<u32>,
    max_tokens: usize,
    streaming: bool,
    chat: bool,
) -> Response<Body> {
    if state.faults.consume_before_response() {
        return status_response(StatusCode::SERVICE_UNAVAILABLE);
    }
    let prompt_tokens = token_ids.len();
    let Ok(lease) = state.engine.acquire(token_ids).await else {
        return status_response(StatusCode::SERVICE_UNAVAILABLE);
    };
    let uncached_tokens = prompt_tokens.saturating_sub(lease.cached_tokens);
    sleep(scaled_duration(
        state.latency.prefill_per_token,
        uncached_tokens,
    ))
    .await;

    if streaming {
        streaming_response(state, lease.id, max_tokens.max(1), chat)
    } else {
        sleep(scaled_duration(state.latency.decode_per_token, max_tokens)).await;
        let cached_tokens = lease.cached_tokens;
        let _ = state.engine.release(lease.id).await;
        Json(json!({
            "id": "mock-completion",
            "object": if chat { "chat.completion" } else { "text_completion" },
            "choices": [{"index": 0, "text": "mock", "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
                "cached_tokens": cached_tokens
            }
        }))
        .into_response()
    }
}

/// Builds an SSE stream that releases its cache lease on completion, failure, or drop.
fn streaming_response(
    state: ServingState,
    lease_id: u64,
    max_tokens: usize,
    chat: bool,
) -> Response<Body> {
    let fail_after_first = state.faults.consume_after_first_frame();
    let stream_state = StreamState {
        engine: state.engine,
        lease_id: Some(lease_id),
        decode_delay: state.latency.decode_per_token,
        position: 0,
        max_tokens,
        fail_after_first,
        chat,
    };
    let body_stream = stream::unfold(stream_state, |mut state| async move {
        if state.fail_after_first && state.position == 1 {
            state.release().await;
            return Some((
                Err(std::io::Error::other("injected streaming failure")),
                state,
            ));
        }
        if state.position >= state.max_tokens {
            state.release().await;
            return None;
        }
        sleep(state.decode_delay).await;
        let payload = if state.chat {
            json!({"choices": [{"delta": {"content": "mock"}, "index": 0}]})
        } else {
            json!({"choices": [{"text": "mock", "index": 0}]})
        };
        state.position += 1;
        let frame = Bytes::from(format!("data: {payload}\n\n"));
        Some((Ok::<_, std::io::Error>(frame), state))
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body_stream))
        .expect("valid streaming response")
}

/// Mutable state carried between generated SSE frames.
struct StreamState {
    /// Cache-engine interface used to release the request lease.
    engine: MockEngineHandle,
    /// Active lease, or `None` after release.
    lease_id: Option<u64>,
    /// Delay before each output frame.
    decode_delay: Duration,
    /// Number of output frames already generated.
    position: usize,
    /// Total output frames to generate.
    max_tokens: usize,
    /// Whether to inject an error after the first frame.
    fail_after_first: bool,
    /// Whether to use chat-completion response fields.
    chat: bool,
}

impl StreamState {
    /// Releases the cache lease once and clears its identifier.
    async fn release(&mut self) {
        if let Some(lease_id) = self.lease_id.take() {
            let _ = self.engine.release(lease_id).await;
        }
    }
}

impl Drop for StreamState {
    /// Schedules lease release when the client drops an incomplete stream.
    fn drop(&mut self) {
        if let Some(lease_id) = self.lease_id.take() {
            let engine = self.engine.clone();
            tokio::spawn(async move {
                let _ = engine.release(lease_id).await;
            });
        }
    }
}

fn status_response(status: StatusCode) -> Response<Body> {
    Response::builder()
        .status(status)
        .body(Body::empty())
        .expect("valid status response")
}

/// Multiplies a per-token delay by a token count with saturation.
fn scaled_duration(duration: Duration, count: usize) -> Duration {
    duration.saturating_mul(u32::try_from(count).unwrap_or(u32::MAX))
}

const fn one_token() -> usize {
    1
}
