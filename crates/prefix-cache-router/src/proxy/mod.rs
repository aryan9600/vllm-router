//! Transparent `OpenAI` request forwarding with commit-aware retry.
//!
//! [`forward`] buffers the request bytes once, obtains an ordered endpoint list, and retries only
//! before an upstream body frame arrives. [`CommittedBody`] then returns the observed first frame
//! and forwards the remaining response stream without re-encoding it.

mod body;
mod headers;

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use tracing::{debug, warn};

use self::body::CommittedBody;
use self::headers::remove_hop_by_hop;
use crate::canonicalize::CompletionCanonicalizer;
use crate::config::RetryConfig;
use crate::endpoint::{Endpoint, EndpointRegistry};
use crate::metrics::RouterMetrics;
use crate::routing::CacheAwareSelector;
use crate::state::ConfirmedResidencyIndex;

type UpstreamClient = Client<HttpConnector, Full<Bytes>>;

/// Shared proxy dependencies and routing state.
///
/// Request handlers use the endpoint registry snapshot, cold-path fallback, retry settings, HTTP
/// client, and counters through this state.
pub(crate) struct ProxyState {
    /// Source of immutable healthy-endpoint snapshots.
    registry: Arc<EndpointRegistry>,
    /// Tokenizer and request-side router-key derivation.
    canonicalizer: CompletionCanonicalizer,
    /// Cache-aware ordering with round-robin fallback.
    selector: CacheAwareSelector,
    /// Maximum distinct upstream attempts for one request.
    retry: RetryConfig,
    /// Shared Hyper client for upstream HTTP/1 connections.
    client: UpstreamClient,
    /// Request, attempt, retry, and failure counters.
    metrics: Arc<RouterMetrics>,
}

impl ProxyState {
    /// Creates an HTTP/1 proxy state.
    #[must_use]
    pub(crate) fn new(
        registry: Arc<EndpointRegistry>,
        residency: Arc<ConfirmedResidencyIndex>,
        canonicalizer: CompletionCanonicalizer,
        retry: RetryConfig,
        metrics: Arc<RouterMetrics>,
    ) -> Arc<Self> {
        let connector = HttpConnector::new();
        let client = Client::builder(TokioExecutor::new()).build(connector);
        Arc::new(Self {
            registry,
            canonicalizer,
            selector: CacheAwareSelector::new(residency),
            retry,
            client,
            metrics,
        })
    }

    /// Returns the proxy metrics.
    #[must_use]
    pub(crate) fn metrics(&self) -> Arc<RouterMetrics> {
        Arc::clone(&self.metrics)
    }
}

/// Buffers one request, tries distinct healthy endpoints, and returns the first committed response.
pub(crate) async fn forward(
    State(state): State<Arc<ProxyState>>,
    request: Request,
) -> Response<Body> {
    state.metrics.record_request();
    let (parts, body) = request.into_parts();
    let body = match body.collect().await {
        Ok(body) => body.to_bytes(),
        Err(_) => return status_response(StatusCode::BAD_REQUEST),
    };
    let path_and_query = parts
        .uri
        .path_and_query()
        .map_or("/", http::uri::PathAndQuery::as_str)
        .to_owned();
    let block_keys = if parts.uri.path() == "/v1/completions" {
        match state.canonicalizer.completion_keys(&body) {
            Ok(keys) => keys,
            Err(error) => {
                warn!(%error, "completion canonicalization failed; using cold fallback");
                None
            }
        }
    } else {
        None
    };
    let snapshot = state.registry.snapshot();
    let order = state.selector.candidates(&snapshot, block_keys.as_deref());
    let matched_blocks = order.matched_blocks();
    let candidates = order.into_candidates();
    if matched_blocks > 0 {
        state.metrics.record_cache_affinity_route();
    } else {
        state.metrics.record_fallback_route();
    }
    if let Some(candidate) = candidates.first() {
        debug!(
            endpoint = candidate.endpoint().id().as_str(),
            matched_blocks, "selected upstream candidate"
        );
    }
    let attempt_count = state.retry.max_attempts.min(candidates.len());

    for (attempt, endpoint_view) in candidates.into_iter().take(attempt_count).enumerate() {
        let endpoint = endpoint_view.endpoint();
        state.metrics.record_attempt();
        match send_attempt(
            &state.client,
            endpoint,
            &parts.method,
            parts.version,
            &parts.headers,
            &path_and_query,
            body.clone(),
        )
        .await
        {
            Ok(response) => return response,
            Err(error) => {
                warn!(endpoint = endpoint.id().as_str(), %error, "upstream attempt failed");
                if attempt + 1 < attempt_count {
                    state.metrics.record_retry();
                    debug!("retrying before response body commitment");
                }
            }
        }
    }

    state.metrics.record_failure();
    status_response(StatusCode::BAD_GATEWAY)
}

/// Sends one byte-identical request body and waits for the first upstream body frame.
async fn send_attempt(
    client: &UpstreamClient,
    endpoint: &Endpoint,
    method: &http::Method,
    version: http::Version,
    original_headers: &http::HeaderMap,
    path_and_query: &str,
    body: Bytes,
) -> Result<Response<Body>, ProxyAttemptError> {
    let uri = endpoint
        .request_uri(path_and_query)
        .map_err(ProxyAttemptError::Build)?;
    let mut headers = original_headers.clone();
    remove_hop_by_hop(&mut headers);
    headers.insert(
        header::HOST,
        HeaderValue::from_str(endpoint.authority()).map_err(ProxyAttemptError::Header)?,
    );
    let mut request = http::Request::builder()
        .method(method.clone())
        .version(version)
        .uri(uri)
        .body(Full::new(body))
        .map_err(ProxyAttemptError::Build)?;
    *request.headers_mut() = headers;

    let response = client
        .request(request)
        .await
        .map_err(ProxyAttemptError::Upstream)?;
    let (mut parts, mut incoming) = response.into_parts();
    remove_hop_by_hop(&mut parts.headers);
    let first = incoming
        .frame()
        .await
        .transpose()
        .map_err(ProxyAttemptError::Body)?;
    let body = first.map_or_else(Body::empty, |frame| {
        Body::new(CommittedBody::new(frame, incoming))
    });
    Ok(Response::from_parts(parts, body))
}

/// A failure that occurs before response-body commitment and permits a retry.
#[derive(Debug, thiserror::Error)]
enum ProxyAttemptError {
    /// The upstream request URI or request object could not be built.
    #[error("request build failed: {0}")]
    Build(
        /// The HTTP builder failure.
        #[from]
        http::Error,
    ),
    /// The configured authority could not become a Host header.
    #[error("host header failed: {0}")]
    Header(
        /// The invalid header value.
        http::header::InvalidHeaderValue,
    ),
    /// Hyper could not establish or complete the upstream request.
    #[error("upstream request failed: {0}")]
    Upstream(
        /// The upstream client failure.
        hyper_util::client::legacy::Error,
    ),
    /// The upstream body failed before its first frame arrived.
    #[error("upstream body failed before commitment: {0}")]
    Body(
        /// The upstream body failure.
        hyper::Error,
    ),
}

fn status_response(status: StatusCode) -> Response<Body> {
    Response::builder()
        .status(status)
        .body(Body::empty())
        .expect("valid proxy status response")
}
