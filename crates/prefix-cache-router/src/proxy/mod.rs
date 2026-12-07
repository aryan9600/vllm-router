//! Bounded transparent forwarding with scheduling, commitment-aware retry, and streaming ownership.

mod body;
mod generation;
mod headers;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant as StdInstant;

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::time::{Instant, timeout_at};
use tracing::warn;

use self::body::{CommittedBody, RequestGuard};
use self::headers::remove_hop_by_hop;
use axum::response::IntoResponse;

use crate::canonicalize::CompletionCanonicalizer;
use crate::config::{LimitsConfig, RetryConfig, RoutingConfig, RoutingPolicy};
use crate::endpoint::{Endpoint, EndpointRegistry, EventState};
use crate::metrics::RouterMetrics;
use crate::routing::work::{RequestWork, output_budget};
use crate::routing::{PlacementError, Scheduler, Selection};
use crate::state::ConfirmedResidencyIndex;
use crate::telemetry::TelemetryStore;

type UpstreamClient = Client<HttpConnector, Full<Bytes>>;

/// Shared dependencies for both completion routes. All requests use the same admission pool.
pub(crate) struct ProxyState {
    registry: Arc<EndpointRegistry>,
    residency: Arc<ConfirmedResidencyIndex>,
    canonicalizer: CompletionCanonicalizer,
    telemetry: Arc<TelemetryStore>,
    scheduler: Scheduler,
    retry: RetryConfig,
    limits: LimitsConfig,
    routing: RoutingConfig,
    served_model: String,
    manifest: Value,
    client: UpstreamClient,
    metrics: Arc<RouterMetrics>,
    admission: Arc<Semaphore>,
}

impl ProxyState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        registry: Arc<EndpointRegistry>,
        residency: Arc<ConfirmedResidencyIndex>,
        canonicalizer: CompletionCanonicalizer,
        telemetry: Arc<TelemetryStore>,
        retry: RetryConfig,
        limits: LimitsConfig,
        routing: RoutingConfig,
        served_model: String,
        manifest: Value,
        metrics: Arc<RouterMetrics>,
    ) -> Arc<Self> {
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(limits.connect_timeout));
        let client = Client::builder(TokioExecutor::new()).build(connector);
        Arc::new(Self {
            registry,
            scheduler: Scheduler::new(routing, Arc::clone(&residency), Arc::clone(&metrics)),
            residency,
            canonicalizer,
            telemetry,
            retry,
            limits,
            routing,
            served_model,
            manifest,
            client,
            metrics,
            admission: Arc::new(Semaphore::new(limits.max_in_flight)),
        })
    }

    /// Copies usable worker counts for this attempt. Missing entries leave only local load.
    fn engine_request_counts(&self) -> HashMap<crate::EndpointId, usize> {
        if self.routing.policy == RoutingPolicy::LeastOutstanding {
            return HashMap::new();
        }
        self.registry
            .endpoints()
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                self.telemetry
                    .engine_requests(i)
                    .map(|n| (e.id().clone(), n))
            })
            .collect()
    }

    /// Readiness covers every configured worker. Load-aware routing also requires each event
    /// session to be synchronized. Individual requests can still use a healthy subset.
    pub(crate) fn ready(&self) -> bool {
        let snapshot = self.registry.snapshot();
        let needs_events = self.routing.policy == RoutingPolicy::LoadAware;
        snapshot.healthy().len() == self.registry.endpoints().len()
            && snapshot.healthy().iter().all(|e| {
                self.residency.compatible(e.endpoint().id())
                    && (!needs_events || e.event_state() == EventState::Synchronized)
            })
    }

    /// Joins health, cache, reservation, and scrape observations for each configured endpoint.
    /// The collectors can advance between reads, so the response is a diagnostic snapshot.
    pub(crate) async fn status(&self) -> Value {
        let mut endpoints = self.registry.status().await;
        for (index, (endpoint, item)) in self
            .registry
            .endpoints()
            .iter()
            .zip(&mut endpoints)
            .enumerate()
        {
            item["telemetry"] = self.telemetry.status(index);
            item["load"] = self.scheduler.status(endpoint.id());
            let local = item["load"]["outstanding"].as_u64().unwrap_or(0);
            let observed = item["telemetry"]["engine_requests"].as_u64().unwrap_or(0);
            item["load"]["reconciled_requests"] = json!(local.max(observed));
            item["cache"] = self.residency.status(endpoint.id());
        }
        json!({"ready": self.ready(), "served_model": self.served_model, "routing": self.routing,
            "max_in_flight": self.limits.max_in_flight, "manifest": self.manifest, "endpoints": endpoints})
    }

    pub(crate) fn render_metrics(&self) -> String {
        use std::fmt::Write;
        let mut output = self.metrics.render();
        let snapshot = self.registry.snapshot();
        for (index, endpoint) in self.registry.endpoints().iter().enumerate() {
            let label = serde_json::to_string(endpoint.id().as_str()).expect("JSON string");
            let telemetry = self.telemetry.status(index);
            for (name, value) in [
                (
                    "telemetry_usable",
                    json!(u8::from(telemetry["usable"] == true)),
                ),
                (
                    "telemetry_scrapes_total",
                    telemetry["scrapes_total"].clone(),
                ),
                (
                    "telemetry_scrape_failures_total",
                    telemetry["scrape_failures_total"].clone(),
                ),
                ("telemetry_age_seconds", telemetry["age_seconds"].clone()),
            ] {
                if !value.is_null() {
                    writeln!(output, "pcr_{name}{{endpoint={label}}} {value}").unwrap();
                }
            }
            // Do not export stale/missing engine samples as current load or as zero.
            if telemetry["usable"] == true {
                for name in [
                    "running_requests",
                    "waiting_requests",
                    "kv_cache_usage",
                    "preemptions_total",
                ] {
                    writeln!(
                        output,
                        "pcr_engine_{name}{{endpoint={label}}} {}",
                        telemetry["sample"][name]
                    )
                    .unwrap();
                }
            }
            let load = self.scheduler.status(endpoint.id());
            let cache = self.residency.status(endpoint.id());
            let view = snapshot
                .healthy()
                .iter()
                .find(|e| e.endpoint().id() == endpoint.id());
            for name in [
                "decoding_requests",
                "reserved_prefill_tokens",
                "reserved_output_tokens",
                "unknown_prefill_requests",
                "unknown_output_requests",
            ] {
                writeln!(output, "pcr_{name}{{endpoint={label}}} {}", load[name]).unwrap();
            }
            for (name, value) in [
                ("outstanding_requests", load["outstanding"].clone()),
                ("endpoint_selected_total", load["selected"].clone()),
                ("index_entries", cache["entries"].clone()),
                (
                    "block_size_mismatches_total",
                    cache["block_size_mismatches"].clone(),
                ),
                (
                    "unknown_parent_events_total",
                    cache["unknown_parent_events"].clone(),
                ),
                ("endpoint_healthy", json!(u8::from(view.is_some()))),
                (
                    "event_synchronized",
                    json!(u8::from(
                        view.is_some_and(|e| e.event_state() == EventState::Synchronized)
                    )),
                ),
            ] {
                writeln!(output, "pcr_{name}{{endpoint={label}}} {value}").unwrap();
            }
        }
        output
    }
}

/// Holds one admission permit across all attempts. Each iteration takes a new worker reservation.
/// Once an upstream response is committed, its body takes ownership of both lifetimes.
pub(crate) async fn forward(
    State(state): State<Arc<ProxyState>>,
    request: Request,
) -> Response<Body> {
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let started = StdInstant::now();
    let deadline = Instant::now() + state.limits.request_timeout;
    let Ok(permit) = Arc::clone(&state.admission).try_acquire_owned() else {
        state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
        return status_response(StatusCode::SERVICE_UNAVAILABLE);
    };
    let permit = Arc::new(permit);
    let mut guard = RequestGuard::new(Arc::clone(&permit), Arc::clone(&state.metrics));
    let (parts, body, work, observe_generation) =
        match prepare(&state, request, deadline, &permit).await {
            Ok(prepared) => prepared,
            Err(status) => {
                guard.finish(false);
                return status_response(status);
            }
        };
    let path = parts
        .uri
        .path_and_query()
        .map_or("/", http::uri::PathAndQuery::as_str);
    let mut attempted = Vec::new();
    let mut last_status = StatusCode::SERVICE_UNAVAILABLE;
    for attempt in 0..state.retry.max_attempts {
        let snapshot = state.registry.snapshot();
        let engine = state.engine_request_counts();
        let selection = match state
            .scheduler
            .select(&snapshot, &work, &engine, &attempted)
        {
            Ok(selection) => selection,
            Err(error) => return placement_failure(error, last_status, guard),
        };
        let endpoint = selection.endpoint.endpoint();
        attempted.push(endpoint.id().clone());
        state.metrics.attempts.fetch_add(1, Ordering::Relaxed);
        if attempt > 0 {
            state.metrics.retries.fetch_add(1, Ordering::Relaxed);
        }
        let matched_tokens = selection.matched_tokens;
        state.metrics.predicted_match_tokens.fetch_add(
            u64::try_from(matched_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        let attempt_deadline = deadline.min(Instant::now() + state.limits.first_response_timeout);
        let allow_retry = attempt + 1 < state.retry.max_attempts
            && snapshot
                .healthy()
                .iter()
                .any(|e| !attempted.contains(e.endpoint().id()));
        let result = timeout_at(
            attempt_deadline,
            send_attempt(&state, endpoint, &parts, path, body.clone(), allow_retry),
        )
        .await;
        match result {
            Ok(Ok((mut response_parts, incoming, first))) => {
                state.metrics.first_byte.observe(started.elapsed());
                let failed_status = !response_parts.status.is_success();
                route_headers(&mut response_parts.headers, &selection, attempt + 1);
                let response_body = if let Some(first) = first {
                    Body::new(CommittedBody::new(
                        first,
                        incoming,
                        selection.reservation,
                        guard,
                        state.limits.stream_idle_timeout,
                        deadline,
                        failed_status,
                        observe_generation && generation::is_event_stream(&response_parts),
                        Arc::clone(&state.metrics),
                    ))
                } else {
                    guard.finish(!failed_status);
                    Body::empty()
                };
                return Response::from_parts(response_parts, response_body);
            }
            Ok(Err(error)) => {
                warn!(endpoint = endpoint.id().as_str(), %error, "upstream attempt failed before commitment");
                last_status = StatusCode::BAD_GATEWAY;
            }
            Err(_) => {
                state.metrics.timeouts.fetch_add(1, Ordering::Relaxed);
                last_status = StatusCode::GATEWAY_TIMEOUT;
            }
        }
        // Selection owns the outstanding reservation; all failures release it here before retry.
        if Instant::now() >= deadline {
            break;
        }
    }
    guard.finish(false);
    status_response(last_status)
}

/// Sends the buffered upload and waits for a nonempty data frame, trailers, or end of body.
/// Returning the first frame separately lets the caller commit and still forward that frame once.
async fn send_attempt(
    state: &ProxyState,
    endpoint: &Endpoint,
    parts: &http::request::Parts,
    path: &str,
    body: Bytes,
    allow_retry: bool,
) -> Result<
    (
        http::response::Parts,
        hyper::body::Incoming,
        Option<http_body::Frame<Bytes>>,
    ),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let mut request = http::Request::builder()
        .method(parts.method.clone())
        .uri(endpoint.request_uri(path)?)
        .body(Full::new(body))?;
    *request.headers_mut() = parts.headers.clone();
    remove_hop_by_hop(request.headers_mut());
    request
        .headers_mut()
        .insert(header::HOST, HeaderValue::from_str(endpoint.authority())?);
    let response = state.client.request(request).await?;
    if response.status().is_server_error() {
        state.metrics.upstream_5xx.fetch_add(1, Ordering::Relaxed);
    }
    if allow_retry && state.retry.statuses.contains(&response.status().as_u16()) {
        return Err(std::io::Error::other(format!(
            "retryable upstream status {}",
            response.status()
        ))
        .into());
    }
    let (mut parts, mut incoming) = response.into_parts();
    remove_hop_by_hop(&mut parts.headers);
    let first = loop {
        match incoming.frame().await.transpose()? {
            Some(frame) if frame.data_ref().is_some_and(Bytes::is_empty) => {}
            frame => break frame,
        }
    };
    Ok((parts, incoming, first))
}
/// Preserve the last upstream failure when a retry has run out of eligible workers.
fn placement_failure(
    error: PlacementError,
    last_status: StatusCode,
    mut guard: RequestGuard,
) -> Response<Body> {
    let (status, code) = match error {
        PlacementError::NoEligibleWorker => {
            guard.finish(false);
            return status_response(last_status);
        }
        PlacementError::UnknownPrefill => (StatusCode::UNPROCESSABLE_ENTITY, "unknown_prefill"),
        PlacementError::PrefillBudgetExhausted => {
            (StatusCode::SERVICE_UNAVAILABLE, "prefill_budget_exhausted")
        }
    };
    guard.reject();
    (status, axum::Json(json!({"error": {"code": code}}))).into_response()
}

fn status_response(status: StatusCode) -> Response<Body> {
    Response::builder()
        .status(status)
        .body(Body::empty())
        .expect("valid response")
}

/// Buffers the original upload once for forwarding. Parsing and tokenization read those bytes
/// to derive scheduling inputs. Unsupported prompt shapes yield an unknown prefill estimate.
async fn prepare(
    state: &Arc<ProxyState>,
    request: Request,
    deadline: Instant,
    permit: &Arc<tokio::sync::OwnedSemaphorePermit>,
) -> Result<(http::request::Parts, Bytes, RequestWork, bool), StatusCode> {
    let (parts, body) = request.into_parts();
    let body_deadline = deadline.min(Instant::now() + state.limits.request_body_timeout);
    let body = match timeout_at(body_deadline, to_bytes(body, state.limits.max_body_bytes)).await {
        Ok(Ok(body)) => body,
        Ok(Err(error)) => {
            use std::error::Error;
            return Err(
                if error
                    .source()
                    .is_some_and(<dyn std::error::Error>::is::<http_body_util::LengthLimitError>)
                {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                },
            );
        }
        Err(_) => {
            state.metrics.timeouts.fetch_add(1, Ordering::Relaxed);
            return Err(StatusCode::REQUEST_TIMEOUT);
        }
    };
    let Ok(json) = serde_json::from_slice::<Value>(&body) else {
        return Err(StatusCode::BAD_REQUEST);
    };
    if json
        .get("model")
        .is_some_and(|model| !model.is_null() && model.as_str() != Some(&state.served_model))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let chat = parts.uri.path() == "/v1/chat/completions";
    let output_budget = output_budget(&json, chat);
    let prompt = {
        let tokenizer_state = Arc::clone(state);
        let tokenizer_body = body.clone();
        // A blocking encode can outlive the HTTP deadline. Keep its admission slot until it exits.
        let tokenizer_permit = Arc::clone(permit);
        let task = tokio::task::spawn_blocking(move || {
            let _permit = tokenizer_permit;
            let start = StdInstant::now();
            let result = tokenizer_state.canonicalizer.prompt(&tokenizer_body, chat);
            tokenizer_state.metrics.tokenize.observe(start.elapsed());
            result
        });
        match timeout_at(deadline, task).await {
            Ok(Ok(Ok(keys))) => keys,
            Ok(_) => {
                return Err(StatusCode::INTERNAL_SERVER_ERROR);
            }
            Err(_) => {
                state.metrics.timeouts.fetch_add(1, Ordering::Relaxed);
                return Err(StatusCode::GATEWAY_TIMEOUT);
            }
        }
    };
    if prompt.is_none() {
        state
            .metrics
            .unsupported_canonicalization
            .fetch_add(1, Ordering::Relaxed);
    }
    Ok((
        parts,
        body,
        RequestWork {
            prompt,
            output_budget,
        },
        generation::observable(&json, chat),
    ))
}

/// Reports estimates for the attempt that supplied the response. Remove optional upstream values
/// first so an unknown estimate is represented by an absent header.
fn route_headers(headers: &mut http::HeaderMap, selection: &Selection, attempts: usize) {
    let endpoint = selection.endpoint.endpoint();
    let work = selection.reservation.work;
    let matched_tokens = selection.matched_tokens;
    let reason = selection.reason;
    for (name, value) in [
        ("x-pcr-endpoint", endpoint.id().as_str().to_owned()),
        ("x-pcr-matched-tokens", matched_tokens.to_string()),
        ("x-pcr-route", reason.to_owned()),
        ("x-pcr-attempts", attempts.to_string()),
    ] {
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(name, value);
        }
    }
    for (name, value) in [
        (
            "x-pcr-prompt-tokens",
            work.prefill.map(|p| (p + matched_tokens).to_string()),
        ),
        (
            "x-pcr-estimated-prefill-tokens",
            work.prefill.map(|p| p.to_string()),
        ),
        (
            "x-pcr-output-budget-tokens",
            work.output.map(|n| n.to_string()),
        ),
    ] {
        headers.remove(name);
        if let Some(value) = value {
            headers.insert(name, value.parse().expect("numeric header"));
        }
    }
}
