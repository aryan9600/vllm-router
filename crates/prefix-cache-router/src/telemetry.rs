//! Bounded per-worker metric collection, independent of HTTP health and cache-event state.

mod parse;

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use bytes::Bytes;
use http::Request;
use http_body_util::Empty;
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior, interval, timeout};
use tokio_util::sync::CancellationToken;

use crate::config::TelemetryConfig;
use crate::endpoint::{Endpoint, EndpointRegistry};

/// Values from one scrape for the configured model. Absent series remain individually unknown.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct EngineLoad {
    running_requests: Option<f64>,
    waiting_requests: Option<f64>,
    kv_cache_usage: Option<f64>,
    preemptions_total: Option<f64>,
}
impl EngineLoad {
    fn complete(&self) -> bool {
        self.running_requests.is_some()
            && self.waiting_requests.is_some()
            && self.kv_cache_usage.is_some()
            && self.preemptions_total.is_some()
    }
}

#[derive(Default)]
struct WorkerState {
    sample: Option<EngineLoad>,
    observed: Option<Instant>,
    observed_unix_seconds: Option<f64>,
    last_error: Option<&'static str>,
    scrapes: u64,
    failures: u64,
}
impl WorkerState {
    /// Dates a successful sample from the start of its scrape. A failed scrape preserves the
    /// previous sample for diagnostics and makes it ineligible for scheduling immediately.
    fn record(&mut self, result: Result<EngineLoad, &'static str>, started: Instant, unix: f64) {
        self.scrapes += 1;
        match result {
            Ok(load) => {
                // A partial response replaces the entire sample; never retain old field values.
                self.sample = Some(load);
                self.observed = Some(started);
                self.observed_unix_seconds = Some(unix);
                self.last_error = None;
            }
            Err(error) => {
                self.failures += 1;
                self.last_error = Some(error);
            }
        }
    }
    fn usable(&self, stale_after: Duration) -> bool {
        self.last_error.is_none()
            && self.sample.as_ref().is_some_and(EngineLoad::complete)
            && self.observed.is_some_and(|at| at.elapsed() < stale_after)
    }
    fn engine_requests(&self, stale_after: Duration) -> Option<usize> {
        if !self.usable(stale_after) {
            return None;
        }
        let sample = self.sample.as_ref()?;
        // Parsing accepts only nonnegative whole counts. Rust saturates oversized casts.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let total = (sample.running_requests? + sample.waiting_requests?) as usize;
        Some(total)
    }
    fn status(&self, stale_after: Duration) -> Value {
        let age = self.observed.map(|at| at.elapsed());
        let fresh = age.is_some_and(|age| age < stale_after);
        let complete = self.sample.as_ref().is_some_and(EngineLoad::complete);
        let state = if self.last_error.is_some() {
            "error"
        } else if self.sample.is_none() {
            "unknown"
        } else if !fresh {
            "stale"
        } else if !complete {
            "partial"
        } else {
            "fresh"
        };
        json!({"state": state, "usable": state == "fresh", "complete": complete,
            "engine_requests": self.engine_requests(stale_after),
            "age_seconds": age.map(|age| age.as_secs_f64()),
            "observed_unix_seconds": self.observed_unix_seconds,
            "last_error": self.last_error, "scrapes_total": self.scrapes,
            "scrape_failures_total": self.failures, "sample": self.sample})
    }
}

/// One slot per endpoint in configuration order. Readers check age against the monotonic clock
/// on every lookup, so an observation can expire between scrapes.
pub(crate) struct TelemetryStore {
    workers: Vec<Mutex<WorkerState>>,
    stale_after: Duration,
}
impl TelemetryStore {
    pub(crate) fn new(workers: usize, stale_after: Duration) -> Arc<Self> {
        Arc::new(Self {
            workers: (0..workers)
                .map(|_| Mutex::new(WorkerState::default()))
                .collect(),
            stale_after,
        })
    }
    pub(crate) fn engine_requests(&self, index: usize) -> Option<usize> {
        self.workers[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .engine_requests(self.stale_after)
    }
    pub(crate) fn status(&self, index: usize) -> Value {
        self.workers[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .status(self.stale_after)
    }
}

/// Owns one polling task per endpoint. Cancellation interrupts both the interval and an active GET.
pub(crate) struct TelemetryCollector {
    cancellation: CancellationToken,
    tasks: JoinSet<()>,
}
impl TelemetryCollector {
    pub(crate) fn start(
        registry: &EndpointRegistry,
        store: &Arc<TelemetryStore>,
        config: TelemetryConfig,
        model: &str,
    ) -> Self {
        let cancellation = CancellationToken::new();
        let mut tasks = JoinSet::new();
        for (index, endpoint) in registry.endpoints().iter().enumerate() {
            tasks.spawn(collect(
                Arc::clone(endpoint),
                index,
                Arc::clone(store),
                config,
                model.to_owned(),
                cancellation.child_token(),
            ));
        }
        Self {
            cancellation,
            tasks,
        }
    }
    pub(crate) async fn shutdown(mut self) {
        self.cancellation.cancel();
        while self.tasks.join_next().await.is_some() {}
    }
}

async fn collect(
    endpoint: Arc<Endpoint>,
    index: usize,
    store: Arc<TelemetryStore>,
    config: TelemetryConfig,
    model: String,
    cancellation: CancellationToken,
) {
    let mut connector = HttpConnector::new();
    connector.set_connect_timeout(Some(config.timeout));
    let client = Client::builder(TokioExecutor::new()).build(connector);
    let mut ticker = interval(config.interval);
    // Skip missed ticks so a slow worker does not receive a burst of catch-up scrapes.
    ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            () = cancellation.cancelled() => return,
            _ = ticker.tick() => {}
        }
        let started = Instant::now();
        let unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let result = tokio::select! {
            () = cancellation.cancelled() => return,
            result = timeout(config.timeout, scrape(&client, &endpoint, &model, config.max_body_bytes)) => result.unwrap_or(Err("timeout")),
        };
        store.workers[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record(result, started, unix);
    }
}

async fn scrape(
    client: &Client<HttpConnector, Empty<Bytes>>,
    endpoint: &Endpoint,
    model: &str,
    max_bytes: usize,
) -> Result<EngineLoad, &'static str> {
    let uri = endpoint
        .request_uri("/metrics")
        .map_err(|_| "invalid_uri")?;
    let request = Request::get(uri)
        .body(Empty::new())
        .map_err(|_| "invalid_request")?;
    let response = client.request(request).await.map_err(|_| "transport")?;
    if !response.status().is_success() {
        return Err("http_status");
    }
    let bytes = to_bytes(Body::new(response.into_body()), max_bytes)
        .await
        .map_err(|_| "body_limit_or_transport")?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "invalid_utf8")?;
    parse::parse(text, model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> EngineLoad {
        EngineLoad {
            running_requests: Some(2.0),
            waiting_requests: Some(1.0),
            kv_cache_usage: Some(0.5),
            preemptions_total: Some(3.0),
        }
    }
    #[tokio::test(start_paused = true)]
    async fn freshness_failure_and_partial_samples_do_not_invent_zero_load() {
        let ttl = Duration::from_secs(3);
        let mut state = WorkerState::default();
        assert_eq!(state.status(ttl)["state"], "unknown");
        state.record(Ok(load()), Instant::now(), 1.0);
        assert_eq!(state.status(ttl)["usable"], true);
        assert_eq!(state.engine_requests(ttl), Some(3));
        tokio::time::advance(ttl).await;
        assert_eq!(state.status(ttl)["state"], "stale");
        assert_eq!(state.engine_requests(ttl), None);
        state.record(Err("timeout"), Instant::now(), 2.0);
        assert_eq!(state.status(ttl)["state"], "error");
        assert_eq!(state.status(ttl)["sample"]["running_requests"], 2.0);
        assert_eq!(state.status(ttl)["observed_unix_seconds"], 1.0);
        state.record(Ok(EngineLoad::default()), Instant::now(), 3.0);
        assert_eq!(state.status(ttl)["state"], "partial");
        assert!(state.status(ttl)["sample"]["running_requests"].is_null());
        state.record(Ok(load()), Instant::now(), 4.0);
        assert_eq!(state.status(ttl)["state"], "fresh");
        assert_eq!(state.status(ttl)["scrape_failures_total"], 1);
    }
}
