//! Atomic request-path counters exposed through the router metrics endpoint.
//!
//! [`RouterMetrics`] lets proxy handlers update counters without asynchronous locks. Its text
//! renderer takes point-in-time relaxed snapshots suitable for operational Prometheus metrics.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Request forwarding and event recovery counters.
#[derive(Debug, Default)]
pub struct RouterMetrics {
    /// Client requests accepted by the proxy handler.
    requests: AtomicU64,
    /// Upstream requests attempted across all client requests.
    attempts: AtomicU64,
    /// Additional attempts made after pre-commit failures.
    retries: AtomicU64,
    /// Client requests that exhausted all available attempts.
    failures: AtomicU64,
    /// Requests ordered by a non-empty confirmed prefix.
    cache_affinity_routes: AtomicU64,
    /// Requests ordered only by the round-robin fallback.
    fallback_routes: AtomicU64,
    pub(crate) event_batches: AtomicU64,
    pub(crate) event_bytes: AtomicU64,
    pub(crate) event_gaps: AtomicU64,
    pub(crate) events_dropped: AtomicU64,
    pub(crate) replay_requests: AtomicU64,
    pub(crate) replay_failures: AtomicU64,
    pub(crate) event_reconnects: AtomicU64,
}

impl RouterMetrics {
    /// Adds one accepted client request.
    pub(crate) fn record_request(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds one upstream attempt.
    pub(crate) fn record_attempt(&self) {
        self.attempts.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds one retry after a failed upstream attempt.
    pub(crate) fn record_retry(&self) {
        self.retries.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds one request that failed on every attempted endpoint.
    pub(crate) fn record_failure(&self) {
        self.failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds one request whose candidate order used confirmed cache residency.
    pub(crate) fn record_cache_affinity_route(&self) {
        self.cache_affinity_routes.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds one request whose candidate order used only round-robin.
    pub(crate) fn record_fallback_route(&self) {
        self.fallback_routes.fetch_add(1, Ordering::Relaxed);
    }

    /// Renders a point-in-time snapshot; first-byte latency is not model TTFT.
    #[must_use]
    pub fn render(&self) -> String {
        let mut output = String::new();
        for (name, value) in [
            ("requests", &self.requests),
            ("upstream_attempts", &self.attempts),
            ("retries", &self.retries),
            ("failures", &self.failures),
            ("cache_affinity_routes", &self.cache_affinity_routes),
            ("fallback_routes", &self.fallback_routes),
            ("event_batches", &self.event_batches),
            ("event_bytes", &self.event_bytes),
            ("event_gaps", &self.event_gaps),
            ("events_dropped", &self.events_dropped),
            ("replay_requests", &self.replay_requests),
            ("replay_failures", &self.replay_failures),
            ("event_reconnects", &self.event_reconnects),
        ] {
            writeln!(
                output,
                "# TYPE pcr_{name}_total counter\npcr_{name}_total {}",
                value.load(Ordering::Relaxed)
            )
            .unwrap();
        }
        output
    }
}
