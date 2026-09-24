//! Atomic request-path counters exposed through the router metrics endpoint.
//!
//! [`RouterMetrics`] lets proxy handlers update counters without asynchronous locks. Its text
//! renderer takes point-in-time relaxed snapshots suitable for operational Prometheus metrics.

use std::sync::atomic::{AtomicU64, Ordering};

/// Request forwarding and retry counters.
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

    /// Renders the Prometheus text format.
    #[must_use]
    pub fn render(&self) -> String {
        format!(
            "# TYPE pcr_requests_total counter\n\
             pcr_requests_total {}\n\
             # TYPE pcr_upstream_attempts_total counter\n\
             pcr_upstream_attempts_total {}\n\
             # TYPE pcr_retries_total counter\n\
             pcr_retries_total {}\n\
             # TYPE pcr_failures_total counter\n\
             pcr_failures_total {}\n\
             # TYPE pcr_cache_affinity_routes_total counter\n\
             pcr_cache_affinity_routes_total {}\n\
             # TYPE pcr_fallback_routes_total counter\n\
             pcr_fallback_routes_total {}\n",
            self.requests.load(Ordering::Relaxed),
            self.attempts.load(Ordering::Relaxed),
            self.retries.load(Ordering::Relaxed),
            self.failures.load(Ordering::Relaxed),
            self.cache_affinity_routes.load(Ordering::Relaxed),
            self.fallback_routes.load(Ordering::Relaxed)
        )
    }
}
