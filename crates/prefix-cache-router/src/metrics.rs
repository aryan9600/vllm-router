//! Bounded-cardinality gateway and event metrics in Prometheus text format.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const BUCKETS_US: [u64; 12] = [
    10,
    50,
    100,
    500,
    1_000,
    5_000,
    10_000,
    50_000,
    100_000,
    1_000_000,
    10_000_000,
    120_000_000,
];

/// Fixed histogram buckets keep hot-path updates allocation-free.
#[derive(Debug, Default)]
pub(crate) struct Histogram {
    buckets: [AtomicU64; 12],
    count: AtomicU64,
    sum_us: AtomicU64,
}
impl Histogram {
    /// Records microseconds in each bucket whose upper bound includes this duration. Buckets
    /// are cumulative, and the count also includes observations above the largest finite bound.
    pub(crate) fn observe(&self, elapsed: Duration) {
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(micros, Ordering::Relaxed);
        for (bound, bucket) in BUCKETS_US.iter().zip(&self.buckets) {
            if micros <= *bound {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    fn render(&self, output: &mut String, name: &str) {
        writeln!(output, "# TYPE {name} histogram").unwrap();
        for (bound, bucket) in BUCKETS_US.iter().zip(&self.buckets) {
            writeln!(
                output,
                "{name}_bucket{{le=\"{bound}\"}} {}",
                bucket.load(Ordering::Relaxed)
            )
            .unwrap();
        }
        let count = self.count.load(Ordering::Relaxed);
        writeln!(
            output,
            "{name}_bucket{{le=\"+Inf\"}} {count}\n{name}_count {count}\n{name}_sum {}",
            self.sum_us.load(Ordering::Relaxed)
        )
        .unwrap();
    }
}

/// Process-lifetime counters. Selected endpoints and outstanding work are rendered by the scheduler.
#[derive(Debug, Default)]
pub struct RouterMetrics {
    pub(crate) requests: AtomicU64,
    pub(crate) attempts: AtomicU64,
    pub(crate) retries: AtomicU64,
    pub(crate) failures: AtomicU64,
    pub(crate) rejected: AtomicU64,
    pub(crate) completed: AtomicU64,
    pub(crate) cancelled: AtomicU64,
    pub(crate) stream_errors: AtomicU64,
    pub(crate) timeouts: AtomicU64,
    pub(crate) upstream_5xx: AtomicU64,
    pub(crate) cache_affinity_routes: AtomicU64,
    pub(crate) fallback_routes: AtomicU64,
    pub(crate) load_filtered_routes: AtomicU64,
    pub(crate) unsupported_canonicalization: AtomicU64,
    pub(crate) predicted_match_tokens: AtomicU64,
    pub(crate) event_batches: AtomicU64,
    pub(crate) event_bytes: AtomicU64,
    pub(crate) event_gaps: AtomicU64,
    /// Sequence positions missing when a live gap was detected. Replay can still recover them.
    pub(crate) events_dropped: AtomicU64,
    pub(crate) replay_requests: AtomicU64,
    pub(crate) replay_failures: AtomicU64,
    pub(crate) event_reconnects: AtomicU64,
    pub(crate) tokenize: Histogram,
    pub(crate) index_walk: Histogram,
    /// Elapsed time from handler entry to an accepted upstream frame or an empty response.
    /// Includes preparation and any preceding failed attempts.
    pub(crate) first_byte: Histogram,
}

impl RouterMetrics {
    /// Renders a point-in-time snapshot; first-byte latency is not model TTFT.
    #[must_use]
    pub fn render(&self) -> String {
        let mut output = String::new();
        for (name, value) in [
            ("requests", &self.requests),
            ("upstream_attempts", &self.attempts),
            ("retries", &self.retries),
            ("failures", &self.failures),
            ("rejected", &self.rejected),
            ("completed", &self.completed),
            ("cancelled", &self.cancelled),
            ("stream_errors", &self.stream_errors),
            ("timeouts", &self.timeouts),
            ("upstream_5xx", &self.upstream_5xx),
            ("cache_affinity_routes", &self.cache_affinity_routes),
            ("fallback_routes", &self.fallback_routes),
            ("load_filtered_routes", &self.load_filtered_routes),
            (
                "unsupported_canonicalization",
                &self.unsupported_canonicalization,
            ),
            ("predicted_match_tokens", &self.predicted_match_tokens),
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
        self.tokenize
            .render(&mut output, "pcr_tokenize_duration_us");
        self.index_walk
            .render(&mut output, "pcr_index_walk_duration_us");
        self.first_byte
            .render(&mut output, "pcr_first_byte_duration_us");
        output
    }
}
