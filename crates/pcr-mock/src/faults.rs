//! Thread-safe fault controls for mock HTTP and metrics behavior.
//!
//! [`MockFaults`] separates scenario control from request handling. Public methods arm faults, and
//! crate-private methods consume one-shot faults or read persistent state from serving handlers.

use std::sync::atomic::{AtomicBool, Ordering};

/// One-shot and persistent mock HTTP faults.
#[derive(Default)]
pub struct MockFaults {
    /// Whether the next request fails before its response.
    fail_before_response: AtomicBool,
    /// Whether the next stream fails after one frame.
    fail_after_first_frame: AtomicBool,
    /// Whether metrics requests remain pending.
    stall_metrics: AtomicBool,
}

impl MockFaults {
    /// Fails the next completion before response headers.
    pub fn fail_before_next_response(&self) {
        self.fail_before_response.store(true, Ordering::Release);
    }

    /// Fails the next streaming completion after its first frame.
    pub fn fail_after_next_first_frame(&self) {
        self.fail_after_first_frame.store(true, Ordering::Release);
    }

    /// Enables or disables a stalled metrics response.
    pub fn set_metrics_stalled(&self, stalled: bool) {
        self.stall_metrics.store(stalled, Ordering::Release);
    }

    /// Consumes and returns the pre-response failure flag.
    pub(crate) fn consume_before_response(&self) -> bool {
        self.fail_before_response.swap(false, Ordering::AcqRel)
    }

    /// Consumes and returns the post-first-frame failure flag.
    pub(crate) fn consume_after_first_frame(&self) -> bool {
        self.fail_after_first_frame.swap(false, Ordering::AcqRel)
    }

    /// Returns whether metrics responses must remain pending.
    pub(crate) fn metrics_stalled(&self) -> bool {
        self.stall_metrics.load(Ordering::Acquire)
    }
}
