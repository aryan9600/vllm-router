//! Cache-event sequence tracking for one endpoint session.
//!
//! [`SequenceTracker`] classifies live and replay publications before the state plane applies
//! them. It detects duplicates, missing publications, and publisher restarts without performing
//! transport or state mutations.

/// The required action for one received sequence number.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SequenceAction {
    /// The event is the next event in the sequence.
    Accept,
    /// The event was already applied.
    Duplicate,
    /// One or more earlier events are missing.
    Gap {
        /// The first missing sequence number.
        expected: u64,
    },
    /// The publisher sequence returned to zero.
    Restart,
}

/// The next sequence expected from one endpoint epoch.
#[derive(Debug, Default)]
pub(super) struct SequenceTracker {
    /// The sequence number required for the next contiguous event.
    next: Option<u64>,
    /// Distinguishes a queued duplicate of sequence zero from a new publisher generation.
    zero_payload: Option<blake3::Hash>,
}

impl SequenceTracker {
    /// Returns the next required sequence, or `None` before the first accepted event.
    pub(super) const fn expected(&self) -> Option<u64> {
        self.next
    }

    /// Compares a received sequence with the next required sequence.
    pub(super) const fn classify(&self, sequence: u64) -> SequenceAction {
        let Some(expected) = self.next else {
            return SequenceAction::Accept;
        };
        if sequence == expected {
            return SequenceAction::Accept;
        }
        if sequence == 0 && expected != 0 {
            return SequenceAction::Restart;
        }
        if sequence < expected {
            return SequenceAction::Duplicate;
        }
        SequenceAction::Gap { expected }
    }

    /// Replay may deliver sequence zero while the same live frame waits on the subscriber.
    /// Its payload digest identifies that duplicate when the subscriber later drains its queue.
    pub(super) fn classify_frame(&self, sequence: u64, payload: &[u8]) -> SequenceAction {
        if sequence == 0 && self.zero_payload == Some(blake3::hash(payload)) {
            SequenceAction::Duplicate
        } else {
            self.classify(sequence)
        }
    }

    pub(super) fn accept_frame(&mut self, sequence: u64, payload: &[u8]) {
        if sequence == 0 {
            self.zero_payload = Some(blake3::hash(payload));
        }
        self.accept(sequence);
    }

    /// Records an applied sequence and advances the expected value.
    pub(super) const fn accept(&mut self, sequence: u64) {
        self.next = Some(sequence.wrapping_add(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_replayed_zero_but_detects_new_zero_payload() {
        let mut tracker = SequenceTracker::default();
        tracker.accept_frame(0, b"first-generation");
        tracker.accept(4);
        assert_eq!(
            tracker.classify_frame(0, b"first-generation"),
            SequenceAction::Duplicate
        );
        assert_eq!(
            tracker.classify_frame(0, b"new-generation"),
            SequenceAction::Restart
        );
    }

    #[test]
    fn identifies_contiguous_duplicate_gap_and_restart_sequences() {
        let mut tracker = SequenceTracker::default();
        assert_eq!(tracker.classify(7), SequenceAction::Accept);
        tracker.accept(7);
        assert_eq!(tracker.classify(7), SequenceAction::Duplicate);
        assert_eq!(tracker.classify(9), SequenceAction::Gap { expected: 8 });
        assert_eq!(tracker.classify(0), SequenceAction::Restart);
        assert_eq!(tracker.classify(8), SequenceAction::Accept);
    }
}
