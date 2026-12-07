//! Per-endpoint cache-event ingestion and replay recovery.
//!
//! [`run_endpoint_worker`] owns one endpoint session at a time. A session subscribes to live
//! publications, uses replay to establish sequence continuity, and sends validated batches to an
//! [`EventConsumer`]. Connection failures end the session and start a delayed reconnect.

use crate::metrics::RouterMetrics;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use pcr_kv_events::{
    DecodeError, EventSubscriber, PublishedEventFrame, ReplayClient, ReplayItem, TransportError,
    decode_event_batch,
};
use thiserror::Error;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use super::sequence::{SequenceAction, SequenceTracker};
use super::{EventConsumer, EventEnvelope};
use crate::config::StatePlaneConfig;
use crate::endpoint::{Endpoint, EndpointRegistry, EventState};

/// A cache-event session or recovery failure.
#[derive(Debug, Error)]
enum IngestionError {
    /// The event transport failed.
    #[error(transparent)]
    Transport(
        /// The transport operation that failed.
        #[from]
        TransportError,
    ),
    /// An event payload failed validation.
    #[error(transparent)]
    Decode(
        /// The invalid event payload.
        #[from]
        DecodeError,
    ),
    /// A publication did not use the configured topic.
    #[error("received event topic does not match the configured topic")]
    Topic,
    /// A replay returned a non-contiguous sequence.
    #[error("replay expected sequence {expected}, received {received}")]
    ReplaySequence {
        /// The next required sequence.
        expected: u64,
        /// The sequence returned by replay.
        received: u64,
    },
    /// Replay ended before it restored the live sequence.
    #[error("replay ended before sequence {target}; next sequence is {next:?}")]
    ReplayIncomplete {
        /// The held live sequence.
        target: u64,
        /// The next sequence after replay.
        next: Option<u64>,
    },
    /// A replay exceeded its event limit.
    #[error("replay exceeded its configured event limit")]
    ReplayLimit,
    /// A replay exceeded its time limit.
    #[error("replay exceeded its configured timeout")]
    ReplayTimeout,
    /// The publisher started a new sequence epoch.
    #[error("publisher sequence restarted")]
    PublisherRestart,
    /// A transport connection did not complete within the configured replay timeout.
    #[error("event transport connect timed out")]
    ConnectTimeout,
    /// The router is shutting down.
    #[error("event ingestion was cancelled")]
    Cancelled,
}

/// Maintains event ingestion for one endpoint until the router shuts down.
///
/// Each iteration creates a new transport session. A failed session is logged and retried after
/// the configured reconnect delay.
pub(super) async fn run_endpoint_worker(
    index: usize,
    endpoint: Arc<Endpoint>,
    registry: Arc<EndpointRegistry>,
    config: StatePlaneConfig,
    consumer: Arc<dyn EventConsumer>,
    cancellation: CancellationToken,
    metrics: Arc<RouterMetrics>,
) {
    loop {
        if cancellation.is_cancelled() {
            return;
        }
        let result = run_session(
            index,
            &endpoint,
            &registry,
            config,
            Arc::clone(&consumer),
            cancellation.child_token(),
            &metrics,
        )
        .await;
        if cancellation.is_cancelled() {
            return;
        }
        if let Err(error) = result {
            metrics.event_reconnects.fetch_add(1, Ordering::Relaxed);
            warn!(endpoint = endpoint.id().as_str(), %error, "event session stopped");
        }
        tokio::select! {
            () = cancellation.cancelled() => return,
            () = sleep(config.reconnect_delay) => {}
        }
    }
}

/// Connects the live and replay transports and assigns a new endpoint epoch.
///
/// The endpoint becomes disconnected when the connected loop returns, even when the loop returns
/// an error.
async fn run_session(
    index: usize,
    endpoint: &Arc<Endpoint>,
    registry: &Arc<EndpointRegistry>,
    config: StatePlaneConfig,
    consumer: Arc<dyn EventConsumer>,
    cancellation: CancellationToken,
    metrics: &RouterMetrics,
) -> Result<(), IngestionError> {
    let mut subscriber = tokio::select! {
        () = cancellation.cancelled() => return Err(IngestionError::Cancelled),
        result = timeout(config.replay_timeout, EventSubscriber::connect(endpoint.event_address(), endpoint.event_topic())) => {
            result.map_err(|_| IngestionError::ConnectTimeout)??
        }
    };
    let mut replay = tokio::select! {
        () = cancellation.cancelled() => return Err(IngestionError::Cancelled),
        result = timeout(config.replay_timeout, ReplayClient::connect(endpoint.replay_address())) => result.map_err(|_| IngestionError::ConnectTimeout)??,
    };
    let epoch = registry.begin_event_epoch(index).await;
    consumer.begin_epoch(endpoint.id(), epoch);

    let result = run_connected(
        endpoint,
        epoch,
        &mut subscriber,
        &mut replay,
        config,
        Arc::clone(&consumer),
        cancellation,
        registry,
        index,
        metrics,
    )
    .await;
    consumer.invalidate(endpoint.id(), epoch);
    registry
        .record_event_state(index, epoch, EventState::Disconnected)
        .await;
    result
}

/// Processes live events and uses replay when it detects a sequence gap.
///
/// The endpoint is synchronized only after the initial replay completes. Duplicate live events
/// are ignored, and a publisher restart ends the session so that a new epoch can start.
#[allow(clippy::too_many_arguments)]
async fn run_connected(
    endpoint: &Endpoint,
    epoch: u64,
    subscriber: &mut EventSubscriber,
    replay: &mut ReplayClient,
    config: StatePlaneConfig,
    consumer: Arc<dyn EventConsumer>,
    cancellation: CancellationToken,
    registry: &EndpointRegistry,
    index: usize,
    metrics: &RouterMetrics,
) -> Result<(), IngestionError> {
    let mut tracker = SequenceTracker::default();
    recover(
        replay,
        endpoint,
        epoch,
        &mut tracker,
        None,
        config,
        consumer.as_ref(),
        &cancellation,
        metrics,
    )
    .await?;
    registry
        .record_event_state(index, epoch, EventState::Synchronized)
        .await;
    debug!(
        endpoint = endpoint.id().as_str(),
        epoch, "event stream synchronized"
    );

    let mut health_tick = tokio::time::interval(config.reconnect_delay);
    loop {
        let frame = tokio::select! {
            () = cancellation.cancelled() => return Ok(()),
            frame = subscriber.receive() => frame?,
            _ = health_tick.tick() => {
                if !registry.event_session_current(index, epoch).await { return Err(IngestionError::PublisherRestart); }
                continue;
            }
        };
        match tracker.classify_frame(frame.sequence, &frame.payload) {
            SequenceAction::Accept => {
                apply_frame(
                    endpoint,
                    epoch,
                    &frame,
                    &mut tracker,
                    consumer.as_ref(),
                    metrics,
                )?;
            }
            SequenceAction::Duplicate => {}
            SequenceAction::Restart => return Err(IngestionError::PublisherRestart),
            SequenceAction::Gap { expected } => {
                metrics.event_gaps.fetch_add(1, Ordering::Relaxed);
                metrics
                    .events_dropped
                    .fetch_add(frame.sequence - expected, Ordering::Relaxed);
                registry
                    .record_event_state(index, epoch, EventState::Recovering)
                    .await;
                recover(
                    replay,
                    endpoint,
                    epoch,
                    &mut tracker,
                    Some(frame.sequence),
                    config,
                    consumer.as_ref(),
                    &cancellation,
                    metrics,
                )
                .await?;
                if tracker.classify_frame(frame.sequence, &frame.payload) == SequenceAction::Accept
                {
                    apply_frame(
                        endpoint,
                        epoch,
                        &frame,
                        &mut tracker,
                        consumer.as_ref(),
                        metrics,
                    )?;
                }
                registry
                    .record_event_state(index, epoch, EventState::Synchronized)
                    .await;
                debug!(
                    endpoint = endpoint.id().as_str(),
                    expected, "event gap recovered"
                );
            }
        }
    }
}

/// Replays events from the tracker's next expected sequence.
///
/// Replay must remain contiguous, finish before the timeout, and not exceed the configured event
/// limit. For gap recovery, it must reach the held live event before processing can continue.
#[allow(clippy::too_many_arguments)]
async fn recover(
    replay: &mut ReplayClient,
    endpoint: &Endpoint,
    epoch: u64,
    tracker: &mut SequenceTracker,
    target: Option<u64>,
    config: StatePlaneConfig,
    consumer: &dyn EventConsumer,
    cancellation: &CancellationToken,
    metrics: &RouterMetrics,
) -> Result<(), IngestionError> {
    metrics.replay_requests.fetch_add(1, Ordering::Relaxed);
    let start = tracker.expected().unwrap_or(0);
    let operation = timeout(config.replay_timeout, async {
        replay.request(start).await?;
        let mut received = 0_usize;
        loop {
            match replay.receive().await? {
                ReplayItem::End => break,
                ReplayItem::Event(frame) => {
                    match validate_replay_sequence(
                        tracker,
                        frame.sequence,
                        &mut received,
                        config.replay_max_events,
                    )? {
                        SequenceAction::Accept => {
                            apply_frame(endpoint, epoch, &frame, tracker, consumer, metrics)?;
                        }
                        SequenceAction::Duplicate => {}
                        SequenceAction::Gap { .. } | SequenceAction::Restart => unreachable!(),
                    }
                }
            }
        }
        validate_replay_completion(tracker, target)
    });
    tokio::select! {
        () = cancellation.cancelled() => Err(IngestionError::Cancelled),
        result = operation => {
            let result = result.map_err(|_| IngestionError::ReplayTimeout).and_then(std::convert::identity);
            if result.is_err() { metrics.replay_failures.fetch_add(1, Ordering::Relaxed); }
            result
        },
    }
}

/// Validates one replay sequence and accounts for the replay event limit.
///
/// Contiguous events and duplicates can continue through replay. Gaps and sequence restarts make
/// the replay invalid.
fn validate_replay_sequence(
    tracker: &SequenceTracker,
    sequence: u64,
    received: &mut usize,
    maximum: usize,
) -> Result<SequenceAction, IngestionError> {
    *received += 1;
    if *received > maximum {
        return Err(IngestionError::ReplayLimit);
    }
    match tracker.classify(sequence) {
        action @ (SequenceAction::Accept | SequenceAction::Duplicate) => Ok(action),
        SequenceAction::Gap { expected } => Err(IngestionError::ReplaySequence {
            expected,
            received: sequence,
        }),
        SequenceAction::Restart => Err(IngestionError::PublisherRestart),
    }
}

/// Checks that replay filled every position before the held live frame. If the next expected
/// number equals the target, the caller can supply that frame from the live socket.
fn validate_replay_completion(
    tracker: &SequenceTracker,
    target: Option<u64>,
) -> Result<(), IngestionError> {
    if let Some(target) = target
        && tracker.expected().is_none_or(|next| next < target)
    {
        return Err(IngestionError::ReplayIncomplete {
            target,
            next: tracker.expected(),
        });
    }
    Ok(())
}

/// Validates and decodes one frame before applying it to the event consumer.
///
/// The tracker advances only after the consumer receives the decoded batch.
fn apply_frame(
    endpoint: &Endpoint,
    epoch: u64,
    frame: &PublishedEventFrame,
    tracker: &mut SequenceTracker,
    consumer: &dyn EventConsumer,
    metrics: &RouterMetrics,
) -> Result<(), IngestionError> {
    // The SUB socket subscribes by prefix. Only an exact topic belongs to this worker's stream.
    if frame.topic.as_ref() != endpoint.event_topic().as_bytes() {
        return Err(IngestionError::Topic);
    }
    let batch = decode_event_batch(&frame.payload)?;
    metrics.event_batches.fetch_add(1, Ordering::Relaxed);
    metrics.event_bytes.fetch_add(
        u64::try_from(frame.payload.len()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
    consumer.apply(EventEnvelope {
        endpoint: endpoint.id().clone(),
        epoch,
        sequence: frame.sequence,
        received_at: Instant::now(),
        batch,
    });
    tracker.accept_frame(frame.sequence, &frame.payload);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_contiguous_bounded_replay() {
        let mut tracker = SequenceTracker::default();
        tracker.accept(3);
        let mut received = 0;

        assert_eq!(
            validate_replay_sequence(&tracker, 4, &mut received, 2)
                .expect("sequence four must be accepted"),
            SequenceAction::Accept
        );
        tracker.accept(4);
        assert_eq!(
            validate_replay_sequence(&tracker, 5, &mut received, 2)
                .expect("sequence five must be accepted"),
            SequenceAction::Accept
        );
        tracker.accept(5);
        validate_replay_completion(&tracker, Some(6)).expect("gap must be recovered");
    }

    #[test]
    fn rejects_incomplete_non_contiguous_and_oversized_replays() {
        let mut tracker = SequenceTracker::default();
        tracker.accept(3);
        let mut received = 0;

        assert!(matches!(
            validate_replay_sequence(&tracker, 5, &mut received, 2),
            Err(IngestionError::ReplaySequence {
                expected: 4,
                received: 5
            })
        ));
        assert!(matches!(
            validate_replay_completion(&tracker, Some(6)),
            Err(IngestionError::ReplayIncomplete { target: 6, .. })
        ));
        received = 2;
        assert!(matches!(
            validate_replay_sequence(&tracker, 4, &mut received, 2),
            Err(IngestionError::ReplayLimit)
        ));
    }
}
