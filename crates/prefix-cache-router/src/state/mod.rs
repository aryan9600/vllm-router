//! Cache-event state-plane lifecycle and consumer boundary.
//!
//! [`StatePlane`] starts one ingestion worker for each configured endpoint and owns their shutdown
//! tokens. Workers wrap decoded batches in [`EventEnvelope`] values and pass them through the
//! [`EventConsumer`] boundary, which separates transport processing from cache-state mutation.

mod events;
mod key;
mod residency;
mod sequence;

use std::sync::Arc;
use std::time::Instant;

use pcr_kv_events::EventBatch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::StatePlaneConfig;
use crate::endpoint::{EndpointId, EndpointRegistry};
use crate::metrics::RouterMetrics;

pub(crate) use key::{BlockKey, RouterKeyDeriver};
pub(crate) use residency::ConfirmedResidencyIndex;

/// One decoded event batch with router endpoint metadata.
pub(crate) struct EventEnvelope {
    /// The endpoint that published the batch.
    pub(crate) endpoint: EndpointId,
    /// The endpoint connection generation that received the batch.
    pub(crate) epoch: u64,
    /// The publication sequence assigned by the endpoint.
    pub(crate) sequence: u64,
    /// The local time when the router accepted the publication.
    pub(crate) received_at: Instant,
    /// The decoded cache events in the publication.
    pub(crate) batch: EventBatch,
}

/// Applies decoded endpoint events to router state.
pub(crate) trait EventConsumer: Send + Sync {
    /// Starts a new state generation for an endpoint connection.
    fn begin_epoch(&self, endpoint: &EndpointId, epoch: u64);

    /// Invalidates a failed session immediately.
    fn invalidate(&self, endpoint: &EndpointId, epoch: u64);

    /// Applies one validated event publication to the current endpoint generation.
    fn apply(&self, envelope: EventEnvelope);
}

/// The owned cache-event workers for all configured endpoints.
pub(crate) struct StatePlane {
    /// Stops all endpoint workers during router shutdown.
    cancellation: CancellationToken,
    /// The asynchronous endpoint worker tasks.
    tasks: Vec<JoinHandle<()>>,
}

impl StatePlane {
    /// Starts endpoint workers with an event-confirmed residency consumer.
    pub(crate) fn start(
        registry: &Arc<EndpointRegistry>,
        config: StatePlaneConfig,
        residency: &Arc<ConfirmedResidencyIndex>,
        metrics: &Arc<RouterMetrics>,
    ) -> Self {
        let consumer: Arc<dyn EventConsumer> = residency.clone();
        Self::start_with_consumer(registry, config, &consumer, metrics)
    }

    /// Starts one event-ingestion worker for each registered endpoint.
    fn start_with_consumer(
        registry: &Arc<EndpointRegistry>,
        config: StatePlaneConfig,
        consumer: &Arc<dyn EventConsumer>,
        metrics: &Arc<RouterMetrics>,
    ) -> Self {
        let cancellation = CancellationToken::new();
        let tasks = registry
            .endpoints()
            .iter()
            .enumerate()
            .map(|(index, endpoint)| {
                tokio::spawn(events::run_endpoint_worker(
                    index,
                    Arc::clone(endpoint),
                    Arc::clone(registry),
                    config,
                    Arc::clone(consumer),
                    cancellation.child_token(),
                    Arc::clone(metrics),
                ))
            })
            .collect();
        Self {
            cancellation,
            tasks,
        }
    }

    /// Cancels all endpoint workers and waits for them to stop.
    pub(crate) async fn shutdown(self) {
        self.cancellation.cancel();
        for task in self.tasks {
            let _ = task.await;
        }
    }
}
