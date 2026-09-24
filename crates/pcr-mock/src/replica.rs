//! Lifecycle and controls for one mock vLLM replica.
//!
//! [`MockReplica::start`] composes the synthetic HTTP service, cache-engine task, event publisher,
//! and replay server. [`MockReplicaHandle`] exposes scenario controls while [`MockReplica`] retains
//! ownership for ordered shutdown.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use pcr_kv_events::{EventServer, EventServerConfig, EventServerHandle, TransportError};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::cache::CacheError;
use crate::engine::{EngineError, MockEngine, MockEngineHandle};
use crate::faults::MockFaults;
use crate::serving::{ServingState, SyntheticLatency, router};

/// Configuration for one mock replica.
#[derive(Clone, Debug)]
pub struct MockReplicaConfig {
    /// The HTTP listen address.
    pub listen: SocketAddr,
    /// The ZMQ PUB bind endpoint.
    pub event_endpoint: String,
    /// The ZMQ replay bind endpoint.
    pub replay_endpoint: String,
    /// The event topic.
    pub topic: String,
    /// Tokens in one cache block.
    pub block_size: usize,
    /// Physical blocks in the fixed pool.
    pub block_count: usize,
    /// Buffered event batches.
    pub replay_buffer_steps: usize,
    /// Bounded publisher queue size.
    pub event_high_water_mark: usize,
    /// Synthetic serving delays.
    pub latency: SyntheticLatency,
}

impl MockReplicaConfig {
    /// Creates a local configuration from three port numbers.
    #[must_use]
    pub fn local(http_port: u16, event_port: u16, replay_port: u16) -> Self {
        Self {
            listen: SocketAddr::from(([127, 0, 0, 1], http_port)),
            event_endpoint: format!("tcp://127.0.0.1:{event_port}"),
            replay_endpoint: format!("tcp://127.0.0.1:{replay_port}"),
            topic: "mock".to_owned(),
            block_size: 16,
            block_count: 128,
            replay_buffer_steps: 10_000,
            event_high_water_mark: 100_000,
            latency: SyntheticLatency {
                prefill_per_token: Duration::ZERO,
                decode_per_token: Duration::ZERO,
            },
        }
    }
}

/// A mock replica start or shutdown error.
#[derive(Debug, Error)]
pub enum MockReplicaError {
    /// A cache size is invalid.
    #[error(transparent)]
    Cache(
        /// The invalid cache configuration.
        #[from]
        CacheError,
    ),
    /// The engine failed.
    #[error(transparent)]
    Engine(
        /// The cache-engine failure.
        #[from]
        EngineError,
    ),
    /// The event transport failed.
    #[error(transparent)]
    Transport(
        /// The event transport failure.
        #[from]
        TransportError,
    ),
    /// The HTTP listener or server failed.
    #[error("mock HTTP server failed: {0}")]
    Http(
        /// The listener or server I/O failure.
        #[from]
        std::io::Error,
    ),
    /// The HTTP task failed.
    #[error("mock HTTP task failed: {0}")]
    Join(
        /// The HTTP task join failure.
        #[from]
        tokio::task::JoinError,
    ),
}

/// Cloneable scenario controls for one running replica.
#[derive(Clone)]
pub struct MockReplicaHandle {
    /// Bound HTTP address.
    http_address: SocketAddr,
    /// Bound event publication endpoint.
    event_endpoint: Arc<str>,
    /// Bound replay endpoint.
    replay_endpoint: Arc<str>,
    /// Cache-engine command interface.
    engine: MockEngineHandle,
    /// Event publication and fault controls.
    events: EventServerHandle,
    /// HTTP fault controls.
    faults: Arc<MockFaults>,
    /// Synthetic publisher generation.
    epoch: Arc<AtomicU64>,
}

impl MockReplicaHandle {
    /// Returns the HTTP address.
    #[must_use]
    pub const fn http_address(&self) -> SocketAddr {
        self.http_address
    }

    /// Returns the event endpoint.
    #[must_use]
    pub fn event_endpoint(&self) -> &str {
        &self.event_endpoint
    }

    /// Returns the replay endpoint.
    #[must_use]
    pub fn replay_endpoint(&self) -> &str {
        &self.replay_endpoint
    }

    /// Returns the current synthetic endpoint epoch.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Clears the cache and emits `AllBlocksCleared`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the engine or publisher stopped.
    pub async fn clear_cache(&self) -> Result<(), EngineError> {
        self.engine.clear().await
    }

    /// Drops the next event batches.
    pub fn drop_next_events(&self, count: usize) {
        self.events.drop_next(count);
    }

    /// Delays future event batches.
    pub fn set_event_delay(&self, delay: Duration) {
        self.events.set_delay(delay);
    }

    /// Enables or disables replay replies.
    pub fn set_replay_available(&self, available: bool) {
        self.events.set_replay_available(available);
    }

    /// Starts a new event epoch with sequence zero.
    pub async fn restart_epoch(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.events.restart_epoch().await;
    }

    /// Fails the next request before response headers.
    pub fn fail_before_next_response(&self) {
        self.faults.fail_before_next_response();
    }

    /// Fails the next stream after its first body frame.
    pub fn fail_after_next_first_frame(&self) {
        self.faults.fail_after_next_first_frame();
    }

    /// Enables or disables a stalled metrics endpoint.
    pub fn set_metrics_stalled(&self, stalled: bool) {
        self.faults.set_metrics_stalled(stalled);
    }
}

/// One running mock HTTP server, cache engine, and event service.
pub struct MockReplica {
    /// Scenario-control interface.
    handle: MockReplicaHandle,
    /// Owned cache-engine task.
    engine: MockEngine,
    /// Owned publication and replay tasks.
    events: EventServer,
    /// HTTP shutdown signal.
    cancellation: CancellationToken,
    /// Owned HTTP server task.
    http_task: JoinHandle<Result<(), std::io::Error>>,
}

impl MockReplica {
    /// Starts one mock replica.
    ///
    /// # Errors
    ///
    /// Returns [`MockReplicaError`] if a cache, socket, or task cannot start.
    pub async fn start(config: MockReplicaConfig) -> Result<Self, MockReplicaError> {
        if config.block_size == 0 || config.block_count == 0 {
            return Err(CacheError::InvalidSize.into());
        }
        let listener = TcpListener::bind(config.listen).await?;
        let http_address = listener.local_addr()?;
        let events = EventServer::start(EventServerConfig {
            publish_endpoint: config.event_endpoint.clone(),
            replay_endpoint: config.replay_endpoint.clone(),
            topic: config.topic,
            buffer_steps: config.replay_buffer_steps,
            high_water_mark: config.event_high_water_mark,
        })
        .await?;
        let engine = MockEngine::start(config.block_size, config.block_count, events.handle())?;
        let faults = Arc::new(MockFaults::default());
        let app = router(ServingState {
            engine: engine.handle(),
            faults: Arc::clone(&faults),
            latency: config.latency,
        });
        let cancellation = CancellationToken::new();
        let shutdown = cancellation.child_token();
        let http_task = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown.cancelled_owned())
                .await
        });
        let handle = MockReplicaHandle {
            http_address,
            event_endpoint: config.event_endpoint.into(),
            replay_endpoint: config.replay_endpoint.into(),
            engine: engine.handle(),
            events: events.handle(),
            faults,
            epoch: Arc::new(AtomicU64::new(0)),
        };
        Ok(Self {
            handle,
            engine,
            events,
            cancellation,
            http_task,
        })
    }

    /// Returns the scenario controls.
    #[must_use]
    pub fn handle(&self) -> MockReplicaHandle {
        self.handle.clone()
    }

    /// Stops all replica tasks.
    ///
    /// # Errors
    ///
    /// Returns [`MockReplicaError`] if an HTTP or event task failed.
    pub async fn shutdown(self) -> Result<(), MockReplicaError> {
        self.cancellation.cancel();
        self.http_task.await??;
        self.engine.shutdown().await;
        self.events.shutdown().await?;
        Ok(())
    }
}
