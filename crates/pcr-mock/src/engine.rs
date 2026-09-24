//! Serialized cache-engine command processing.
//!
//! [`MockEngine`] owns the mutable [`BlockCache`] on one task. Callers use [`MockEngineHandle`] to
//! acquire and release request leases or clear the cache. Every cache mutation publishes its
//! resulting lifecycle events through the event server.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use pcr_kv_events::{EventBatch, EventServerHandle, TransportError};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::cache::{BlockCache, CacheError};

/// A mock engine command or publication error.
#[derive(Debug, Error)]
pub enum EngineError {
    /// The cache operation failed.
    #[error(transparent)]
    Cache(
        /// The cache operation failure.
        #[from]
        CacheError,
    ),
    /// Event publication failed.
    #[error(transparent)]
    Transport(
        /// The event publication failure.
        #[from]
        TransportError,
    ),
    /// The engine task has stopped.
    #[error("mock engine is stopped")]
    Stopped,
}

/// A request lease returned by the cache engine.
#[derive(Clone, Debug)]
pub struct EngineLease {
    /// The lease identifier.
    pub id: u64,
    /// The prompt tokens already cached.
    pub cached_tokens: usize,
}

/// Cumulative mock engine counters.
#[derive(Default)]
pub struct EngineMetrics {
    /// Successfully acquired requests.
    requests: AtomicU64,
    /// Prompt tokens received by successful requests.
    prompt_tokens: AtomicU64,
    /// Prompt tokens served from cache.
    cached_tokens: AtomicU64,
}

impl EngineMetrics {
    /// Returns the request count.
    #[must_use]
    pub fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    /// Returns the prompt token count.
    #[must_use]
    pub fn prompt_tokens(&self) -> u64 {
        self.prompt_tokens.load(Ordering::Relaxed)
    }

    /// Returns the cached prompt token count.
    #[must_use]
    pub fn cached_tokens(&self) -> u64 {
        self.cached_tokens.load(Ordering::Relaxed)
    }
}

/// One operation serialized through the cache-owner task.
enum EngineCommand {
    /// Acquires complete prompt blocks for one request.
    Acquire {
        /// Tokenized prompt input.
        token_ids: Vec<u32>,
        /// Channel that receives the lease or error.
        response: oneshot::Sender<Result<EngineLease, EngineError>>,
    },
    /// Releases the blocks held by one request.
    Release {
        /// Lease returned by an earlier acquisition.
        lease_id: u64,
        /// Channel that receives completion or an error.
        response: oneshot::Sender<Result<(), EngineError>>,
    },
    /// Clears all cache blocks and leases.
    Clear {
        /// Channel that receives publication completion or an error.
        response: oneshot::Sender<Result<(), EngineError>>,
    },
    /// Stops command processing after earlier commands complete.
    Stop,
}

/// A cloneable high-level interface to the single-owner cache task.
#[derive(Clone)]
pub struct MockEngineHandle {
    /// Bounded command channel to the cache owner.
    sender: mpsc::Sender<EngineCommand>,
    /// Counters updated by the cache owner.
    metrics: Arc<EngineMetrics>,
}

impl MockEngineHandle {
    /// Acquires the complete prompt blocks.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if cache allocation, event publication, or the task fails.
    pub async fn acquire(&self, token_ids: Vec<u32>) -> Result<EngineLease, EngineError> {
        let (sender, receiver) = oneshot::channel();
        self.sender
            .send(EngineCommand::Acquire {
                token_ids,
                response: sender,
            })
            .await
            .map_err(|_| EngineError::Stopped)?;
        receiver.await.map_err(|_| EngineError::Stopped)?
    }

    /// Releases a request lease.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the lease or task is invalid.
    pub async fn release(&self, lease_id: u64) -> Result<(), EngineError> {
        let (sender, receiver) = oneshot::channel();
        self.sender
            .send(EngineCommand::Release {
                lease_id,
                response: sender,
            })
            .await
            .map_err(|_| EngineError::Stopped)?;
        receiver.await.map_err(|_| EngineError::Stopped)?
    }

    /// Clears the complete cache.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if event publication or the task fails.
    pub async fn clear(&self) -> Result<(), EngineError> {
        let (sender, receiver) = oneshot::channel();
        self.sender
            .send(EngineCommand::Clear { response: sender })
            .await
            .map_err(|_| EngineError::Stopped)?;
        receiver.await.map_err(|_| EngineError::Stopped)?
    }

    /// Returns the engine counters.
    #[must_use]
    pub fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }
}

/// The owned cache engine task.
///
/// It serializes cache operations and publishes their events through the event server.
pub struct MockEngine {
    /// Cloneable command and metrics interface.
    handle: MockEngineHandle,
    /// Task that owns and mutates the cache.
    task: JoinHandle<()>,
}

impl MockEngine {
    /// Starts one cache owner task.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the cache sizes are invalid.
    pub fn start(
        block_size: usize,
        block_count: usize,
        publisher: EventServerHandle,
    ) -> Result<Self, EngineError> {
        let cache = BlockCache::new(block_size, block_count)?;
        let (sender, receiver) = mpsc::channel(128);
        let metrics = Arc::new(EngineMetrics::default());
        let task = tokio::spawn(run_engine(cache, receiver, publisher, Arc::clone(&metrics)));
        Ok(Self {
            handle: MockEngineHandle { sender, metrics },
            task,
        })
    }

    /// Returns the high-level engine interface.
    #[must_use]
    pub fn handle(&self) -> MockEngineHandle {
        self.handle.clone()
    }

    /// Stops the engine task.
    pub async fn shutdown(self) {
        let _ = self.handle.sender.send(EngineCommand::Stop).await;
        let _ = self.task.await;
    }
}

/// Applies commands in order and sends each result to its requester.
async fn run_engine(
    mut cache: BlockCache,
    mut receiver: mpsc::Receiver<EngineCommand>,
    publisher: EventServerHandle,
    metrics: Arc<EngineMetrics>,
) {
    while let Some(command) = receiver.recv().await {
        match command {
            EngineCommand::Acquire {
                token_ids,
                response,
            } => {
                let prompt_tokens = token_ids.len();
                let result = match cache.acquire(&token_ids) {
                    Ok(acquisition) => {
                        let publish_result = publish_events(&publisher, acquisition.events).await;
                        publish_result.map(|()| EngineLease {
                            id: acquisition.lease_id,
                            cached_tokens: acquisition.cached_tokens,
                        })
                    }
                    Err(error) => Err(error.into()),
                };
                if let Ok(lease) = &result {
                    metrics.requests.fetch_add(1, Ordering::Relaxed);
                    metrics.prompt_tokens.fetch_add(
                        u64::try_from(prompt_tokens).unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                    metrics.cached_tokens.fetch_add(
                        u64::try_from(lease.cached_tokens).unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                }
                let _ = response.send(result);
            }
            EngineCommand::Release { lease_id, response } => {
                let _ = response.send(cache.release(lease_id).map_err(EngineError::from));
            }
            EngineCommand::Clear { response } => {
                let event = cache.clear();
                let _ = response.send(publish_events(&publisher, vec![event]).await);
            }
            EngineCommand::Stop => break,
        }
    }
}

/// Publishes one non-empty group of cache events with engine metadata.
async fn publish_events(
    publisher: &EventServerHandle,
    events: Vec<pcr_kv_events::CacheEvent>,
) -> Result<(), EngineError> {
    if events.is_empty() {
        return Ok(());
    }
    publisher
        .publish(&EventBatch {
            timestamp: unix_timestamp(),
            events: events.into_boxed_slice(),
            data_parallel_rank: Some(0),
        })
        .await?;
    Ok(())
}

/// Returns the current Unix timestamp for an event batch.
fn unix_timestamp() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |duration| duration.as_secs_f64())
}
