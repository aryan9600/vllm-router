//! Controllable vLLM-compatible replicas for router development.
//!
//! [`MockReplica`] combines HTTP serving, a deterministic block cache, and KV-event publication.
//! [`MockCluster`] runs several replicas in one process. Their handles expose cache, transport, and
//! response faults without exposing the internal task and socket mechanics.
//!
//! All public APIs in this crate are development and test support. The production router does not
//! depend on this crate.

#![forbid(unsafe_code)]

mod cache;
mod cluster;
mod engine;
mod faults;
mod replica;
mod serving;
mod tokenizer;

pub use cache::{BlockCache, CacheAcquisition, CacheError};
pub use cluster::{MockCluster, MockClusterError};
pub use engine::{EngineError, EngineLease, EngineMetrics, MockEngine, MockEngineHandle};
pub use faults::MockFaults;
pub use replica::{MockReplica, MockReplicaConfig, MockReplicaError, MockReplicaHandle};
pub use serving::SyntheticLatency;
pub use tokenizer::{ChatMessage, MockTokenizer};
