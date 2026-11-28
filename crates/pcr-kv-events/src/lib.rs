//! vLLM KV-cache event transport, validation, and corpus support.
//!
//! [`decode_event_batch`] and [`encode_event_batch`] translate between `MessagePack` payloads and
//! validated cache-event types. [`EventSubscriber`] receives live publications, while
//! [`ReplayClient`] restores missed publications. [`EventServer`] provides the same interfaces for
//! protocol validation and the corpus replay tool.
//!
//! The decoder, subscriber, replay client, and domain event types are production APIs. The encoder,
//! corpus, and event server APIs are development and test support only.

#![forbid(unsafe_code)]

mod codec;
mod corpus;
mod event;
mod transport;
mod wire;

pub use codec::{
    DecodeError, EncodeError, EventValidationError, decode_event_batch, encode_event_batch,
};
pub use corpus::{CorpusError, EventCorpus, EventCorpusFrame};
pub use event::{
    CacheEvent, CacheMedium, EngineBlockHash, EventBatch, GroupId, KvCacheSpec, RemovedBlockBatch,
    StoredBlock, StoredBlockBatch, TokenId,
};
pub use transport::{
    EventServer, EventServerConfig, EventServerHandle, EventSubscriber, PublishedEventFrame,
    ReplayClient, ReplayItem, TransportError,
};
