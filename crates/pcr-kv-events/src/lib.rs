//! vLLM KV-cache event wire handling and validated domain types.

#![forbid(unsafe_code)]

mod codec;
mod event;
mod wire;

pub use codec::{DecodeError, EventValidationError, decode_event_batch};
pub use event::{
    CacheEvent, CacheMedium, EngineBlockHash, EventBatch, GroupId, KvCacheSpec, RemovedBlockBatch,
    StoredBlock, StoredBlockBatch, TokenId,
};
