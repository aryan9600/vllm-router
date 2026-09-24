//! Validated cache-event domain types shared by producers and consumers.
//!
//! [`EventBatch`] is the decoded publication root. Its [`CacheEvent`] values describe stored,
//! removed, or cleared cache blocks without exposing the `MessagePack` representation.

use rmpv::Value;

/// A tokenizer output value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TokenId(
    /// The tokenizer vocabulary index.
    u32,
);

impl TokenId {
    /// Creates a token ID.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the integer token ID.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A vLLM block hash carried on the event wire.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum EngineBlockHash {
    /// The backward-compatible 64-bit event representation.
    Integer(
        /// The engine-assigned integer hash.
        u64,
    ),
    /// The complete byte representation used by newer hash configurations.
    Bytes(
        /// The opaque engine-assigned hash bytes.
        Box<[u8]>,
    ),
}

/// A vLLM KV-cache group identifier.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct GroupId(
    /// The engine cache-group index.
    u32,
);

impl GroupId {
    /// Creates a group ID.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the integer group ID.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The cache storage medium reported by vLLM.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CacheMedium {
    /// GPU-local cache storage.
    Gpu,
    /// CPU-local cache storage.
    Cpu,
    /// A storage-backed cache tier.
    Storage,
    /// A medium introduced by a newer engine or connector.
    Other(
        /// The unrecognized wire value.
        Box<str>,
    ),
    /// An event that did not identify its storage medium.
    Unspecified,
}

impl From<Option<String>> for CacheMedium {
    /// Maps the optional vLLM medium name into a stable domain value.
    fn from(value: Option<String>) -> Self {
        match value.as_deref() {
            Some("GPU") => Self::Gpu,
            Some("CPU") => Self::Cpu,
            Some("STORAGE") => Self::Storage,
            Some(other) => Self::Other(other.into()),
            None => Self::Unspecified,
        }
    }
}

/// A known vLLM cache specification for one cache group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvCacheSpec {
    /// The vLLM cache-spec class name.
    pub kind: Box<str>,
    /// The sliding-window size when the cache group uses one.
    pub sliding_window: Option<u32>,
}

/// One validated stored cache block.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredBlock {
    /// The engine identity used for parent lookup and removal.
    pub engine_hash: EngineBlockHash,
    /// Exactly one complete block of token IDs.
    pub token_ids: Box<[TokenId]>,
    /// The engine hash input additions for this block, when present.
    pub extra_key: Option<Value>,
}

/// A group of blocks announced by one `BlockStored` event.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredBlockBatch {
    /// The engine hash immediately before the first announced block.
    pub parent_hash: Option<EngineBlockHash>,
    /// The validated, block-sized announcements.
    pub blocks: Box<[StoredBlock]>,
    /// The number of tokens in every block.
    pub block_size: u32,
    /// The legacy numeric `LoRA` identifier.
    pub lora_id: Option<i64>,
    /// The stable `LoRA` name used by newer engines.
    pub lora_name: Option<Box<str>>,
    /// The cache storage medium.
    pub medium: CacheMedium,
    /// The cache group that owns these blocks.
    pub group_id: GroupId,
    /// The cache specification reported for the group.
    pub cache_spec: Option<KvCacheSpec>,
    /// The storage locality reported by an external cache connector.
    pub locality: Option<Box<str>>,
}

/// Blocks removed by one `BlockRemoved` event.
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedBlockBatch {
    /// The removed engine block identities.
    pub engine_hashes: Box<[EngineBlockHash]>,
    /// The cache storage medium.
    pub medium: CacheMedium,
    /// The cache group that owned these blocks.
    pub group_id: GroupId,
    /// The storage locality reported by an external cache connector.
    pub locality: Option<Box<str>>,
}

/// A validated vLLM cache lifecycle event.
#[derive(Clone, Debug, PartialEq)]
pub enum CacheEvent {
    /// One or more blocks became resident.
    BlockStored(
        /// The stored blocks and their shared metadata.
        StoredBlockBatch,
    ),
    /// One or more physical blocks were removed.
    BlockRemoved(
        /// The removed block identities and their shared metadata.
        RemovedBlockBatch,
    ),
    /// The endpoint cleared its complete cache state.
    AllBlocksCleared,
}

/// A validated batch published by one vLLM engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EventBatch {
    /// The publisher timestamp.
    pub timestamp: f64,
    /// Cache lifecycle events in publisher order.
    pub events: Box<[CacheEvent]>,
    /// The data-parallel rank added by the publisher, when present.
    pub data_parallel_rank: Option<u32>,
}
