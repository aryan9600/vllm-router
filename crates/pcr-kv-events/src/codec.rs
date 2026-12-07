//! `MessagePack` conversion and cache-event validation.
//!
//! [`decode_event_batch`] rejects malformed wire data before it reaches router state. The encoder
//! performs the reverse conversion for protocol validation and corpus replay tools.

use thiserror::Error;

use crate::event::{
    CacheEvent, CacheMedium, EngineBlockHash, EventBatch, GroupId, KvCacheSpec, RemovedBlockBatch,
    StoredBlock, StoredBlockBatch, TokenId,
};
use crate::wire::{
    EncodedCacheEvent, EncodedEngineBlockHash, EncodedEventBatch, WireCacheEvent,
    WireEngineBlockHash, WireEventBatch,
};

/// A `MessagePack` or event-shape error.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// The payload is not a valid vLLM `MessagePack` batch.
    #[error("failed to decode vLLM MessagePack: {0}")]
    MessagePack(
        /// The `MessagePack` decoder failure.
        #[from]
        rmp_serde::decode::Error,
    ),
    /// One event has an invalid relationship between its fields.
    #[error("event {index} is invalid: {source}")]
    InvalidEvent {
        /// The zero-based event position in the batch.
        index: usize,
        /// The event validation failure.
        #[source]
        source: EventValidationError,
    },
}

/// A failure while encoding a validated event batch.
///
/// Development and test support only.
#[derive(Debug, Error)]
#[error("failed to encode vLLM MessagePack: {0}")]
pub struct EncodeError(
    /// The `MessagePack` encoder failure.
    #[from]
    rmp_serde::encode::Error,
);

/// A structural error in a decoded cache event.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum EventValidationError {
    /// Stored events must contain at least one block hash.
    #[error("BlockStored has no block hashes")]
    EmptyStoredEvent,
    /// A cache block cannot contain zero tokens.
    #[error("BlockStored has a zero block size")]
    ZeroBlockSize,
    /// The expected token count cannot be represented by the host.
    #[error("BlockStored block count and block size overflow")]
    BlockShapeOverflow,
    /// Token IDs do not form one complete block for each hash.
    #[error(
        "BlockStored has {actual} token IDs; expected {expected} for {block_count} blocks of \
         size {block_size}"
    )]
    TokenCount {
        /// The token count required by the hash count and block size.
        expected: usize,
        /// The token count carried by the event.
        actual: usize,
        /// The number of announced block hashes.
        block_count: usize,
        /// The configured tokens per block.
        block_size: u32,
    },
    /// Extra hash inputs must align with the announced blocks.
    #[error("BlockStored has {actual} extra keys; expected {expected}")]
    ExtraKeyCount {
        /// The number of announced block hashes.
        expected: usize,
        /// The number of extra-key entries.
        actual: usize,
    },
}

/// Decodes and validates one vLLM `KVEventBatch` `MessagePack` payload.
///
/// # Errors
///
/// Returns [`DecodeError`] if the payload is not valid `MessagePack` or if its event shape is
/// not valid.
pub fn decode_event_batch(payload: &[u8]) -> Result<EventBatch, DecodeError> {
    let wire: WireEventBatch = rmp_serde::from_slice(payload)?;
    let events = wire
        .events
        .into_iter()
        .enumerate()
        .map(|(index, event)| {
            convert_event(event).map_err(|source| DecodeError::InvalidEvent { index, source })
        })
        .collect::<Result<Box<[_]>, _>>()?;

    Ok(EventBatch {
        timestamp: wire.timestamp,
        events,
        data_parallel_rank: wire.data_parallel_rank,
    })
}

/// Encodes one validated event batch in the vLLM `KVEventBatch` wire shape.
///
/// Development and test support only.
///
/// # Errors
///
/// Returns [`EncodeError`] if `MessagePack` serialization fails.
pub fn encode_event_batch(batch: &EventBatch) -> Result<Vec<u8>, EncodeError> {
    let wire = EncodedEventBatch {
        timestamp: batch.timestamp,
        events: batch.events.iter().map(EncodedCacheEvent::from).collect(),
        data_parallel_rank: batch.data_parallel_rank,
    };
    Ok(rmp_serde::to_vec_named(&wire)?)
}

/// Converts one decoded wire event into its validated domain representation.
fn convert_event(event: WireCacheEvent) -> Result<CacheEvent, EventValidationError> {
    match event {
        WireCacheEvent::BlockStored {
            block_hashes,
            parent_block_hash,
            token_ids,
            block_size,
            lora_id,
            medium,
            lora_name,
            extra_keys,
            group_idx,
            kv_cache_spec_kind,
            kv_cache_spec_sliding_window,
            locality,
        } => convert_stored_event(StoredEventFields {
            block_hashes,
            parent_block_hash,
            token_ids,
            block_size,
            lora_id,
            medium,
            lora_name,
            extra_keys,
            group_idx,
            kv_cache_spec_kind,
            kv_cache_spec_sliding_window,
            locality,
        }),
        WireCacheEvent::BlockRemoved {
            block_hashes,
            medium,
            group_idx,
            locality,
        } => Ok(CacheEvent::BlockRemoved(RemovedBlockBatch {
            engine_hashes: block_hashes
                .into_iter()
                .map(EngineBlockHash::from)
                .collect(),
            medium: CacheMedium::from(medium),
            group_id: GroupId::new(group_idx.unwrap_or_default()),
            locality: locality.map(String::into_boxed_str),
        })),
        WireCacheEvent::AllBlocksCleared {} => Ok(CacheEvent::AllBlocksCleared),
    }
}

/// The wire fields needed to validate and assemble one stored-block event.
struct StoredEventFields {
    /// Opaque engine hashes for the stored blocks.
    block_hashes: Vec<WireEngineBlockHash>,
    /// The engine hash that precedes the first stored block.
    parent_block_hash: Option<WireEngineBlockHash>,
    /// Flattened token IDs for all stored blocks.
    token_ids: Vec<u32>,
    /// Number of token IDs in each stored block.
    block_size: u32,
    /// Optional numeric `LoRA` identity.
    lora_id: Option<i64>,
    /// Optional cache-medium name.
    medium: Option<String>,
    /// Optional stable `LoRA` name.
    lora_name: Option<String>,
    /// Optional engine hash inputs aligned with stored blocks.
    extra_keys: Option<Vec<Option<rmpv::Value>>>,
    /// Optional cache-group index.
    group_idx: Option<u32>,
    /// Optional cache-specification type name.
    kv_cache_spec_kind: Option<String>,
    /// Optional cache sliding-window size.
    kv_cache_spec_sliding_window: Option<u32>,
    /// Optional external storage location.
    locality: Option<String>,
}

/// Pairs each announced engine hash with its slice of the flat token array and its extra key.
/// Validate the lengths before zipping so a short field cannot silently discard a block.
fn convert_stored_event(fields: StoredEventFields) -> Result<CacheEvent, EventValidationError> {
    if fields.block_hashes.is_empty() {
        return Err(EventValidationError::EmptyStoredEvent);
    }
    if fields.block_size == 0 {
        return Err(EventValidationError::ZeroBlockSize);
    }

    let block_count = fields.block_hashes.len();
    let block_size =
        usize::try_from(fields.block_size).map_err(|_| EventValidationError::BlockShapeOverflow)?;
    let expected_tokens = block_count
        .checked_mul(block_size)
        .ok_or(EventValidationError::BlockShapeOverflow)?;

    if fields.token_ids.len() != expected_tokens {
        return Err(EventValidationError::TokenCount {
            expected: expected_tokens,
            actual: fields.token_ids.len(),
            block_count,
            block_size: fields.block_size,
        });
    }

    let extra_keys = match fields.extra_keys {
        Some(keys) if keys.len() != block_count => {
            return Err(EventValidationError::ExtraKeyCount {
                expected: block_count,
                actual: keys.len(),
            });
        }
        Some(keys) => keys,
        None => std::iter::repeat_n(None, block_count).collect(),
    };

    let blocks = fields
        .block_hashes
        .into_iter()
        .zip(fields.token_ids.chunks_exact(block_size))
        .zip(extra_keys)
        .map(|((engine_hash, token_ids), extra_key)| StoredBlock {
            engine_hash: EngineBlockHash::from(engine_hash),
            token_ids: token_ids.iter().copied().map(TokenId::new).collect(),
            extra_key,
        })
        .collect();

    let cache_spec = fields.kv_cache_spec_kind.map(|kind| KvCacheSpec {
        kind: kind.into_boxed_str(),
        sliding_window: fields.kv_cache_spec_sliding_window,
    });

    Ok(CacheEvent::BlockStored(StoredBlockBatch {
        parent_hash: fields.parent_block_hash.map(EngineBlockHash::from),
        blocks,
        block_size: fields.block_size,
        lora_id: fields.lora_id,
        lora_name: fields.lora_name.map(String::into_boxed_str),
        medium: CacheMedium::from(fields.medium),
        group_id: GroupId::new(fields.group_idx.unwrap_or_default()),
        cache_spec,
        locality: fields.locality.map(String::into_boxed_str),
    }))
}

impl From<WireEngineBlockHash> for EngineBlockHash {
    /// Preserves either supported engine-hash representation.
    fn from(value: WireEngineBlockHash) -> Self {
        match value {
            WireEngineBlockHash::Integer(value) => Self::Integer(value),
            WireEngineBlockHash::Bytes(value) => Self::Bytes(value.into_vec().into_boxed_slice()),
        }
    }
}

impl From<&EngineBlockHash> for EncodedEngineBlockHash {
    /// Converts a domain hash into its serializable representation.
    fn from(value: &EngineBlockHash) -> Self {
        match value {
            EngineBlockHash::Integer(value) => Self::Integer(*value),
            EngineBlockHash::Bytes(value) => Self::Bytes(value.to_vec().into()),
        }
    }
}

impl From<&CacheEvent> for EncodedCacheEvent {
    /// Flattens a validated event into the vLLM wire shape.
    fn from(value: &CacheEvent) -> Self {
        match value {
            CacheEvent::BlockStored(stored) => Self::BlockStored {
                block_hashes: stored
                    .blocks
                    .iter()
                    .map(|block| EncodedEngineBlockHash::from(&block.engine_hash))
                    .collect(),
                parent_block_hash: stored
                    .parent_hash
                    .as_ref()
                    .map(EncodedEngineBlockHash::from),
                token_ids: stored
                    .blocks
                    .iter()
                    .flat_map(|block| block.token_ids.iter().map(|token| token.get()))
                    .collect(),
                block_size: stored.block_size,
                lora_id: stored.lora_id,
                medium: medium_name(&stored.medium),
                lora_name: stored.lora_name.as_deref().map(str::to_owned),
                extra_keys: Some(
                    stored
                        .blocks
                        .iter()
                        .map(|block| block.extra_key.clone())
                        .collect(),
                ),
                group_idx: Some(stored.group_id.get()),
                kv_cache_spec_kind: stored.cache_spec.as_ref().map(|spec| spec.kind.to_string()),
                kv_cache_spec_sliding_window: stored
                    .cache_spec
                    .as_ref()
                    .and_then(|spec| spec.sliding_window),
                locality: stored.locality.as_deref().map(str::to_owned),
            },
            CacheEvent::BlockRemoved(removed) => Self::BlockRemoved {
                block_hashes: removed
                    .engine_hashes
                    .iter()
                    .map(EncodedEngineBlockHash::from)
                    .collect(),
                medium: medium_name(&removed.medium),
                group_idx: Some(removed.group_id.get()),
                locality: removed.locality.as_deref().map(str::to_owned),
            },
            CacheEvent::AllBlocksCleared => Self::AllBlocksCleared {},
        }
    }
}

fn medium_name(medium: &CacheMedium) -> Option<String> {
    match medium {
        CacheMedium::Gpu => Some("GPU".to_owned()),
        CacheMedium::Cpu => Some("CPU".to_owned()),
        CacheMedium::Storage => Some("STORAGE".to_owned()),
        CacheMedium::Other(value) => Some(value.to_string()),
        CacheMedium::Unspecified => None,
    }
}
