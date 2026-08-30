//! `MessagePack` decoding and domain validation.

use thiserror::Error;

use crate::event::{
    CacheEvent, CacheMedium, EngineBlockHash, EventBatch, GroupId, KvCacheSpec, RemovedBlockBatch,
    StoredBlock, StoredBlockBatch, TokenId,
};
use crate::wire::{WireCacheEvent, WireEngineBlockHash, WireEventBatch};

/// A `MessagePack` or event-shape error.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// The payload is not a valid vLLM `MessagePack` batch.
    #[error("failed to decode vLLM MessagePack: {0}")]
    MessagePack(#[from] rmp_serde::decode::Error),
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

struct StoredEventFields {
    block_hashes: Vec<WireEngineBlockHash>,
    parent_block_hash: Option<WireEngineBlockHash>,
    token_ids: Vec<u32>,
    block_size: u32,
    lora_id: Option<i64>,
    medium: Option<String>,
    lora_name: Option<String>,
    extra_keys: Option<Vec<Option<rmpv::Value>>>,
    group_idx: Option<u32>,
    kv_cache_spec_kind: Option<String>,
    kv_cache_spec_sliding_window: Option<u32>,
    locality: Option<String>,
}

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
    fn from(value: WireEngineBlockHash) -> Self {
        match value {
            WireEngineBlockHash::Integer(value) => Self::Integer(value),
            WireEngineBlockHash::Bytes(value) => Self::Bytes(value.into_vec().into_boxed_slice()),
        }
    }
}
