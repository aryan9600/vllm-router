//! Version-tolerant vLLM `MessagePack` schema adapters.
//!
//! The codec module is the only consumer of these Serde types. Custom sequence handling accepts
//! vLLM batch variants without exposing wire-layout details to the domain model.

use std::fmt;

use rmpv::Value;
use serde::de::{self, IgnoredAny, SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_bytes::ByteBuf;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum WireEngineBlockHash {
    Integer(u64),
    Bytes(ByteBuf),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum WireCacheEvent {
    BlockStored {
        block_hashes: Vec<WireEngineBlockHash>,
        #[serde(default)]
        parent_block_hash: Option<WireEngineBlockHash>,
        token_ids: Vec<u32>,
        block_size: u32,
        #[serde(default)]
        lora_id: Option<i64>,
        #[serde(default)]
        medium: Option<String>,
        #[serde(default)]
        lora_name: Option<String>,
        #[serde(default)]
        extra_keys: Option<Vec<Option<Value>>>,
        #[serde(default)]
        group_idx: Option<u32>,
        #[serde(default)]
        kv_cache_spec_kind: Option<String>,
        #[serde(default)]
        kv_cache_spec_sliding_window: Option<u32>,
        #[serde(default)]
        locality: Option<String>,
    },
    BlockRemoved {
        block_hashes: Vec<WireEngineBlockHash>,
        #[serde(default)]
        medium: Option<String>,
        #[serde(default)]
        group_idx: Option<u32>,
        #[serde(default)]
        locality: Option<String>,
    },
    AllBlocksCleared {},
}

#[derive(Debug)]
pub(crate) struct WireEventBatch {
    pub(crate) timestamp: f64,
    pub(crate) events: Vec<WireCacheEvent>,
    pub(crate) data_parallel_rank: Option<u32>,
}

impl<'de> Deserialize<'de> for WireEventBatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(WireEventBatchVisitor)
    }
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum EncodedEngineBlockHash {
    Integer(u64),
    Bytes(ByteBuf),
}

#[derive(Serialize)]
#[serde(tag = "type")]
pub(crate) enum EncodedCacheEvent {
    BlockStored {
        block_hashes: Vec<EncodedEngineBlockHash>,
        parent_block_hash: Option<EncodedEngineBlockHash>,
        token_ids: Vec<u32>,
        block_size: u32,
        lora_id: Option<i64>,
        medium: Option<String>,
        lora_name: Option<String>,
        extra_keys: Option<Vec<Option<Value>>>,
        group_idx: Option<u32>,
        kv_cache_spec_kind: Option<String>,
        kv_cache_spec_sliding_window: Option<u32>,
        locality: Option<String>,
    },
    BlockRemoved {
        block_hashes: Vec<EncodedEngineBlockHash>,
        medium: Option<String>,
        group_idx: Option<u32>,
        locality: Option<String>,
    },
    AllBlocksCleared {},
}

pub(crate) struct EncodedEventBatch {
    pub(crate) timestamp: f64,
    pub(crate) events: Vec<EncodedCacheEvent>,
    pub(crate) data_parallel_rank: Option<u32>,
}

impl Serialize for EncodedEventBatch {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let field_count = if self.data_parallel_rank.is_some() {
            3
        } else {
            2
        };
        let mut sequence = serializer.serialize_seq(Some(field_count))?;
        sequence.serialize_element(&self.timestamp)?;
        sequence.serialize_element(&self.events)?;
        if let Some(rank) = self.data_parallel_rank {
            sequence.serialize_element(&rank)?;
        }
        sequence.end()
    }
}

struct WireEventBatchVisitor;

impl<'de> Visitor<'de> for WireEventBatchVisitor {
    type Value = WireEventBatch;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a vLLM EventBatch array")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let timestamp = sequence
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let events = sequence
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        let data_parallel_rank = sequence.next_element::<Option<u32>>()?.flatten();

        while sequence.next_element::<IgnoredAny>()?.is_some() {}

        Ok(WireEventBatch {
            timestamp,
            events,
            data_parallel_rank,
        })
    }
}
