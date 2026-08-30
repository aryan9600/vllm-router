//! Version-tolerant vLLM `MessagePack` wire types.

use std::fmt;

use rmpv::Value;
use serde::de::{self, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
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
