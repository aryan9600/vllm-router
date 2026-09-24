//! Stable router-key derivation for event-confirmed cache blocks.
//!
//! [`RouterKeyDeriver`] creates a namespace for one model, tokenizer, block size, and adapter.
//! It then derives parent-dependent [`BlockKey`] values from the token blocks reported by vLLM.

use crate::config::CacheNamespaceConfig;
use pcr_kv_events::TokenId;

const HASH_FORMAT_VERSION: u32 = 1;
const NAMESPACE_DOMAIN: &[u8] = b"prefix-cache-router:namespace";
const BLOCK_DOMAIN: &[u8] = b"prefix-cache-router:block";

/// A stable 128-bit identity for one token block and its complete prefix.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct BlockKey(u128);

impl BlockKey {
    /// Creates a key from the first 128 bits of a BLAKE3 digest.
    fn from_digest(digest: blake3::Hash) -> Self {
        let bytes = digest.as_bytes()[..16]
            .try_into()
            .expect("BLAKE3 digest must contain 16 bytes");
        Self(u128::from_be_bytes(bytes))
    }

    /// Returns the key as an unsigned integer for state inspection.
    #[cfg(test)]
    pub(crate) const fn get(self) -> u128 {
        self.0
    }
}

/// Derives router keys within the configured model and tokenizer namespace.
pub(crate) struct RouterKeyDeriver {
    /// Stable model revision shared by the endpoint fleet.
    model_revision: Box<str>,
    /// Stable tokenizer revision shared by the endpoint fleet.
    tokenizer_revision: Box<str>,
}

impl RouterKeyDeriver {
    /// Creates a key deriver from the validated cache namespace.
    pub(crate) fn new(config: &CacheNamespaceConfig) -> Self {
        Self {
            model_revision: config.model_revision.clone(),
            tokenizer_revision: config.tokenizer_revision.clone(),
        }
    }

    /// Derives the namespace for one event block shape and adapter.
    pub(crate) fn namespace(
        &self,
        block_size: u32,
        lora_id: Option<i64>,
        lora_name: Option<&str>,
    ) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        update_bytes(&mut hasher, NAMESPACE_DOMAIN);
        hasher.update(&HASH_FORMAT_VERSION.to_be_bytes());
        update_bytes(&mut hasher, self.model_revision.as_bytes());
        update_bytes(&mut hasher, self.tokenizer_revision.as_bytes());
        hasher.update(&block_size.to_be_bytes());
        update_optional_i64(&mut hasher, lora_id);
        update_optional_bytes(&mut hasher, lora_name.map(str::as_bytes));
        *hasher.finalize().as_bytes()
    }

    /// Derives one chained key from a complete token block and its encoded extra key.
    pub(crate) fn block_key(
        namespace: &[u8; 32],
        parent: Option<BlockKey>,
        token_ids: &[TokenId],
        extra_key: Option<&[u8]>,
    ) -> BlockKey {
        let mut hasher = blake3::Hasher::new();
        update_bytes(&mut hasher, BLOCK_DOMAIN);
        hasher.update(namespace);
        match parent {
            Some(parent) => {
                hasher.update(&[1]);
                hasher.update(&parent.0.to_be_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        hasher.update(
            &u64::try_from(token_ids.len())
                .unwrap_or(u64::MAX)
                .to_be_bytes(),
        );
        for token_id in token_ids {
            hasher.update(&token_id.get().to_be_bytes());
        }
        match extra_key {
            Some(extra_key) => {
                hasher.update(&[1]);
                update_bytes(&mut hasher, extra_key);
            }
            None => {
                hasher.update(&[0]);
            }
        }
        BlockKey::from_digest(hasher.finalize())
    }

    /// Derives chained keys for all complete blocks in one request token sequence.
    pub(crate) fn request_keys(&self, token_ids: &[u32], block_size: u32) -> Vec<BlockKey> {
        let block_size_u32 = block_size;
        let Ok(block_size) = usize::try_from(block_size_u32) else {
            return Vec::new();
        };
        if block_size == 0 {
            return Vec::new();
        }
        let namespace = self.namespace(block_size_u32, None, None);
        let tokens = token_ids
            .iter()
            .copied()
            .map(TokenId::new)
            .collect::<Vec<_>>();
        let mut parent = None;
        tokens
            .chunks_exact(block_size)
            .map(|block| {
                let key = Self::block_key(&namespace, parent, block, None);
                parent = Some(key);
                key
            })
            .collect()
    }
}

/// Adds a length-delimited byte field to a hash input.
fn update_bytes(hasher: &mut blake3::Hasher, value: &[u8]) {
    hasher.update(&u64::try_from(value.len()).unwrap_or(u64::MAX).to_be_bytes());
    hasher.update(value);
}

/// Adds an optional byte field with an explicit presence marker.
fn update_optional_bytes(hasher: &mut blake3::Hasher, value: Option<&[u8]>) {
    match value {
        Some(value) => {
            hasher.update(&[1]);
            update_bytes(hasher, value);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

/// Adds an optional signed integer with an explicit presence marker.
fn update_optional_i64(hasher: &mut blake3::Hasher, value: Option<i64>) {
    match value {
        Some(value) => {
            hasher.update(&[1]);
            hasher.update(&value.to_be_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
}
