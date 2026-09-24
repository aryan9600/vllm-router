//! Request canonicalization for cache-aware completion routing.
//!
//! [`CompletionCanonicalizer`] loads the engine tokenizer once, extracts a string completion
//! prompt without changing the forwarded body, and derives keys for its complete cache blocks.

use serde::Deserialize;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::config::CacheNamespaceConfig;
use crate::state::{BlockKey, RouterKeyDeriver};

/// A tokenizer loading or request tokenization failure.
#[derive(Debug, Error)]
pub(crate) enum CanonicalizationError {
    /// The configured tokenizer file could not be loaded.
    #[error("failed to load tokenizer from {path}: {reason}")]
    Load {
        /// Configured tokenizer file path.
        path: String,
        /// Tokenizer library error text.
        reason: String,
    },
    /// A completion prompt could not be tokenized.
    #[error("failed to tokenize completion prompt: {0}")]
    Encode(
        /// Tokenizer library error text.
        String,
    ),
}

#[derive(Deserialize)]
struct CompletionRoutingInput {
    prompt: String,
}

/// Qwen completion tokenizer and router-key derivation state.
pub(crate) struct CompletionCanonicalizer {
    /// Tokenizer loaded from the configured engine artifact.
    tokenizer: Tokenizer,
    /// Router-key derivation for the configured cache namespace.
    keys: RouterKeyDeriver,
    /// Number of tokens in one engine cache block.
    block_size: u32,
}

impl CompletionCanonicalizer {
    /// Loads the tokenizer and binds it to the configured cache namespace.
    ///
    /// # Errors
    ///
    /// Returns [`CanonicalizationError`] if `tokenizer.json` cannot be loaded.
    pub(crate) fn load(config: &CacheNamespaceConfig) -> Result<Self, CanonicalizationError> {
        let path = config.tokenizer_path.to_string_lossy().into_owned();
        let tokenizer = Tokenizer::from_file(&config.tokenizer_path).map_err(|error| {
            CanonicalizationError::Load {
                path,
                reason: error.to_string(),
            }
        })?;
        Ok(Self {
            tokenizer,
            keys: RouterKeyDeriver::new(config),
            block_size: config.block_size,
        })
    }

    /// Returns complete-block keys for a string completion prompt.
    ///
    /// Unsupported or malformed request shapes return `Ok(None)` so forwarding can use the cold
    /// fallback without changing upstream validation behavior.
    ///
    /// # Errors
    ///
    /// Returns [`CanonicalizationError`] if the configured tokenizer rejects the prompt.
    pub(crate) fn completion_keys(
        &self,
        body: &[u8],
    ) -> Result<Option<Vec<BlockKey>>, CanonicalizationError> {
        let Ok(request) = serde_json::from_slice::<CompletionRoutingInput>(body) else {
            return Ok(None);
        };
        let encoding = self
            .tokenizer
            .encode(request.prompt, false)
            .map_err(|error| CanonicalizationError::Encode(error.to_string()))?;
        Ok(Some(
            self.keys.request_keys(encoding.get_ids(), self.block_size),
        ))
    }
}
