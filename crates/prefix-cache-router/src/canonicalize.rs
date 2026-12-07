//! Request canonicalization for cache-aware completion routing.
//!
//! [`CompletionCanonicalizer`] encodes a string prompt or renders a supported Qwen chat.
//! The resulting token count includes the trailing partial block. Keys cover complete blocks.

mod chat;
pub use chat::{supports_qwen_chat, tokenize_qwen_chat};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::config::CacheNamespaceConfig;
use crate::routing::work::Prompt;
use crate::state::RouterKeyDeriver;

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
    #[serde(default = "default_special_tokens")]
    add_special_tokens: bool,
}

/// Qwen completion tokenizer and router-key derivation state.
pub(crate) struct CompletionCanonicalizer {
    /// Tokenizer loaded from the configured engine artifact.
    tokenizer: Tokenizer,
    /// Captured at startup by comparing the template beside the tokenizer with the pinned digest.
    pub(crate) chat_enabled: bool,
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
            chat_enabled: supports_qwen_chat(&config.tokenizer_path),
            keys: RouterKeyDeriver::new(config),
            block_size: config.block_size,
        })
    }

    /// Returns the total prompt length and complete-block keys for supported completions and chats.
    ///
    /// Unsupported or malformed request shapes return `Ok(None)` so forwarding can use the cold
    /// fallback without changing upstream validation behavior.
    ///
    /// # Errors
    ///
    /// Returns [`CanonicalizationError`] if the configured tokenizer rejects the prompt.
    pub(crate) fn prompt(
        &self,
        body: &[u8],
        chat: bool,
    ) -> Result<Option<Prompt>, CanonicalizationError> {
        let tokens = if chat {
            if !self.chat_enabled {
                return Ok(None);
            }
            tokenize_qwen_chat(&self.tokenizer, body)
        } else {
            tokenize_completion(&self.tokenizer, body)
        }
        .map_err(CanonicalizationError::Encode)?;
        Ok(tokens.map(|tokens| Prompt {
            tokens: tokens.len(),
            keys: self.keys.request_keys(&tokens, self.block_size),
        }))
    }
}

fn default_special_tokens() -> bool {
    true
}

/// Tokenizes the supported completion shape without changing its forwarded JSON.
///
/// Unsupported tokenization/isolation options return `None`, disabling cache affinity.
/// The same function is used by the gateway and the offline parity CLI.
///
/// # Errors
/// Returns the tokenizer error when a supported string prompt cannot be encoded.
pub fn tokenize_completion(tokenizer: &Tokenizer, body: &[u8]) -> Result<Option<Vec<u32>>, String> {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return Ok(None);
    };
    for key in [
        "truncate_prompt_tokens",
        "truncation_side",
        "prompt_embeds",
        "cache_salt",
        "lora_request",
        "adapter_id",
        "multi_modal_data",
    ] {
        if value.get(key).is_some_and(|v| !v.is_null()) {
            return Ok(None);
        }
    }
    let Ok(request) = serde_json::from_value::<CompletionRoutingInput>(value) else {
        return Ok(None);
    };
    tokenizer
        .encode(request.prompt, request.add_special_tokens)
        .map(|encoding| Some(encoding.get_ids().to_vec()))
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn special_tokens_are_applied_by_the_actual_tokenizer() {
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(
                [("hi".into(), 0), ("[UNK]".into(), 1), ("<s>".into(), 2)]
                    .into_iter()
                    .collect(),
            )
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_post_processor(Some(
            tokenizers::processors::template::TemplateProcessing::builder()
                .try_single("<s> $A")
                .unwrap()
                .special_tokens(vec![("<s>", 2)])
                .build()
                .unwrap(),
        ));
        assert_eq!(
            tokenize_completion(&tokenizer, br#"{"prompt":"hi"}"#)
                .unwrap()
                .unwrap(),
            [2, 0]
        );
        assert_eq!(
            tokenize_completion(&tokenizer, br#"{"prompt":"hi","add_special_tokens":false}"#)
                .unwrap()
                .unwrap(),
            [0]
        );
    }

    #[test]
    fn respects_vllm_special_token_default_and_skips_unsupported_shapes() {
        let input: CompletionRoutingInput = serde_json::from_str(r#"{"prompt":"hi"}"#).unwrap();
        assert!(input.add_special_tokens);
        let tokenizer = Tokenizer::new(tokenizers::models::bpe::BPE::default());
        for body in [
            r#"{"prompt":[1,2]}"#,
            r#"{"prompt":"hi","cache_salt":"tenant"}"#,
            r#"{"prompt":"hi","truncate_prompt_tokens":2}"#,
            r#"{"messages":[]}"#,
        ] {
            assert!(
                tokenize_completion(&tokenizer, body.as_bytes())
                    .unwrap()
                    .is_none()
            );
        }
    }
}
