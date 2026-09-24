//! Deterministic tokenization for repeatable cache behavior.
//!
//! [`MockTokenizer::completion`] maps each UTF-8 byte to one token. [`MockTokenizer::chat`] first
//! renders role-delimited messages, which gives equal conversations equal cache-block sequences.

use serde::Deserialize;

/// One OpenAI-compatible chat message.
#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    /// The message role.
    pub role: String,
    /// The text content.
    pub content: String,
}

/// A deterministic byte tokenizer for cache-behavior tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct MockTokenizer;

impl MockTokenizer {
    /// Tokenizes one completion prompt.
    #[must_use]
    pub fn completion(prompt: &str) -> Vec<u32> {
        prompt.bytes().map(u32::from).collect()
    }

    /// Renders and tokenizes an ordered chat transcript.
    #[must_use]
    pub fn chat(messages: &[ChatMessage]) -> Vec<u32> {
        let mut rendered = String::new();
        for message in messages {
            rendered.push('<');
            rendered.push_str(&message.role);
            rendered.push('>');
            rendered.push_str(&message.content);
            rendered.push_str("</>");
        }
        Self::completion(&rendered)
    }
}
