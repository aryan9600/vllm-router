//! Text-only branch of the pinned Qwen2.5 Instruct chat template.
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const TEMPLATE_SHA256: &str = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f";
const SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Checks the exact bytes of the template next to the tokenizer against the supported digest.
/// If the Jinja file is absent, reads the embedded template string from `tokenizer_config.json`.
#[must_use]
pub fn supports_qwen_chat(tokenizer_path: &Path) -> bool {
    let Some(dir) = tokenizer_path.parent() else {
        return false;
    };
    let template = match std::fs::read(dir.join("chat_template.jinja")) {
        Ok(template) => template,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let Ok(bytes) = std::fs::read(dir.join("tokenizer_config.json")) else {
                return false;
            };
            let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
                return false;
            };
            let Some(text) = config["chat_template"].as_str() else {
                return false;
            };
            text.as_bytes().to_vec()
        }
        Err(_) => return false,
    };
    format!("{:x}", Sha256::digest(template)) == TEMPLATE_SHA256
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

/// Returns the rendered prompt and the tokenization flag. Closed turns include their end marker.
/// The optional generation prompt leaves a new assistant turn open for the model to complete.
fn render(body: &[u8]) -> Option<(String, bool)> {
    let json: Value = serde_json::from_slice(body).ok()?;
    let object = json.as_object()?;
    // New engine options can change rendering or cache identity. Opt in only known fields.
    if object.keys().any(|k| {
        !matches!(
            k.as_str(),
            "model"
                | "messages"
                | "add_generation_prompt"
                | "add_special_tokens"
                | "stream"
                | "stream_options"
                | "temperature"
                | "top_p"
                | "seed"
                | "stop"
                | "max_tokens"
                | "max_completion_tokens"
                | "n"
                | "frequency_penalty"
                | "presence_penalty"
                | "return_token_ids"
        )
    }) {
        return None;
    }
    let flag = |key: &str, default| object.get(key).map_or(Some(default), Value::as_bool);
    let generation = flag("add_generation_prompt", true)?;
    let special = flag("add_special_tokens", false)?;
    let messages = object.get("messages")?.as_array()?;
    let mut prompt = String::new();
    if messages.first()?.get("role")?.as_str()? != "system" {
        append_turn(&mut prompt, "system", SYSTEM);
    }
    for message in messages {
        let message = Message::deserialize(message).ok()?;
        if !matches!(message.role.as_str(), "system" | "user" | "assistant") {
            return None;
        }
        append_turn(&mut prompt, &message.role, &message.content);
    }
    if generation {
        prompt.push_str("<|im_start|>assistant\n");
    }
    Some((prompt, special))
}

fn append_turn(prompt: &mut String, role: &str, text: &str) {
    prompt.push_str("<|im_start|>");
    prompt.push_str(role);
    prompt.push('\n');
    prompt.push_str(text);
    prompt.push_str("<|im_end|>\n");
}

/// Encodes the supported text-only chat shape, returning `Ok(None)` for other request shapes.
/// Callers check [`supports_qwen_chat`] for the tokenizer artifact before using this renderer.
///
/// # Errors
/// Returns the tokenizer error if encoding the rendered chat fails.
pub fn tokenize_qwen_chat(tokenizer: &Tokenizer, body: &[u8]) -> Result<Option<Vec<u32>>, String> {
    let Some((prompt, special)) = render(body) else {
        return Ok(None);
    };
    tokenizer
        .encode(prompt, special)
        .map(|encoding| Some(encoding.get_ids().to_vec()))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bypasses_unsupported_rendering_and_cache_identity() {
        for body in [
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"x"}]}]}"#,
            r#"{"messages":[{"role":"user","content":"x","name":"alice"}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"cache_salt":"other"}"#,
            r#"{"messages":[{"role":"assistant","content":"x"}],"continue_final_message":true}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"tools":[]}"#,
        ] {
            assert!(render(body.as_bytes()).is_none(), "{body}");
        }
    }
}
