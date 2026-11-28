//! Request facts and the per-attempt token estimate owned by a reservation.

use serde_json::Value;

use crate::state::BlockKey;

pub(crate) struct Prompt {
    pub(crate) tokens: usize,
    pub(crate) keys: Vec<BlockKey>,
}

#[derive(Default)]
pub(crate) struct RequestWork {
    pub(crate) prompt: Option<Prompt>,
    pub(crate) output_budget: Option<u32>,
}

/// Explicit total output cap across choices for one prompt. Keep absent or ambiguous caps unknown.
pub(crate) fn output_budget(body: &Value, chat: bool) -> Option<u32> {
    if (!chat && !body.get("prompt")?.is_string())
        || body.get("best_of").is_some_and(|v| !v.is_null())
        || body.get("use_beam_search").is_some_and(|v| v != false)
    {
        return None;
    }
    let cap = if chat {
        body.get("max_completion_tokens")
            .filter(|v| !v.is_null())
            .or_else(|| body.get("max_tokens"))
    } else {
        body.get("max_tokens")
    }?;
    let cap = u32::try_from(cap.as_u64()?).ok()?;
    let choices = match body.get("n") {
        None | Some(Value::Null) => 1,
        Some(v) => u32::try_from(v.as_u64()?).ok()?,
    };
    cap.checked_mul(choices).filter(|n| *n > 0)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct AttemptWork {
    pub(crate) prefill: Option<usize>,
    pub(crate) output: Option<u32>,
}

impl RequestWork {
    pub(crate) fn estimate(&self, matched_tokens: usize) -> AttemptWork {
        AttemptWork {
            prefill: self
                .prompt
                .as_ref()
                .map(|p| p.tokens.saturating_sub(matched_tokens)),
            output: self.output_budget,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn caps_are_explicit_and_account_for_choices() {
        assert_eq!(
            output_budget(
                &json!({"max_completion_tokens":12,"max_tokens":99,"n":3}),
                true
            ),
            Some(36)
        );
        assert_eq!(
            output_budget(&json!({"prompt":"p","max_tokens":10}), false),
            Some(10)
        );
        for body in [
            json!({"prompt":"p"}),
            json!({"prompt":["p","q"],"max_tokens":10}),
            json!({"prompt":"p","max_tokens":u32::MAX,"n":2}),
            json!({"prompt":"p","max_tokens":10,"best_of":4}),
        ] {
            assert_eq!(output_budget(&body, false), None);
        }
    }
}
