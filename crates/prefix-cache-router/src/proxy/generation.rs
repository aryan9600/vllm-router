//! Observe vLLM SSE boundaries without changing, buffering for delivery, or consuming its frames.

use serde_json::Value;

const MAX_EVENT_BYTES: usize = 64 * 1024;

/// Only one plain generation may complete the entire attempt's initial prefill.
pub(super) fn observable(body: &Value, chat: bool) -> bool {
    body["stream"] == true
        && (body["n"].is_null() || body["n"].as_u64() == Some(1))
        && body["best_of"].is_null()
        && (body["echo"].is_null() || body["echo"] == false)
        && (body["use_beam_search"].is_null() || body["use_beam_search"] == false)
        && (chat || body["prompt"].is_string())
}

pub(super) fn is_event_stream(parts: &http::response::Parts) -> bool {
    parts.status.is_success()
        && parts
            .headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("text/event-stream"))
}

#[derive(Default)]
pub(super) struct Observer {
    event: Vec<u8>,
    line_start: usize,
    after_cr: bool,
}

/// Stop observing after the first generated choice, an invalid event, or the size limit.
impl Observer {
    pub(super) fn feed(&mut self, bytes: &[u8]) -> Option<bool> {
        for &byte in bytes {
            if std::mem::take(&mut self.after_cr) && byte == b'\n' {
                continue;
            }
            if byte == b'\r' || byte == b'\n' {
                self.after_cr = byte == b'\r';
                if self.line_start == self.event.len() {
                    let outcome = event_outcome(&self.event);
                    self.event.clear();
                    self.line_start = 0;
                    if outcome.is_some() {
                        return outcome;
                    }
                    continue;
                }
                self.event.push(b'\n');
                self.line_start = self.event.len();
            } else {
                self.event.push(byte);
            }
            if self.event.len() >= MAX_EVENT_BYTES {
                return Some(false);
            }
        }
        None
    }
}

fn event_outcome(event: &[u8]) -> Option<bool> {
    let Ok(event) = std::str::from_utf8(event) else {
        return Some(false);
    };
    let data = event
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|line| line.strip_prefix(' ').unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    if data.is_empty() {
        return None;
    }
    let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
        return Some(false);
    };
    let choices = chunk["choices"].as_array()?;
    let [choice] = choices.as_slice() else {
        return None;
    };
    let generated = [&choice["text"], &choice["delta"]["content"]]
        .iter()
        .any(|v| v.as_str().is_some_and(|s| !s.is_empty()))
        || choice["token_ids"]
            .as_array()
            .is_some_and(|ids| !ids.is_empty() && ids.iter().all(Value::is_u64));
    generated.then_some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ignores_metadata_and_handles_fragmented_multiline_events() {
        let data = b": heartbeat\r\n\r\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\ndata: {\"choices\":[],\"usage\":{}}\n\ndata: {\"choices\":[\r\ndata: {\"token_ids\":[12]}]}\r\n\r\n";
        for size in 1..=data.len() {
            let mut observer = Observer::default();
            assert_eq!(
                data.chunks(size).find_map(|part| observer.feed(part)),
                Some(true)
            );
        }
        let mut observer = Observer::default();
        assert_eq!(observer.feed(&vec![b'x'; MAX_EVENT_BYTES]), Some(false));
        assert_eq!(event_outcome(b"data: [DONE]\n"), Some(false));
    }
}
