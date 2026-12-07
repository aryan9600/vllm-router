//! Explicit vLLM V1 Prometheus contract: one model and one engine per worker endpoint.

use std::collections::BTreeMap;

use super::EngineLoad;

/// Extracts four recognized series for the requested model. A missing series leaves an empty
/// field. Duplicate series or conflicting engine labels make the entire scrape ambiguous.
pub(super) fn parse(text: &str, model: &str) -> Result<EngineLoad, &'static str> {
    let mut load = EngineLoad::default();
    let mut engine = None;
    for line in text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        let end = line
            .find(|c: char| c == '{' || c.is_whitespace())
            .unwrap_or(line.len());
        let slot = match &line[..end] {
            "vllm:num_requests_running" => &mut load.running_requests,
            "vllm:num_requests_waiting" => &mut load.waiting_requests,
            "vllm:kv_cache_usage_perc" => &mut load.kv_cache_usage,
            "vllm:num_preemptions_total" => &mut load.preemptions_total,
            _ => continue,
        };
        let (labels, rest) = labels(&line[end..])?;
        if labels.get("model_name").map(String::as_str) != Some(model) {
            continue;
        }
        let current_engine = labels.get("engine").ok_or("missing_engine_label")?;
        if engine
            .as_ref()
            .is_some_and(|previous| previous != current_engine)
        {
            return Err("multiple_engines");
        }
        engine = Some(current_engine.clone());
        let value: f64 = rest
            .split_whitespace()
            .next()
            .ok_or("missing_value")?
            .parse()
            .map_err(|_| "invalid_value")?;
        if !value.is_finite() || value < 0.0 {
            return Err("invalid_value");
        }
        if &line[..end] == "vllm:kv_cache_usage_perc" {
            if value > 1.0 {
                return Err("invalid_cache_fraction");
            }
        } else if value.fract() != 0.0 {
            return Err("non_integer_count");
        }
        if slot.replace(value).is_some() {
            return Err("duplicate_series");
        }
    }
    Ok(load)
}

/// Reads a label set from the opening brace and returns the suffix containing the sample value.
/// Delimiters inside a quoted label belong to the value. Duplicate label names are invalid.
fn labels(input: &str) -> Result<(BTreeMap<String, String>, &str), &'static str> {
    let mut rest = input.strip_prefix('{').ok_or("missing_labels")?;
    let mut result = BTreeMap::new();
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix('}') {
            return Ok((result, tail));
        }
        let equals = rest.find('=').ok_or("invalid_labels")?;
        let key = rest[..equals].trim();
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err("invalid_labels");
        }
        rest = rest[equals + 1..]
            .trim_start()
            .strip_prefix('"')
            .ok_or("invalid_labels")?;
        let mut value = String::new();
        let mut escaped = false;
        let mut closing = None;
        for (offset, ch) in rest.char_indices() {
            if escaped {
                value.push(match ch {
                    'n' => '\n',
                    '\\' => '\\',
                    '"' => '"',
                    _ => return Err("invalid_label_escape"),
                });
                escaped = false;
            } else {
                match ch {
                    '\\' => escaped = true,
                    '"' => {
                        closing = Some(offset);
                        break;
                    }
                    ch => value.push(ch),
                }
            }
        }
        rest = rest[closing.ok_or("invalid_labels")? + 1..].trim_start();
        if result.insert(key.to_owned(), value).is_some() {
            return Err("duplicate_label");
        }
        if let Some(tail) = rest.strip_prefix('}') {
            return Ok((result, tail));
        }
        rest = rest.strip_prefix(',').ok_or("invalid_labels")?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "# HELP ignored\nvllm:num_requests_running{model_name=\"model\",engine=\"0\"} 2\nvllm:num_requests_waiting{engine=\"0\",model_name=\"model\"} 3\nvllm:kv_cache_usage_perc{model_name=\"model\",engine=\"0\"} 0.75\nvllm:num_preemptions_total{model_name=\"model\",engine=\"0\"} 4\n";

    #[test]
    fn exact_names_model_filter_and_units() {
        let load = parse(SAMPLE, "model").unwrap();
        assert!(load.complete());
        assert_eq!(load.kv_cache_usage, Some(0.75));
        assert_eq!(load.running_requests, Some(2.0));
        assert_eq!(load.preemptions_total, Some(4.0));
        assert!(!parse(SAMPLE, "different").unwrap().complete());
        let unrelated = "vllm:num_requests_waiting_by_reason{model_name=\"model\",engine=\"0\",reason=\"capacity\"} 100";
        assert!(
            parse(unrelated, "model")
                .unwrap()
                .waiting_requests
                .is_none()
        );
    }
    #[test]
    fn rejects_invalid_or_ambiguous_load() {
        for replacement in ["NaN", "+Inf", "-1", "1.5"] {
            assert!(
                parse(
                    &SAMPLE.replace("} 2\n", &format!("}} {replacement}\n")),
                    "model"
                )
                .is_err()
            );
        }
        assert!(parse(&SAMPLE.replace("0.75", "75"), "model").is_err());
        assert!(parse(&format!("{SAMPLE}{SAMPLE}"), "model").is_err());
        assert!(parse(&SAMPLE.replacen("engine=\"0\"", "engine=\"1\"", 1), "model").is_err());
        assert!(parse(&SAMPLE.replace(",engine=\"0\"", ""), "model").is_err());
    }
    #[test]
    fn handles_escaped_labels_partial_metrics_and_counter_resets() {
        let sample = "vllm:num_preemptions_total{engine=\"0\",model_name=\"a \\\"b\\\\c\"} 0 1234";
        let load = parse(sample, "a \"b\\c").unwrap();
        assert_eq!(load.preemptions_total, Some(0.0));
        assert!(load.running_requests.is_none());
        assert!(!load.complete());
        assert!(parse("vllm:num_requests_running{model_name=\"bad} 1", "bad").is_err());
    }
}
