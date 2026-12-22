use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Value};

use crate::fleet::TrajectorySignals;

const MAX_RECENT_TURNS: usize = 6;
const MAX_RECENT_TOOL_OUTPUTS: usize = 4;
const MAX_TURN_TEXT_CHARS: usize = 800;
const MAX_TOOL_ARGS_CHARS: usize = 300;
const MAX_TOOL_OUTPUT_CHARS: usize = 600;
const MAX_POST_USER_CHARS: usize = 1200;
const MAX_POST_ASSISTANT_CHARS: usize = 2000;
const MAX_POST_REASONING_CHARS: usize = 1200;

fn redaction_patterns() -> &'static Vec<(&'static Regex, &'static str)> {
    static PATTERNS: OnceLock<Vec<(&'static Regex, &'static str)>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        fn compile(pat: &str) -> &'static Regex {
            Box::leak(Box::new(Regex::new(pat).expect("valid redaction regex")))
        }
        vec![
            (
                compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}"),
                "Bearer [REDACTED]",
            ),
            (
                compile(r"\b(?:sk|ghp|gho|ts|xoxb|AIza|AKIA)[A-Za-z0-9_\-]{10,}"),
                "[REDACTED]",
            ),
            (
                compile(r#"(?i)\b(password|api_key|secret|token)\s*([:=])\s*["']?([^\s"',;}{]{6,})["']?"#),
                "$1$2[REDACTED]",
            ),
        ]
    })
}

pub fn redact_secrets(text: &str) -> String {
    let mut out = text.to_string();
    for (re, replacement) in redaction_patterns() {
        out = re.replace_all(&out, *replacement).into_owned();
    }
    out
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn redact_and_truncate(text: &str, max_chars: usize) -> String {
    truncate_chars(&redact_secrets(text), max_chars)
}

fn is_synthetic_user_wrapper(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.is_empty()
        || trimmed.starts_with("<system-reminder>")
        || trimmed.starts_with("<system-notice>")
        || trimmed.starts_with("<recap>")
        || trimmed.starts_with("<title-request>")
        || trimmed.starts_with("<composer-prediction>")
        || trimmed.starts_with("<advisory ")
        || trimmed.starts_with("Context replaced.")
}

/// Classify the provenance of the turn the pre-route judge is asked about.
///
/// - `"fresh_user"`: genuine user-authored text.
/// - `"wrapper_injection"`: harness-injected machinery text (e.g. aggregated
///   model `<advisory ...>` reviews) that happens to arrive in the user slot.
///   The judge still evaluates it, but eval queries can exclude it from
///   user-intent measurements.
/// - `"pasted_transcript"`: user-pasted `<chat>...</chat>` transcript. The
///   inner text is genuine user-authored content; the tag is provenance only.
/// - `"tool_hop"`: the request is a mid-loop hop (last message is tool-role
///   on the OpenAI path, or a user message carrying only tool_result blocks
///   on the Anthropic path).
pub fn classify_turn_kind(user_content: &str, payload: &Value, is_anthropic: bool) -> &'static str {
    let trimmed = user_content.trim();
    if trimmed.starts_with("<advisory ") {
        return "wrapper_injection";
    }
    if trimmed.starts_with("<chat>") {
        return "pasted_transcript";
    }
    if let Some(messages) = payload
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|m| m.last())
    {
        let role = messages.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            return "tool_hop";
        }
        if is_anthropic && role == "user" {
            if let Some(blocks) = messages.get("content").and_then(Value::as_array) {
                let has_tool_result = blocks
                    .iter()
                    .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"));
                if has_tool_result {
                    let non_tool_text: String = blocks
                        .iter()
                        .filter(|b| b.get("type").and_then(Value::as_str) != Some("tool_result"))
                        .filter_map(|b| b.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("\n");
                    if non_tool_text.trim().is_empty() {
                        return "tool_hop";
                    }
                }
            }
        }
    }
    "fresh_user"
}

fn extract_text(val: Option<&Value>) -> String {
    let Some(val) = val else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        return arr
            .iter()
            .filter_map(|item| {
                if item.get("type").and_then(Value::as_str) == Some("text")
                    || item.get("type").is_none()
                {
                    item.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| item.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

pub fn extract_recent_tool_outputs(payload: Option<&Value>, is_anthropic: bool) -> Vec<String> {
    let Some(messages) = payload
        .and_then(|p| p.get("messages"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };

    let mut outputs = Vec::new();
    for msg in messages.iter().rev() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if !is_anthropic && role == "tool" {
            let text = extract_text(msg.get("content"));
            if !text.trim().is_empty() {
                outputs.push(redact_and_truncate(&text, MAX_TOOL_OUTPUT_CHARS));
            }
        } else if is_anthropic && role == "user" {
            if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                for block in blocks.iter().rev() {
                    if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                        continue;
                    }
                    let is_err = block.get("is_error").and_then(Value::as_bool) == Some(true);
                    let raw = extract_text(block.get("content"));
                    let prefixed = if is_err {
                        format!("[tool_result is_error=true] {raw}")
                    } else {
                        raw
                    };
                    if !prefixed.trim().is_empty() {
                        outputs.push(redact_and_truncate(&prefixed, MAX_TOOL_OUTPUT_CHARS));
                        if outputs.len() >= MAX_RECENT_TOOL_OUTPUTS {
                            break;
                        }
                    }
                }
            }
        }
        if outputs.len() >= MAX_RECENT_TOOL_OUTPUTS {
            break;
        }
    }
    outputs.reverse();
    outputs
}

fn summarize_assistant_tool_calls(msg: &Value, is_anthropic: bool) -> Vec<Value> {
    let mut out = Vec::new();
    if !is_anthropic {
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in calls {
                let Some(fn_obj) = tc.get("function") else {
                    continue;
                };
                let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
                let args = fn_obj
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !name.is_empty() {
                    out.push(json!({
                        "name": name,
                        "args": redact_and_truncate(args, MAX_TOOL_ARGS_CHARS),
                    }));
                }
            }
        }
    } else if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                continue;
            }
            let name = block.get("name").and_then(Value::as_str).unwrap_or("");
            let input = block
                .get("input")
                .map(Value::to_string)
                .unwrap_or_default();
            if !name.is_empty() {
                out.push(json!({
                    "name": name,
                    "args": redact_and_truncate(&input, MAX_TOOL_ARGS_CHARS),
                }));
            }
        }
    }
    out
}

pub fn build_pre_route_state(
    payload: &Value,
    is_anthropic: bool,
    user_content: &str,
    repo: &str,
    task: &str,
) -> Value {
    let messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let has_prior_turns = messages.len() > 1;
    let start = messages.len().saturating_sub(MAX_RECENT_TURNS);
    let recent_turns: Vec<Value> = messages[start..]
        .iter()
        .map(|msg| {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
            let text = redact_and_truncate(&extract_text(msg.get("content")), MAX_TURN_TEXT_CHARS);
            let mut item = json!({
                "role": role,
                "text": text,
            });
            if role == "assistant" {
                let tool_calls = summarize_assistant_tool_calls(msg, is_anthropic);
                if !tool_calls.is_empty() {
                    item["tool_calls"] = Value::Array(tool_calls);
                }
            }
            item
        })
        .collect();

    let recent_tool_outputs = extract_recent_tool_outputs(Some(payload), is_anthropic);
    let turn_kind = classify_turn_kind(user_content, payload, is_anthropic);

    json!({
        "repo": repo,
        "task": task,
        "latest_user_message": redact_and_truncate(user_content, MAX_TURN_TEXT_CHARS),
        "turn_kind": turn_kind,
        "has_prior_turns": has_prior_turns,
        "recent_turns": recent_turns,
        "recent_tool_outputs": recent_tool_outputs,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_post_turn_state(
    user_content: &str,
    assistant_content: &str,
    reasoning_tail: &str,
    tool_outputs: &[String],
    stop_reason: Option<&str>,
    backend_id: &str,
    model: &str,
    escalated: bool,
) -> Value {
    let start = tool_outputs.len().saturating_sub(MAX_RECENT_TOOL_OUTPUTS);
    let bounded_tools: Vec<String> = tool_outputs[start..]
        .iter()
        .map(|t| redact_and_truncate(t, MAX_TOOL_OUTPUT_CHARS))
        .collect();

    json!({
        "latest_user_message": redact_and_truncate(user_content, MAX_POST_USER_CHARS),
        "assistant_response": redact_and_truncate(assistant_content, MAX_POST_ASSISTANT_CHARS),
        "reasoning_excerpt": redact_and_truncate(reasoning_tail, MAX_POST_REASONING_CHARS),
        "tool_outputs": bounded_tools,
        "stop_reason": stop_reason,
        "backend_id": backend_id,
        "model": model,
        "escalated": escalated,
    })
}

/// Whole-trajectory review state (L2.1): the original request, bounded work
/// evidence, and the final status. Deliberately excludes per-turn judge
/// verdicts so the review stays independent of the turn-level judge.
pub fn build_trajectory_review_state(
    original_request: &str,
    user_messages: &[String],
    assistant_responses: &[String],
    tool_outputs: &[String],
    total_tool_calls: i64,
    total_validations: i64,
    models_used: &[String],
    files_touched: &[String],
) -> Value {
    let start = tool_outputs.len().saturating_sub(MAX_RECENT_TOOL_OUTPUTS * 2);
    let bounded_tools: Vec<String> = tool_outputs[start..]
        .iter()
        .map(|t| redact_and_truncate(t, MAX_TOOL_OUTPUT_CHARS))
        .collect();
    let assistant_start = assistant_responses.len().saturating_sub(3);
    let bounded_assistant: Vec<String> = assistant_responses[assistant_start..]
        .iter()
        .map(|t| redact_and_truncate(t, MAX_POST_ASSISTANT_CHARS))
        .collect();
    let user_start = user_messages.len().saturating_sub(3);
    let bounded_user: Vec<String> = user_messages[user_start..]
        .iter()
        .map(|t| redact_and_truncate(t, MAX_POST_USER_CHARS))
        .collect();
    // Deliberately NO final_status / success here: since L0.2 those are
    // derived from the trailing post-turn judge verdict, and feeding the
    // judge's answer into the critic that exists to independently verify it
    // would make the calibration check circular. The critic judges from
    // work_evidence alone.
    json!({
        "original_request": redact_and_truncate(original_request, MAX_POST_USER_CHARS),
        "user_messages": bounded_user,
        "assistant_responses": bounded_assistant,
        "work_evidence": {
            "tool_outputs": bounded_tools,
            "total_tool_calls": total_tool_calls,
            "total_validations": total_validations,
            "models_used": models_used,
            "files_touched": files_touched,
        },
    })
}

pub fn extract_reasoning_tail_from_sse(raw: &str, is_anthropic: bool, max_chars: usize) -> String {
    let mut reasoning = String::new();
    for line in raw.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let piece = if !is_anthropic {
            val.pointer("/choices/0/delta/reasoning_content")
                .or_else(|| val.pointer("/choices/0/delta/reasoning"))
                .and_then(Value::as_str)
        } else if val.get("type").and_then(Value::as_str) == Some("content_block_delta")
            && val.pointer("/delta/type").and_then(Value::as_str) == Some("thinking_delta")
        {
            val.pointer("/delta/thinking").and_then(Value::as_str)
        } else {
            None
        };
        if let Some(chunk) = piece {
            for seg in chunk.split_inclusive('\n') {
                if !seg.trim_start().starts_with(crate::live_status::AGENTIC_STATUS_PREFIX) {
                    reasoning.push_str(seg);
                }
            }
        }
    }
    let total = reasoning.chars().count();
    if total <= max_chars {
        reasoning
    } else {
        let skip = total - max_chars;
        let idx = reasoning
            .char_indices()
            .nth(skip)
            .map_or(reasoning.len(), |(i, _)| i);
        reasoning[idx..].to_string()
    }
}

/// Reasoning tail from a NON-STREAMING response value (swarm review): the
/// SSE variant only sees streamed deltas, but reasoning models (glm205,
/// glm53) put their work in `choices[0].message.reasoning_content` /
/// `reasoning`, and Anthropic in `thinking` blocks — without this the
/// judge evaluated an empty response and returned stalled/fail for every
/// completed task. Filters `[agentic-os]` status ticks like the SSE path.
pub fn extract_reasoning_tail_from_value(val: &Value, is_anthropic: bool, max_chars: usize) -> String {
    let owned: Option<String> = if !is_anthropic {
        val.pointer("/choices/0/message/reasoning_content")
            .or_else(|| val.pointer("/choices/0/message/reasoning"))
            .and_then(Value::as_str)
            .map(str::to_string)
    } else {
        // Concatenate all thinking blocks.
        val.get("content")
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("thinking"))
                    .filter_map(|b| b.get("thinking").and_then(Value::as_str))
                    .collect::<String>()
            })
    };
    let Some(text) = owned else {
        return String::new();
    };
    let text: &str = &text;
    let mut reasoning = String::new();
    for seg in text.split_inclusive('\n') {
        if !seg.trim_start().starts_with(crate::live_status::AGENTIC_STATUS_PREFIX) {
            reasoning.push_str(seg);
        }
    }
    let total = reasoning.chars().count();
    if total <= max_chars {
        reasoning
    } else {
        let skip = total - max_chars;
        let idx = reasoning
            .char_indices()
            .nth(skip)
            .map_or(reasoning.len(), |(i, _)| i);
        reasoning[idx..].to_string()
    }
}

fn is_real_user_message(msg: &Value, is_anthropic: bool) -> bool {
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    if is_anthropic {
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            let has_tool_result = blocks
                .iter()
                .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"));
            if has_tool_result {
                let non_tool_text: String = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) != Some("tool_result"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n");
                return !is_synthetic_user_wrapper(&non_tool_text);
            }
        }
    }
    let text = extract_text(msg.get("content"));
    !is_synthetic_user_wrapper(&text)
}

/// Gate pre-route Jev calls so healthy intermediate tool-call hops incur zero
/// external latency while new user turns, error/loop warnings, and every 6th
/// tool hop are evaluated.
pub fn should_invoke_pre_route(
    payload: &Value,
    is_anthropic: bool,
    signals: &TrajectorySignals,
) -> bool {
    if signals.consecutive_tool_errors >= 1
        || signals.repeated_tool_calls >= 2
        || signals.degenerate_loops >= 1
        || signals.consecutive_validation_failures >= 1
    {
        return true;
    }

    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return false;
    };
    let Some(last) = messages.last() else {
        return false;
    };
    if is_real_user_message(last, is_anthropic) {
        return true;
    }

    let mut tool_turns_since_user = 0usize;
    for msg in messages.iter().rev() {
        if is_real_user_message(msg, is_anthropic) {
            break;
        }
        if msg.get("role").and_then(Value::as_str) == Some("assistant")
            && !summarize_assistant_tool_calls(msg, is_anthropic).is_empty()
        {
            tool_turns_since_user += 1;
        }
    }
    tool_turns_since_user > 0 && tool_turns_since_user % 6 == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classify_turn_kind_fresh_user() {
        let payload = json!({"messages": [{"role": "user", "content": "Fix the bug"}]});
        assert_eq!(classify_turn_kind("Fix the bug", &payload, false), "fresh_user");
    }

    #[test]
    fn classify_turn_kind_wrapper_injection() {
        let payload = json!({"messages": [{"role": "user", "content": "<advisory severity=\"concern\">review</advisory>"}]});
        assert_eq!(
            classify_turn_kind("<advisory severity=\"concern\">review</advisory>", &payload, false),
            "wrapper_injection"
        );
    }

    #[test]
    fn classify_turn_kind_pasted_transcript() {
        let payload = json!({"messages": [{"role": "user", "content": "<chat><user>review this</user></chat>"}]});
        assert_eq!(
            classify_turn_kind("<chat><user>review this</user></chat>", &payload, false),
            "pasted_transcript"
        );
    }

    #[test]
    fn classify_turn_kind_tool_hop_openai() {
        let payload = json!({"messages": [
            {"role": "user", "content": "Fix the bug"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "output text"}
        ]});
        assert_eq!(classify_turn_kind("Fix the bug", &payload, false), "tool_hop");
    }

    #[test]
    fn classify_turn_kind_tool_hop_anthropic() {
        let payload = json!({"messages": [
            {"role": "user", "content": "Fix the bug"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "output"}]}
        ]});
        assert_eq!(classify_turn_kind("Fix the bug", &payload, true), "tool_hop");
    }

    #[test]
    fn classify_turn_kind_steering_with_tool_result_and_text() {
        let payload = json!({"messages": [
            {"role": "user", "content": "Fix the bug"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1"}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "1", "content": "output"},
                {"type": "text", "text": "Actually, rewrite it completely"}
            ]}
        ]});
        assert_eq!(classify_turn_kind("Actually, rewrite it completely", &payload, true), "fresh_user");
    }

    #[test]
    fn is_synthetic_user_wrapper_covers_advisory() {
        assert!(is_synthetic_user_wrapper("<advisory severity=\"concern\">review</advisory>"));
        assert!(!is_synthetic_user_wrapper("<chat><user>review</user></chat>"));
        assert!(!is_synthetic_user_wrapper("Real user request"));
    }
}
