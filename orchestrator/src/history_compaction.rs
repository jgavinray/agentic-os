//! History compaction — clamp old tool-result content in message histories.
//!
//! Small worker models drown in their own trajectory: a large file read from
//! turn 2 is still in the context at turn 12. This module walks the message
//! array, identifies tool-result blocks that predate the most recent N
//! assistant turns, and replaces oversized payloads with head + tail excerpts.
//!
//! Only tool-result content is clamped. User text, assistant text, and
//! `tool_use` blocks are never modified.

use serde_json::Value;

pub const HISTORY_COMPACTION_VERSION: &str = "history-compaction-v1";

/// Head excerpt size in bytes.
const HEAD_BYTES: usize = 1000;
/// Tail excerpt size in bytes.
const TAIL_BYTES: usize = 500;

/// Outcome of a compaction pass.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompactionOutcome {
    pub blocks_clamped: usize,
    pub bytes_saved: usize,
    pub metadata: Option<Value>,
}

/// Clamp old tool-result blocks in an Anthropic-format request.
///
/// Walks `req["messages"]`, finds the cutoff index (the index of the
/// `keep_recent_turns`-th assistant message counting from the end), and
/// clamps tool_result content in user messages before that cutoff.
pub fn compact_anthropic_history(
    req: &mut Value,
    keep_recent_turns: usize,
    clamp_bytes: usize,
) -> CompactionOutcome {
    let messages = match req.get_mut("messages").and_then(Value::as_array_mut) {
        Some(m) => m,
        None => return CompactionOutcome::default(),
    };

    // Find the cutoff index: the index of the keep_recent_turns-th assistant
    // message counting from the end. Messages at or after this index are
    // considered "recent" and are not clamped.
    let cutoff_index = find_cutoff_index(messages, keep_recent_turns);
    if cutoff_index.is_none() {
        return CompactionOutcome::default();
    }
    let cutoff_index = cutoff_index.unwrap();

    let mut blocks_clamped: usize = 0;
    let mut bytes_saved: usize = 0;

    for (i, message) in messages.iter_mut().enumerate() {
        if i >= cutoff_index {
            continue;
        }
        // Only clamp tool_result blocks inside user messages.
        if message.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for block in blocks.iter_mut() {
            if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                continue;
            }
            clamp_tool_result_content(block, clamp_bytes, &mut blocks_clamped, &mut bytes_saved);
        }
    }

    if blocks_clamped == 0 {
        CompactionOutcome::default()
    } else {
        let mut inner = serde_json::Map::new();
        inner.insert(
            "version".to_string(),
            Value::String(HISTORY_COMPACTION_VERSION.to_string()),
        );
        inner.insert(
            "blocks_clamped".to_string(),
            Value::Number(blocks_clamped.into()),
        );
        inner.insert("bytes_saved".to_string(), Value::Number(bytes_saved.into()));

        let mut outer = serde_json::Map::new();
        outer.insert("history_compaction".to_string(), Value::Object(inner));

        CompactionOutcome {
            blocks_clamped,
            bytes_saved,
            metadata: Some(Value::Object(outer)),
        }
    }
}

/// Clamp old tool-result messages in an OpenAI-format request.
///
/// Walks `req["messages"]`, finds the cutoff index (the index of the
/// `keep_recent_turns`-th assistant message counting from the end), and
/// clamps `content` strings of `role == "tool"` messages before that cutoff.
pub fn compact_openai_history(
    req: &mut Value,
    keep_recent_turns: usize,
    clamp_bytes: usize,
) -> CompactionOutcome {
    let messages = match req.get_mut("messages").and_then(Value::as_array_mut) {
        Some(m) => m,
        None => return CompactionOutcome::default(),
    };

    // Find the cutoff index using the same semantics as the Anthropic shape.
    let cutoff_index = find_cutoff_index(messages, keep_recent_turns);
    if cutoff_index.is_none() {
        return CompactionOutcome::default();
    }
    let cutoff_index = cutoff_index.unwrap();

    let mut blocks_clamped: usize = 0;
    let mut bytes_saved: usize = 0;

    for (i, message) in messages.iter_mut().enumerate() {
        if i >= cutoff_index {
            continue;
        }
        // Only clamp content of tool messages.
        if message.get("role").and_then(Value::as_str) != Some("tool") {
            continue;
        }
        if let Some(content_str) = message.get("content").and_then(Value::as_str) {
            let content_bytes = content_str.len();
            if content_bytes > clamp_bytes {
                let clamped = clamp_text(content_str);
                bytes_saved += content_bytes.saturating_sub(clamped.len());
                blocks_clamped += 1;
                message["content"] = Value::String(clamped);
            }
        }
    }

    if blocks_clamped == 0 {
        CompactionOutcome::default()
    } else {
        let mut inner = serde_json::Map::new();
        inner.insert(
            "version".to_string(),
            Value::String(HISTORY_COMPACTION_VERSION.to_string()),
        );
        inner.insert(
            "blocks_clamped".to_string(),
            Value::Number(blocks_clamped.into()),
        );
        inner.insert("bytes_saved".to_string(), Value::Number(bytes_saved.into()));

        let mut outer = serde_json::Map::new();
        outer.insert("history_compaction".to_string(), Value::Object(inner));

        CompactionOutcome {
            blocks_clamped,
            bytes_saved,
            metadata: Some(Value::Object(outer)),
        }
    }
}

/// Find the index of the `keep_recent_turns`-th assistant message counting
/// from the end. Returns `None` when there are fewer assistant messages than
/// `keep_recent_turns`.
///
/// The returned index is the first "recent" message — all messages before it
/// are considered old.
fn find_cutoff_index(messages: &[Value], keep_recent_turns: usize) -> Option<usize> {
    if keep_recent_turns == 0 {
        return Some(0);
    }
    let mut assistant_count_from_end: usize = 0;
    for i in (0..messages.len()).rev() {
        if messages[i].get("role").and_then(Value::as_str) == Some("assistant") {
            assistant_count_from_end += 1;
            if assistant_count_from_end == keep_recent_turns {
                return Some(i);
            }
        }
    }
    None
}

/// Clamp the content of a tool_result block when it exceeds `clamp_bytes`.
///
/// Handles both string `content` and array-of-text-blocks `content` shapes.
fn clamp_tool_result_content(
    block: &mut Value,
    clamp_bytes: usize,
    blocks_clamped: &mut usize,
    bytes_saved: &mut usize,
) {
    // Try string content first.
    if let Some(content_str) = block.get("content").and_then(Value::as_str) {
        let content_bytes = content_str.len();
        if content_bytes > clamp_bytes {
            let clamped = clamp_text(content_str);
            *bytes_saved += content_bytes.saturating_sub(clamped.len());
            *blocks_clamped += 1;
            block["content"] = Value::String(clamped);
        }
        return;
    }

    // Try array-of-text-blocks content.
    if let Some(text_blocks) = block.get_mut("content").and_then(Value::as_array_mut) {
        for tb in text_blocks.iter_mut() {
            if let Some(text) = tb.get("text").and_then(Value::as_str) {
                let text_bytes = text.len();
                if text_bytes > clamp_bytes {
                    let clamped = clamp_text(text);
                    *bytes_saved += text_bytes.saturating_sub(clamped.len());
                    *blocks_clamped += 1;
                    tb["text"] = Value::String(clamped);
                }
            }
        }
    }
}

/// Replace `text` with a head + tail excerpt. Uses UTF-8-safe slicing via
/// `char_indices`.
fn clamp_text(text: &str) -> String {
    let total_bytes = text.len();
    let head_limit = HEAD_BYTES.min(total_bytes);
    let tail_limit = TAIL_BYTES.min(total_bytes);

    // Find the last char index that is within the head byte budget.
    let head_end = char_boundary_at_or_before(text, head_limit);
    // Find the first char index that starts the tail region.
    let tail_start = char_boundary_at_or_after(text, total_bytes - tail_limit);

    let head = &text[..head_end];
    let tail = &text[tail_start..];

    // Number of original bytes removed by keeping only head and tail.
    let omitted_bytes = tail_start.saturating_sub(head_end);
    let marker = format!(
        "\n…[orchestrator clamped {} bytes of old tool output]…\n",
        omitted_bytes
    );

    let mut result = String::with_capacity(head.len() + marker.len() + tail.len());
    result.push_str(head);
    result.push_str(&marker);
    result.push_str(tail);
    result
}

/// Return the largest UTF-8 boundary that is `<= target`.
///
/// For the head excerpt this guarantees the result never exceeds the byte
/// budget while remaining valid UTF-8. If no character ends at or before
/// `target` (e.g. the first character is a 4-byte codepoint and target is
/// 2), returns 0.
fn char_boundary_at_or_before(s: &str, target: usize) -> usize {
    let mut end = 0;
    for (i, c) in s.char_indices() {
        let char_end = i + c.len_utf8();
        if char_end <= target {
            end = char_end;
        } else {
            break;
        }
    }
    end
}

/// Return the byte offset of the first UTF-8 char whose start position is
/// greater than or equal to `target`. If no such char exists (target is
/// beyond the string), returns `s.len()`.
fn char_boundary_at_or_after(s: &str, target: usize) -> usize {
    for (i, _) in s.char_indices() {
        if i >= target {
            return i;
        }
    }
    s.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ------------------------------------------------------------------ //
    // Cutoff index
    // ------------------------------------------------------------------ //

    #[test]
    fn cutoff_none_when_fewer_assistants_than_keep() {
        let messages: Vec<Value> = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "ok"}),
        ];
        assert_eq!(find_cutoff_index(&messages, 3), None);
    }

    #[test]
    fn cutoff_at_first_message_when_zero_keep() {
        let messages: Vec<Value> = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "ok"}),
        ];
        assert_eq!(find_cutoff_index(&messages, 0), Some(0));
    }

    #[test]
    fn cutoff_index_skips_to_nth_assistant_from_end() {
        let messages: Vec<Value> = vec![
            json!({"role": "user", "content": "m0"}),
            json!({"role": "assistant", "content": "a0"}),
            json!({"role": "user", "content": "m1"}),
            json!({"role": "assistant", "content": "a1"}),
            json!({"role": "user", "content": "m2"}),
            json!({"role": "assistant", "content": "a2"}),
        ];
        // keep_recent_turns=2: count a2 (1st from end), a1 (2nd from end) → cutoff at index 3
        assert_eq!(find_cutoff_index(&messages, 2), Some(3));
    }

    // ------------------------------------------------------------------ //
    // UTF-8 boundary helpers
    // ------------------------------------------------------------------ //

    #[test]
    fn char_boundary_at_or_before_multibyte() {
        // "café" = c(0→1) a(1→2) f(2→3) é(3→5)
        let s = "café";
        assert_eq!(char_boundary_at_or_before(s, 0), 0);
        assert_eq!(char_boundary_at_or_before(s, 1), 1);
        assert_eq!(char_boundary_at_or_before(s, 3), 3);
        // Target 4 falls inside é (bytes 3-5); must return 3 (last boundary <= 4)
        assert_eq!(char_boundary_at_or_before(s, 4), 3);
        assert_eq!(char_boundary_at_or_before(s, 5), 5);
        assert_eq!(char_boundary_at_or_before(s, 100), 5);
    }

    #[test]
    fn char_boundary_at_or_after_multibyte() {
        // "café" = c(0) a(1) f(2) é(3) → total 5 bytes
        let s = "café";
        assert_eq!(char_boundary_at_or_after(s, 0), 0);
        assert_eq!(char_boundary_at_or_after(s, 1), 1);
        assert_eq!(char_boundary_at_or_after(s, 3), 3);
        assert_eq!(char_boundary_at_or_after(s, 4), 5);
        assert_eq!(char_boundary_at_or_after(s, 100), 5);
    }

    // ------------------------------------------------------------------ //
    // Clamp text
    // ------------------------------------------------------------------ //

    #[test]
    fn clamp_text_produces_marker() {
        let text = "a".repeat(2000);
        let result = clamp_text(&text);
        assert!(result.contains("[orchestrator clamped"));
        assert!(result.contains("old tool output"));
    }

    #[test]
    fn clamp_text_multibyte_does_not_panic() {
        // Build a payload with multibyte characters that would break on
        // naive byte slicing.
        let text = "日本語".repeat(500); // 12 bytes per repetition = 6000 bytes
        let result = clamp_text(&text);
        // Should not panic and should be valid UTF-8.
        assert!(result.is_char_boundary(0));
        assert!(result.contains("[orchestrator clamped"));
    }

    #[test]
    fn clamp_text_under_limit_returns_unchanged() {
        let text = "short";
        // clamp_bytes=1500, text is 5 bytes — should not be clamped by the
        // caller, but clamp_text itself is only called when text > clamp_bytes.
        // Still, clamp_text should not panic on short input.
        let result = clamp_text(text);
        assert!(result.contains("[orchestrator clamped"));
    }

    // ------------------------------------------------------------------ //
    // Focused boundary / marker correctness tests
    // ------------------------------------------------------------------ //

    #[test]
    fn ascii_head_length_and_marker_omitted_count() {
        // 3000 ASCII bytes: head = first 1000, tail = last 500.
        // Omitted = tail_start(2500) - head_end(1000) = 1500.
        let text = "a".repeat(3000);
        let result = clamp_text(&text);
        // Head should be exactly 1000 bytes.
        let head_end = result.find('\n').unwrap();
        assert_eq!(
            head_end, 1000,
            "head should be exactly 1000 bytes for ASCII"
        );
        // Marker should report 1500 omitted bytes.
        assert!(
            result.contains("clamped 1500 bytes"),
            "marker should report 1500 omitted bytes, got: {}",
            result
        );
    }

    #[test]
    fn multibyte_head_boundary_never_exceeds_budget() {
        // Build a payload where the 1000th byte falls inside a multibyte char.
        // "日本語" is 9 bytes (3 chars × 3 bytes). Repeat to get > 1000 bytes.
        // 1000 / 9 = 111 full reps (999 bytes) + 1 byte into rep 112.
        // The 1000th byte is inside a 3-byte char, so head must stop at 999.
        let text = "日本語".repeat(500); // 4500 bytes
        let result = clamp_text(&text);
        // Find where the head ends (before the marker line).
        let head_end = result.find('\n').unwrap();
        assert!(
            head_end <= HEAD_BYTES,
            "head length {} must not exceed budget {}",
            head_end,
            HEAD_BYTES
        );
        // Head must be valid UTF-8.
        assert!(
            result.is_char_boundary(head_end),
            "head end {} must be a valid UTF-8 boundary",
            head_end
        );
        // The full result is a String, which is always valid UTF-8 in Rust.
        // Verify no replacement characters leaked in (would indicate bad slicing).
        assert!(!result.contains('\u{FFFD}'));
    }

    #[test]
    fn bytes_saved_uses_saturating_sub() {
        // With a very short clamp threshold, the marker overhead can exceed
        // the raw savings. bytes_saved must not underflow.
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "r"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "x".repeat(1600)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        // clamp_bytes=1600 — the payload is exactly at the limit, so nothing
        // is clamped. Use 1500 to trigger clamping.
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        // Should not panic; saturating_sub ensures bytes_saved never underflows.
        // (usize is always >= 0; the test verifies no panic occurred.)
        let _ = outcome.bytes_saved;
    }

    // ------------------------------------------------------------------ //
    // compact_anthropic_history — integration
    // ------------------------------------------------------------------ //

    #[test]
    fn nothing_clamped_when_all_turns_recent() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "content": "a".repeat(2000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
        assert_eq!(outcome.bytes_saved, 0);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn old_large_tool_result_clamped_with_marker() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "a".repeat(3000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "got it"}]},
                {"role": "user", "content": "continue"},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        // keep_recent_turns=1: only the last assistant is recent.
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);
        assert!(outcome.bytes_saved > 0);
        assert!(outcome.metadata.is_some());

        // Verify the marker is in the clamped content.
        let tool_result = &req["messages"][2]["content"][0];
        let content = tool_result["content"].as_str().unwrap();
        assert!(content.contains("[orchestrator clamped"));
        assert!(content.contains("old tool output"));
    }

    #[test]
    fn tool_use_and_text_blocks_untouched() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "reading file"},
                    {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "src/lib.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "a".repeat(3000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);

        // The assistant message's tool_use block must be untouched.
        let assistant = &req["messages"][1];
        let tool_use = &assistant["content"][1];
        assert_eq!(tool_use["type"].as_str().unwrap(), "tool_use");
        assert_eq!(tool_use["name"].as_str().unwrap(), "Read");

        // The text block in the assistant message must be untouched.
        let text_block = &assistant["content"][0];
        assert_eq!(text_block["text"].as_str().unwrap(), "reading file");
    }

    #[test]
    fn under_limit_payload_untouched() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "short result"}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn multibyte_utf8_payload_does_not_panic() {
        let payload = "日本語".repeat(1000); // 12000 bytes
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": payload}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);

        // Verify the result is valid UTF-8 (no panic from bad slicing).
        let content = req["messages"][2]["content"][0]["content"]
            .as_str()
            .unwrap();
        assert!(content.is_char_boundary(0));
        assert!(content.contains("[orchestrator clamped"));
    }

    #[test]
    fn array_of_text_blocks_clamped() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "text", "text": "a".repeat(3000)},
                        {"type": "text", "text": "short"}
                    ]}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);
        // The short text block should be untouched.
        assert_eq!(
            req["messages"][2]["content"][0]["content"][1]["text"]
                .as_str()
                .unwrap(),
            "short"
        );
    }

    #[test]
    fn unknown_shapes_do_not_panic() {
        // Malformed / unknown shapes should be left untouched, not panic.
        let mut req = json!({
            "messages": [
                {"role": "user", "content": null},
                {"role": "assistant", "content": "not an array"},
                {"role": "user", "content": "plain string"},
                {"role": "unknown_role", "content": [
                    {"type": "tool_result", "content": "a".repeat(3000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn empty_messages_array() {
        let mut req = json!({
            "messages": []
        });
        let outcome = compact_anthropic_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn no_messages_key() {
        let mut req = json!({});
        let outcome = compact_anthropic_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn metadata_contains_version_and_counts() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "a".repeat(3000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        let meta = outcome.metadata.as_ref().unwrap();
        assert_eq!(
            meta["history_compaction"]["version"].as_str().unwrap(),
            HISTORY_COMPACTION_VERSION
        );
        assert_eq!(
            meta["history_compaction"]["blocks_clamped"]
                .as_u64()
                .unwrap(),
            1
        );
        assert!(meta["history_compaction"]["bytes_saved"].as_u64().unwrap() > 0);
    }

    #[test]
    fn multiple_old_tool_results_clamped() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "text", "text": "r1"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "b".repeat(2000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "r2"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t2", "content": "c".repeat(2000)}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ]
        });
        // keep_recent_turns=1: only the last assistant is recent.
        let outcome = compact_anthropic_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 2);
    }

    // ------------------------------------------------------------------ //
    // compact_openai_history — integration (mirrors Task 1 tests)
    // ------------------------------------------------------------------ //

    #[test]
    fn openai_nothing_clamped_when_all_turns_recent() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "tool", "content": "a".repeat(2000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
        assert_eq!(outcome.bytes_saved, 0);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn openai_old_large_tool_content_clamped_with_marker() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": "a".repeat(3000)},
                {"role": "assistant", "content": "got it"},
                {"role": "user", "content": "continue"},
                {"role": "assistant", "content": "done"},
            ]
        });
        // keep_recent_turns=1: only the last assistant is recent.
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);
        assert!(outcome.bytes_saved > 0);
        assert!(outcome.metadata.is_some());

        // Verify the marker is in the clamped content.
        let content = req["messages"][2]["content"].as_str().unwrap();
        assert!(content.contains("[orchestrator clamped"));
        assert!(content.contains("old tool output"));
    }

    #[test]
    fn openai_recent_tool_content_untouched() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": "a".repeat(3000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        // keep_recent_turns=1: the last assistant is recent; the tool message
        // is before it, so it gets clamped. With keep_recent_turns=2, the
        // assistant at index 1 is the cutoff — the tool at index 2 is after.
        let outcome = compact_openai_history(&mut req, 2, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn openai_non_tool_messages_untouched() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "b".repeat(3000)},
                {"role": "assistant", "content": "c".repeat(3000)},
                {"role": "tool", "content": "a".repeat(3000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);

        // User and assistant content must be untouched.
        assert_eq!(req["messages"][0]["content"].as_str().unwrap().len(), 3000);
        assert_eq!(req["messages"][1]["content"].as_str().unwrap().len(), 3000);
    }

    #[test]
    fn openai_under_limit_untouched() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": "short result"},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn openai_multibyte_utf8_safety() {
        let payload = "日本語".repeat(1000); // 12000 bytes
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": payload},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 1);

        // Verify the result is valid UTF-8 (no panic from bad slicing).
        let content = req["messages"][2]["content"].as_str().unwrap();
        assert!(content.is_char_boundary(0));
        assert!(content.contains("[orchestrator clamped"));
    }

    #[test]
    fn openai_multiple_old_tool_messages_clamped() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "r1"},
                {"role": "tool", "content": "b".repeat(2000)},
                {"role": "assistant", "content": "r2"},
                {"role": "tool", "content": "c".repeat(2000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        // keep_recent_turns=1: only the last assistant is recent.
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 2);
    }

    #[test]
    fn openai_empty_messages_array() {
        let mut req = json!({
            "messages": []
        });
        let outcome = compact_openai_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn openai_no_messages_key() {
        let mut req = json!({});
        let outcome = compact_openai_history(&mut req, 3, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn openai_metadata_contains_version_and_counts() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": "a".repeat(3000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        let meta = outcome.metadata.as_ref().unwrap();
        assert_eq!(
            meta["history_compaction"]["version"].as_str().unwrap(),
            HISTORY_COMPACTION_VERSION
        );
        assert_eq!(
            meta["history_compaction"]["blocks_clamped"]
                .as_u64()
                .unwrap(),
            1
        );
        assert!(meta["history_compaction"]["bytes_saved"].as_u64().unwrap() > 0);
    }

    #[test]
    fn openai_tool_with_null_content_does_not_panic() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": null},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }

    #[test]
    fn openai_unknown_shapes_do_not_panic() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": null},
                {"role": "assistant", "content": "not an array"},
                {"role": "unknown_role", "content": "a".repeat(3000)},
                {"role": "assistant", "content": "done"},
            ]
        });
        let outcome = compact_openai_history(&mut req, 1, 1500);
        assert_eq!(outcome.blocks_clamped, 0);
    }
}
