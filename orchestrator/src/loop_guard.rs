use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::live_status::AGENTIC_STATUS_PREFIX;

const MIN_WINDOW_CHARS: usize = 1600;
const BLOCK_WINDOW_CHARS: usize = 4000;
const NGRAM_WINDOW_CHARS: usize = 2400;
const MAX_TAIL_BYTES: usize = 12_288;
const KEEP_TAIL_BYTES: usize = 8192;
const CHECK_STRIDE_CHARS: usize = 256;
const MIN_BLOCK_CHARS: usize = 70;
const REPEAT_BLOCK_THRESHOLD: usize = 4;
const MIN_NGRAM_WORDS: usize = 180;
const NGRAM_UNIQUE_THRESHOLD: f64 = 0.35;
const MAX_NGRAM_REPEAT_THRESHOLD: usize = 5;
const NGRAM_SIZE: usize = 8;
const MAX_RECENT_TOOL_TURNS: usize = 6;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopDetection {
    pub channel: String,
    pub reason: String,
    pub signature: String,
    pub detail: String,
    pub chars_observed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLoopAnomaly {
    pub kind: String,
    pub backend_id: String,
    pub model: String,
    pub reason: String,
    pub signature: String,
    pub detail: String,
    pub reasoning_chars: usize,
    pub content_chars: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MessageLoopSignals {
    pub repeated_tool_calls: u32,
    pub consecutive_tool_errors: u32,
    pub signature: Option<String>,
}

/// Rolling mid-stream repetition watchdog for OpenAI `/v1/chat/completions` and
/// Anthropic `/v1/messages` SSE responses. Detects degenerate CoT or text loops
/// without waiting for `max_tokens` to exhaust.
#[derive(Debug, Default)]
pub struct StreamLoopWatchdog {
    pending_line: String,
    reasoning_tail: String,
    content_tail: String,
    total_reasoning_chars: usize,
    total_content_chars: usize,
    last_checked_reasoning: usize,
    last_checked_content: usize,
    saw_tool_call: bool,
    triggered: Option<LoopDetection>,
}

impl StreamLoopWatchdog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reasoning_chars(&self) -> usize {
        self.total_reasoning_chars
    }

    pub fn content_chars(&self) -> usize {
        self.total_content_chars
    }

    pub fn is_empty_length_truncation(&self, stop_reason: Option<&str>) -> bool {
        matches!(stop_reason, Some("length" | "max_tokens"))
            && self.total_content_chars == 0
            && !self.saw_tool_call
    }

    pub fn ingest_openai_sse_chunk(&mut self, chunk: &[u8]) -> Option<LoopDetection> {
        if self.triggered.is_some() {
            return None;
        }
        let lines = self.drain_sse_lines(chunk);
        for line in lines {
            let Some(data) = parse_sse_data_json(&line) else {
                continue;
            };
            let Some(choices) = data.get("choices").and_then(Value::as_array) else {
                continue;
            };
            for choice in choices {
                let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                    continue;
                };
                if delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
                {
                    self.saw_tool_call = true;
                }
                for field in ["reasoning_content", "reasoning"] {
                    if let Some(text) = delta.get(field).and_then(Value::as_str) {
                        if let Some(det) = self.push_reasoning(text) {
                            return Some(det);
                        }
                    }
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    if let Some(det) = self.push_content(text) {
                        return Some(det);
                    }
                }
            }
        }
        None
    }

    pub fn ingest_anthropic_sse_chunk(&mut self, chunk: &[u8]) -> Option<LoopDetection> {
        if self.triggered.is_some() {
            return None;
        }
        let lines = self.drain_sse_lines(chunk);
        for line in lines {
            let Some(data) = parse_sse_data_json(&line) else {
                continue;
            };
            match data.get("type").and_then(Value::as_str) {
                Some("content_block_start") => {
                    if data.pointer("/content_block/type").and_then(Value::as_str)
                        == Some("tool_use")
                    {
                        self.saw_tool_call = true;
                    }
                }
                Some("content_block_delta") => {
                    let Some(delta) = data.get("delta").and_then(Value::as_object) else {
                        continue;
                    };
                    match delta.get("type").and_then(Value::as_str) {
                        Some("thinking_delta") => {
                            if let Some(text) = delta.get("thinking").and_then(Value::as_str) {
                                if let Some(det) = self.push_reasoning(text) {
                                    return Some(det);
                                }
                            }
                        }
                        Some("text_delta") => {
                            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                                if let Some(det) = self.push_content(text) {
                                    return Some(det);
                                }
                            }
                        }
                        Some("input_json_delta") => {
                            self.saw_tool_call = true;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn drain_sse_lines(&mut self, chunk: &[u8]) -> Vec<String> {
        self.pending_line
            .push_str(&String::from_utf8_lossy(chunk));
        let mut complete = Vec::new();
        while let Some(pos) = self.pending_line.find('\n') {
            let mut line: String = self.pending_line.drain(..=pos).collect();
            if line.ends_with('\n') {
                line.pop();
            }
            if line.ends_with('\r') {
                line.pop();
            }
            complete.push(line);
        }
        complete
    }

    fn push_reasoning(&mut self, text: &str) -> Option<LoopDetection> {
        let filtered = strip_agentic_lines(text);
        if filtered.is_empty() {
            return None;
        }
        self.total_reasoning_chars += filtered.chars().count();
        self.reasoning_tail.push_str(&filtered);
        trim_tail_bytes(&mut self.reasoning_tail);
        if self.total_reasoning_chars - self.last_checked_reasoning >= CHECK_STRIDE_CHARS {
            self.last_checked_reasoning = self.total_reasoning_chars;
            if let Some(det) = check_tail(
                &self.reasoning_tail,
                "reasoning",
                self.total_reasoning_chars,
            ) {
                self.triggered = Some(det.clone());
                return Some(det);
            }
        }
        None
    }

    fn push_content(&mut self, text: &str) -> Option<LoopDetection> {
        if text.is_empty() {
            return None;
        }
        self.total_content_chars += text.chars().count();
        self.content_tail.push_str(text);
        trim_tail_bytes(&mut self.content_tail);
        if self.total_content_chars - self.last_checked_content >= CHECK_STRIDE_CHARS {
            self.last_checked_content = self.total_content_chars;
            if let Some(det) = check_tail(&self.content_tail, "content", self.total_content_chars)
            {
                self.triggered = Some(det.clone());
                return Some(det);
            }
        }
        None
    }
}

fn parse_sse_data_json(line: &str) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return None;
    }
    let data = trimmed.strip_prefix("data:")?.trim();
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    serde_json::from_str::<Value>(data).ok()
}

fn strip_agentic_lines(text: &str) -> String {
    if !text.contains(AGENTIC_STATUS_PREFIX) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    for segment in text.split_inclusive('\n') {
        if segment.trim_start().starts_with(AGENTIC_STATUS_PREFIX) {
            continue;
        }
        out.push_str(segment);
    }
    out
}

fn trim_tail_bytes(buf: &mut String) {
    if buf.len() <= MAX_TAIL_BYTES {
        return;
    }
    let target_start = buf.len() - KEEP_TAIL_BYTES;
    let mut start = target_start;
    while start < buf.len() && !buf.is_char_boundary(start) {
        start += 1;
    }
    buf.drain(..start);
}

fn tail_chars_suffix(text: &str, max_chars: usize) -> &str {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text;
    }
    let skip = total_chars - max_chars;
    let byte_idx = text
        .char_indices()
        .nth(skip)
        .map_or(text.len(), |(idx, _)| idx);
    &text[byte_idx..]
}

fn normalize_ws_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_ws = false;
    for ch in input.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            in_ws = false;
        }
    }
    out
}

fn check_tail(tail: &str, channel: &str, chars_observed: usize) -> Option<LoopDetection> {
    let window = tail_chars_suffix(tail, BLOCK_WINDOW_CHARS);
    if window.chars().count() < MIN_WINDOW_CHARS {
        return None;
    }

    // 1. Repeated paragraph/line block detector.
    let para_blocks: Vec<&str> = window
        .split("\n\n")
        .filter(|s| !s.trim().is_empty())
        .collect();
    let chunks: Vec<&str> = if para_blocks.len() >= 4 {
        para_blocks
    } else {
        window.lines().filter(|s| !s.trim().is_empty()).collect()
    };

    let mut block_counts: HashMap<String, usize> = HashMap::new();
    for chunk in chunks {
        let normalized = normalize_ws_lower(chunk);
        if normalized.chars().count() < MIN_BLOCK_CHARS {
            continue;
        }
        let count = block_counts.entry(normalized).or_insert(0);
        *count += 1;
        if *count >= REPEAT_BLOCK_THRESHOLD {
            return Some(LoopDetection {
                channel: channel.to_string(),
                reason: format!("repeated_{channel}_block"),
                signature: format!("degenerate_loop:{channel}_block_repeat"),
                detail: format!(
                    "normalized {channel} block (>={MIN_BLOCK_CHARS} chars) repeated {} times in last {BLOCK_WINDOW_CHARS} chars",
                    *count
                ),
                chars_observed,
            });
        }
    }

    // 2. Rolling 8-gram collapse detector.
    let ngram_window = tail_chars_suffix(tail, NGRAM_WINDOW_CHARS);
    let words: Vec<String> = ngram_window
        .split_whitespace()
        .map(str::to_lowercase)
        .collect();
    if words.len() >= MIN_NGRAM_WORDS {
        let total_windows = words.len() - NGRAM_SIZE + 1;
        let mut counts: HashMap<Vec<&str>, usize> = HashMap::with_capacity(total_windows);
        let mut max_count = 0usize;
        for w in words.windows(NGRAM_SIZE) {
            let key: Vec<&str> = w.iter().map(String::as_str).collect();
            let entry = counts.entry(key).or_insert(0);
            *entry += 1;
            if *entry > max_count {
                max_count = *entry;
            }
        }
        let unique_ratio = counts.len() as f64 / total_windows as f64;
        if unique_ratio < NGRAM_UNIQUE_THRESHOLD && max_count >= MAX_NGRAM_REPEAT_THRESHOLD {
            return Some(LoopDetection {
                channel: channel.to_string(),
                reason: format!("{channel}_ngram_collapse"),
                signature: format!("degenerate_loop:{channel}_ngram_collapse"),
                detail: format!(
                    "{channel} 8-gram unique_ratio={unique_ratio:.3} (< {NGRAM_UNIQUE_THRESHOLD}) max_repeat={max_count} over {} words",
                    words.len()
                ),
                chars_observed,
            });
        }
    }

    None
}

/// Inspect the trailing `messages` array in an incoming OpenAI or Anthropic
/// request for harness-level loops (repeated identical tool calls or a streak of
/// failing tool executions). Never mutates the payload.
pub fn detect_message_history_loop(payload: &Value, is_anthropic: bool) -> MessageLoopSignals {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return MessageLoopSignals::default();
    };

    let mut signals = MessageLoopSignals::default();

    // 1. Collect signatures of the last up to 6 assistant turns containing tool calls.
    let mut recent_tool_sigs: Vec<(String, String)> = Vec::new();
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if let Some((sig, first_name)) = extract_assistant_tool_signature(msg, is_anthropic) {
            recent_tool_sigs.push((sig, first_name));
            if recent_tool_sigs.len() >= MAX_RECENT_TOOL_TURNS {
                break;
            }
        }
    }
    if let Some((latest_sig, first_name)) = recent_tool_sigs.first() {
        let repeats = recent_tool_sigs
            .iter()
            .filter(|(sig, _)| sig == latest_sig)
            .count() as u32;
        signals.repeated_tool_calls = repeats;
        if repeats >= 3 {
            signals.signature = Some(format!("repeated_tool_call:{first_name}"));
        }
    }

    // 2. Count consecutive failing tool results walking backward from the tail.
    let mut error_streak: u32 = 0;
    for msg in messages.iter().rev() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if !is_anthropic {
            match role {
                "tool" => {
                    let text = extract_text_value(msg.get("content"));
                    if looks_like_tool_error(&text) {
                        error_streak = error_streak.saturating_add(1);
                    } else {
                        break;
                    }
                }
                "assistant" => {
                    if extract_assistant_tool_signature(msg, false).is_none() {
                        break;
                    }
                }
                "user" => {
                    let text = extract_text_value(msg.get("content"));
                    if !is_synthetic_wrapper(&text) {
                        break;
                    }
                }
                _ => break,
            }
        } else {
            match role {
                "user" => {
                    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                        let tool_results: Vec<&Value> = blocks
                            .iter()
                            .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                            .collect();
                        if tool_results.is_empty() {
                            let text = extract_text_value(msg.get("content"));
                            if !is_synthetic_wrapper(&text) {
                                break;
                            }
                        } else {
                            let mut hit_clean = false;
                            for block in tool_results.into_iter().rev() {
                                let is_err_flag =
                                    block.get("is_error").and_then(Value::as_bool) == Some(true);
                                let block_text = extract_text_value(block.get("content"));
                                if is_err_flag || looks_like_tool_error(&block_text) {
                                    error_streak = error_streak.saturating_add(1);
                                } else {
                                    hit_clean = true;
                                    break;
                                }
                            }
                            if hit_clean {
                                break;
                            }
                        }
                    } else {
                        let text = extract_text_value(msg.get("content"));
                        if !is_synthetic_wrapper(&text) {
                            break;
                        }
                    }
                }
                "assistant" => {
                    if extract_assistant_tool_signature(msg, true).is_none() {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
    signals.consecutive_tool_errors = error_streak;
    if signals.signature.is_none() && error_streak >= 3 {
        signals.signature = Some("consecutive_tool_errors".to_string());
    }

    signals
}

fn extract_assistant_tool_signature(msg: &Value, is_anthropic: bool) -> Option<(String, String)> {
    let mut parts = Vec::new();
    let mut first_name = None;

    if !is_anthropic {
        let calls = msg.get("tool_calls").and_then(Value::as_array)?;
        for tc in calls {
            let fn_obj = tc.get("function")?;
            let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty() {
                continue;
            }
            if first_name.is_none() {
                first_name = Some(name.to_string());
            }
            let args = fn_obj
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            parts.push(format!("{name}:{args}"));
        }
    } else {
        let blocks = msg.get("content").and_then(Value::as_array)?;
        for block in blocks {
            if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                continue;
            }
            let name = block.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty() {
                continue;
            }
            if first_name.is_none() {
                first_name = Some(name.to_string());
            }
            let input_json = block
                .get("input")
                .and_then(|v| serde_json::to_string(v).ok())
                .unwrap_or_default();
            parts.push(format!("{name}:{input_json}"));
        }
    }

    if parts.is_empty() {
        return None;
    }
    Some((parts.join("|"), first_name.unwrap_or_default()))
}

fn extract_text_value(val: Option<&Value>) -> String {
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
                item.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| item.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

fn is_synthetic_wrapper(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.is_empty()
        || trimmed.starts_with("<system-reminder>")
        || trimmed.starts_with("<system-notice>")
}

fn looks_like_tool_error(text: &str) -> bool {
    if text.contains("Command exited with code ") {
        if let Some(after) = text.split("Command exited with code ").nth(1) {
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if digits.parse::<u32>().is_ok_and(|code| code != 0) {
                return true;
            }
        }
    }
    for prefix in ["Exit code: ", "exit status "] {
        if let Some(after) = text.split(prefix).nth(1) {
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if digits.parse::<u32>().is_ok_and(|code| code != 0) {
                return true;
            }
        }
    }
    text.contains("Traceback (most recent call last):")
        || text.contains("error[E")
        || text.contains("--- FAIL:")
        || text.contains("\nFAIL\t")
        || text.starts_with("FAIL\t")
        || text.contains("panic: ")
        || text.contains("fatal: ")
        || text.contains("SyntaxError:")
        || text.contains("Command failed")
        || text.contains("\"is_error\":true")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_openai_reasoning_chunk(delta: &str) -> Vec<u8> {
        format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl-test",
                "choices": [{"index": 0, "delta": {"reasoning_content": delta}, "finish_reason": null}]
            })
        )
        .into_bytes()
    }

    #[test]
    fn watchdog_trips_quickly_on_warwizard_style_paragraph_loop() {
        let mut watchdog = StreamLoopWatchdog::new();
        // Inject initial status line which must be ignored.
        assert!(watchdog
            .ingest_openai_sse_chunk(&make_openai_reasoning_chunk(
                "[agentic-os] routed -> tensorfold-dsv41-halo1 (fast, effort=high, ~197952 tok)\n"
            ))
            .is_none());

        let looping_block = concat!(
            "Hmm — the save's +0x43 = 0 = the skill = 0 (the live) ✓. The patch = 45 → the popup = not. So the engine's 0x13cbf ≠ the save's +0x43.\n\n",
            "I'm going in circles. Let me stop the analysis and take the empirical route: the live = no popup with the save[0x43] = 0 AND 45. So the skill ≠ the save's +0x43. The skill = the engine's 0x13cbf = the runtime's BSS = the game's field.\n\n",
            "So the engine's member 1 ≠ the save's +0x00. The engine's member 1 = the save's +0x0a → the engine's 0x13cbf = the save's +0x4d = 71 → the popup = always. The live = no popup.\n\n"
        );

        let mut detected = None;
        for _ in 0..8 {
            if let Some(det) =
                watchdog.ingest_openai_sse_chunk(&make_openai_reasoning_chunk(looping_block))
            {
                detected = Some(det);
                break;
            }
        }
        let det = detected.expect("watchdog should trigger before 6KB");
        assert_eq!(det.channel, "reasoning");
        assert!(det.chars_observed < 6000, "observed={}", det.chars_observed);
    }

    #[test]
    fn watchdog_does_not_false_positive_on_normal_long_markdown_code() {
        let mut watchdog = StreamLoopWatchdog::new();
        for i in 0..30 {
            let block = format!(
                "### Step {i}: Inspecting module handler_{i}.rs\n\nChecking function parse_payload_{i} at line {} for schema invariant {}.\n\n```rust\nfn verify_stage_{i}(val: usize) -> usize {{ val + {} }}\n```\n\n",
                i * 17 + 10,
                i * 3 + 1,
                i * 5
            );
            let sse = format!(
                "data: {}\n\n",
                json!({"choices": [{"index": 0, "delta": {"content": block}}]})
            );
            assert!(
                watchdog.ingest_openai_sse_chunk(sse.as_bytes()).is_none(),
                "false positive at iteration {i}"
            );
        }
    }

    #[test]
    fn watchdog_ignores_agentic_os_status_lines_and_handles_split_sse_chunks() {
        let mut watchdog = StreamLoopWatchdog::new();
        for i in 0..25 {
            let status = format!(
                "[agentic-os] prefilling on tensorfold-dsv41-halo1 ({}s elapsed, ~180000 tok)...\n",
                i * 10
            );
            assert!(watchdog
                .ingest_openai_sse_chunk(&make_openai_reasoning_chunk(&status))
                .is_none());
        }
        assert_eq!(watchdog.reasoning_chars(), 0);

        // Feed split-boundary Anthropic SSE frames containing a collapsing 8-gram loop.
        let spam = "So the skill equals the runtime BSS field and the patch offset is wrong ";
        let repeated = spam.repeat(24);
        let anthropic_sse = format!(
            "event: content_block_delta\ndata: {}\n\n",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": repeated}
            })
        );
        let mut tripped = None;
        for slice in anthropic_sse.as_bytes().chunks(37) {
            if let Some(det) = watchdog.ingest_anthropic_sse_chunk(slice) {
                tripped = Some(det);
                break;
            }
        }
        let det = tripped.expect("split anthropic SSE loop should trip watchdog");
        assert_eq!(det.channel, "reasoning");
    }

    #[test]
    fn empty_length_truncation_distinguishes_zero_output_from_real_output() {
        let mut watchdog = StreamLoopWatchdog::new();
        let _ = watchdog.ingest_openai_sse_chunk(&make_openai_reasoning_chunk("thinking only"));
        assert!(watchdog.is_empty_length_truncation(Some("length")));
        assert!(watchdog.is_empty_length_truncation(Some("max_tokens")));
        assert!(!watchdog.is_empty_length_truncation(Some("stop")));

        let text_sse = format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {"content": "Final answer"}}]})
        );
        let _ = watchdog.ingest_openai_sse_chunk(text_sse.as_bytes());
        assert!(!watchdog.is_empty_length_truncation(Some("length")));

        let mut tc_watchdog = StreamLoopWatchdog::new();
        let tc_sse = format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "bash"}}]}}]})
        );
        let _ = tc_watchdog.ingest_openai_sse_chunk(tc_sse.as_bytes());
        assert!(!tc_watchdog.is_empty_length_truncation(Some("length")));
    }

    #[test]
    fn message_history_detects_repeated_tool_calls_and_error_streaks_without_false_positives() {
        let repeated_openai = json!({
            "messages": [
                {"role": "user", "content": "fix build"},
                {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}}]},
                {"role": "tool", "content": "Command exited with code 101\nerror[E0308]: mismatched types"},
                {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}}]},
                {"role": "tool", "content": "Command exited with code 101\nerror[E0308]: mismatched types"},
                {"role": "assistant", "tool_calls": [{"id": "3", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}}]},
                {"role": "tool", "content": "Command exited with code 101\nerror[E0308]: mismatched types"},
                {"role": "user", "content": "<system-reminder>continue</system-reminder>"}
            ]
        });
        let sig = detect_message_history_loop(&repeated_openai, false);
        assert_eq!(sig.repeated_tool_calls, 3);
        assert_eq!(sig.consecutive_tool_errors, 3);
        assert_eq!(sig.signature.as_deref(), Some("repeated_tool_call:bash"));

        // Clean passing tool result resets consecutive_tool_errors; reading code mentioning "error" does not trigger.
        let clean_openai = json!({
            "messages": [
                {"role": "user", "content": "inspect error handling"},
                {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cat err.rs\"}"}}]},
                {"role": "tool", "content": "Command exited with code 1"},
                {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"err.rs\"}"}}]},
                {"role": "tool", "content": "pub fn handle_error() { /* error handling code */ }"}
            ]
        });
        let clean_sig = detect_message_history_loop(&clean_openai, false);
        assert_eq!(clean_sig.repeated_tool_calls, 1);
        assert_eq!(clean_sig.consecutive_tool_errors, 0);

        // Anthropic tool_use + tool_result with is_error: true
        let anthropic_req = json!({
            "messages": [
                {"role": "user", "content": "run tests"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": "failed"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "pytest"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "is_error": true, "content": "failed"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "Bash", "input": {"command": "pytest"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "is_error": true, "content": "failed"}]}
            ]
        });
        let a_sig = detect_message_history_loop(&anthropic_req, true);
        assert_eq!(a_sig.repeated_tool_calls, 3);
        assert_eq!(a_sig.consecutive_tool_errors, 3);
    }
}
