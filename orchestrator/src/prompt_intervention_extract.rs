use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::prompt_intervention_taxonomy::SourceKind;

// --- Regex patterns (compiled once) -------------------------------------------

static UUID_RE: OnceLock<Regex> = OnceLock::new();
fn uuid_re() -> &'static Regex {
    UUID_RE.get_or_init(|| {
        Regex::new(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b").unwrap()
    })
}

static PATH_RE: OnceLock<Regex> = OnceLock::new();
fn path_re() -> &'static Regex {
    PATH_RE.get_or_init(|| Regex::new(r"\b(/[a-zA-Z0-9_./-]+)\b").unwrap())
}

static TS_RE: OnceLock<Regex> = OnceLock::new();
fn ts_re() -> &'static Regex {
    TS_RE.get_or_init(|| {
        Regex::new(r"\b\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}([.,]\d+)?([zZ]|[+-]\d{2}:\d{2})?\b")
            .unwrap()
    })
}

static DATE_RE: OnceLock<Regex> = OnceLock::new();
fn date_re() -> &'static Regex {
    DATE_RE.get_or_init(|| Regex::new(r"\b\d{4}-\d{2}-\d{2}\b").unwrap())
}

fn replace_system_reminders(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut in_system_reminder = false;
    for line in s.split('\n') {
        let lower = line.to_lowercase();
        if lower.contains("system reminder") {
            if !in_system_reminder {
                result.push_str("<system_reminder>");
                in_system_reminder = true;
            }
        } else {
            if in_system_reminder {
                result.push_str("\n");
            }
            result.push_str(line);
            in_system_reminder = false;
        }
    }
    result
}

static BEARER_RE: OnceLock<Regex> = OnceLock::new();
fn bearer_re() -> &'static Regex {
    BEARER_RE.get_or_init(|| Regex::new(r"(Bearer\s+)\S+").unwrap())
}

static AUTH_RE: OnceLock<Regex> = OnceLock::new();
fn auth_re() -> &'static Regex {
    AUTH_RE.get_or_init(|| Regex::new(r"(Authorization\s*:\s*)Basic\s*\S*").unwrap())
}

static COOKIE_RE: OnceLock<Regex> = OnceLock::new();
fn cookie_re() -> &'static Regex {
    COOKIE_RE.get_or_init(|| Regex::new(r"(Cookie\s*:\s*)\S+").unwrap())
}

static SK_RE: OnceLock<Regex> = OnceLock::new();
fn sk_re() -> &'static Regex {
    SK_RE.get_or_init(|| Regex::new(r"\bsk-[A-Za-z0-9_-]+").unwrap())
}

static SECRET_ASSIGN_RE: OnceLock<Regex> = OnceLock::new();
fn secret_assign_re() -> &'static Regex {
    SECRET_ASSIGN_RE
        .get_or_init(|| Regex::new(r"((?:password|token|api_key|secret)\s*[=:]\s*)\S+").unwrap())
}

// --- PromptSourceCandidate -----------------------------------------------------

/// A candidate extracted from a prompt payload, carrying source kind, text,
/// and ordinal position.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptSourceCandidate {
    pub source_kind: SourceKind,
    pub text: String,
    pub ordinal: usize,
}

// --- Extraction ----------------------------------------------------------------

/// Extract prompt source candidates from a JSON payload.
///
/// Order: latest user-role message first, then assistant-role messages in
/// request order, then tool-result messages in request order.
///
/// If no structured message text is extracted, returns one raw_prompt candidate
/// containing compact JSON string for the whole payload.
pub fn extract_prompt_source_candidates(payload: &Value) -> Vec<PromptSourceCandidate> {
    // Try to extract from a "messages" array
    if let Some(messages) = payload.get("messages").and_then(|v| v.as_array()) {
        let candidates = extract_from_messages(messages);
        if !candidates.is_empty() {
            return candidates;
        }
    }

    // Fallback: raw_prompt with compact JSON
    let compact = serde_json::to_string(payload).unwrap_or_default();
    vec![PromptSourceCandidate {
        source_kind: SourceKind::RawPrompt,
        text: compact,
        ordinal: 0,
    }]
}

fn extract_from_messages(messages: &[Value]) -> Vec<PromptSourceCandidate> {
    let mut user_candidates: Vec<PromptSourceCandidate> = Vec::new();
    let mut assistant_candidates: Vec<PromptSourceCandidate> = Vec::new();
    let mut tool_result_candidates: Vec<PromptSourceCandidate> = Vec::new();

    for (_idx, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str());
        let content = msg.get("content");

        match (role, content) {
            (Some("user"), Some(content_val)) => {
                extract_content(
                    content_val,
                    SourceKind::UserMessage,
                    &mut user_candidates,
                    &mut tool_result_candidates,
                );
            }
            (Some("assistant"), Some(content_val)) => {
                extract_content(
                    content_val,
                    SourceKind::AssistantMessage,
                    &mut assistant_candidates,
                    &mut tool_result_candidates,
                );
            }
            (Some("tool"), Some(content_val)) | (Some("tool_result"), Some(content_val)) => {
                extract_tool_content(content_val, &mut tool_result_candidates);
            }
            _ => {}
        }
    }

    // Collect: latest user first (reverse), then assistant in order, then tool_result in order
    let mut result = Vec::new();

    let mut user_rev: Vec<PromptSourceCandidate> = user_candidates;
    user_rev.reverse();
    result.extend(user_rev);

    result.extend(assistant_candidates);
    result.extend(tool_result_candidates);

    result
}

fn extract_content(
    content: &Value,
    role_kind: SourceKind,
    candidates: &mut Vec<PromptSourceCandidate>,
    tool_result_candidates: &mut Vec<PromptSourceCandidate>,
) {
    match content {
        Value::String(s) => {
            if !s.trim().is_empty() {
                candidates.push(PromptSourceCandidate {
                    source_kind: role_kind,
                    text: s.clone(),
                    ordinal: candidates.len(),
                });
            }
        }
        Value::Array(blocks) => {
            for block in blocks {
                let block_type = block.get("type").and_then(|v| v.as_str());
                match block_type {
                    Some("text") => {
                        if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                            if !text.trim().is_empty() {
                                candidates.push(PromptSourceCandidate {
                                    source_kind: role_kind,
                                    text: text.to_string(),
                                    ordinal: candidates.len(),
                                });
                            }
                        }
                    }
                    Some("tool_result") => {
                        if let Some(text) = extract_tool_result_text(block) {
                            tool_result_candidates.push(PromptSourceCandidate {
                                source_kind: SourceKind::ToolResult,
                                text,
                                ordinal: tool_result_candidates.len(),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn extract_tool_content(content: &Value, candidates: &mut Vec<PromptSourceCandidate>) {
    match content {
        Value::String(s) => {
            if !s.trim().is_empty() {
                candidates.push(PromptSourceCandidate {
                    source_kind: SourceKind::ToolResult,
                    text: s.clone(),
                    ordinal: candidates.len(),
                });
            }
        }
        Value::Array(blocks) => {
            for block in blocks {
                if let Some(text) = extract_tool_result_text(block) {
                    candidates.push(PromptSourceCandidate {
                        source_kind: SourceKind::ToolResult,
                        text,
                        ordinal: candidates.len(),
                    });
                }
            }
        }
        _ => {}
    }
}

fn extract_tool_result_text(block: &Value) -> Option<String> {
    if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
        return Some(bounded_tool_result_text(text));
    }
    if let Some(text) = block.get("content").and_then(|v| v.as_str()) {
        return Some(bounded_tool_result_text(text));
    }
    None
}

fn bounded_tool_result_text(text: &str) -> String {
    let max_len = 10000;
    if text.chars().count() > max_len {
        text.chars().take(max_len).collect()
    } else {
        text.to_string()
    }
}

// --- Normalization -------------------------------------------------------------

/// Normalize prompt text for fingerprinting.
pub fn normalize_prompt_text(text: &str) -> String {
    let mut result = text.to_lowercase();

    // Collapse repeated whitespace to one ASCII space
    result = collapse_whitespace(&result);

    // Replace UUID-like values
    result = uuid_re().replace_all(&result, "<uuid>").to_string();

    // Replace absolute Unix file paths
    result = path_re().replace_all(&result, "<path>").to_string();

    // Replace ISO-like dates/timestamps
    result = ts_re().replace_all(&result, "<timestamp>").to_string();
    result = date_re().replace_all(&result, "<timestamp>").to_string();

    // Replace system reminder blocks
    result = replace_system_reminders(&result);

    // Replace large text blocks over 1000 chars
    result = replace_large_text(&result);

    result
}

fn collapse_whitespace(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut prev_was_whitespace = false;
    for c in s.chars() {
        if c.is_whitespace() {
            if !prev_was_whitespace {
                result.push(' ');
            }
            prev_was_whitespace = true;
        } else {
            prev_was_whitespace = false;
            result.push(c);
        }
    }
    result.trim().to_string()
}

fn replace_large_text(s: &str) -> String {
    let mut result = String::new();
    let blocks: Vec<&str> = s.split("\n\n").collect();
    for (i, block) in blocks.iter().enumerate() {
        if i > 0 {
            result.push_str("\n\n");
        }
        if block.trim().chars().count() > 1000 {
            result.push_str("<large_text>");
        } else {
            result.push_str(block);
        }
    }
    result
}

// --- SHA-256 Hashing -----------------------------------------------------------

/// Compute SHA-256 hex digest of UTF-8 text bytes.
pub fn sha256_hex_text(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let result = hasher.finalize();
    hex_encode(&result)
}

/// Compute exact prompt hash (SHA-256 of exact text).
pub fn exact_prompt_hash(text: &str) -> String {
    sha256_hex_text(text)
}

/// Compute normalized prompt hash (SHA-256 of normalized text).
pub fn normalized_prompt_hash(text: &str) -> String {
    let normalized = normalize_prompt_text(text);
    sha256_hex_text(&normalized)
}

/// Compute evidence hash (SHA-256 of redacted excerpt as passed in).
pub fn evidence_hash(redacted_excerpt: &str) -> String {
    sha256_hex_text(redacted_excerpt)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

// --- Redaction -----------------------------------------------------------------

/// Redact sensitive values from text.
pub fn redact_evidence_excerpt(text: &str) -> String {
    let mut result = text.to_string();

    // Redact Bearer tokens
    result = bearer_re().replace_all(&result, "$1<redacted>").to_string();

    // Redact Authorization header values
    result = auth_re().replace_all(&result, "$1<redacted>").to_string();

    // Redact Cookie header values
    result = cookie_re().replace_all(&result, "$1<redacted>").to_string();

    // Redact sk- prefixed values
    result = sk_re().replace_all(&result, "sk-<redacted>").to_string();

    // Redact password/token/api_key assignments
    result = secret_assign_re()
        .replace_all(&result, "$1<redacted>")
        .to_string();

    result
}

// --- Bounded Evidence Excerpt --------------------------------------------------

/// Create a bounded evidence excerpt: redact, collapse whitespace, limit chars.
pub fn bounded_evidence_excerpt(text: &str, max_chars: usize) -> String {
    let redacted = redact_evidence_excerpt(text);
    let collapsed = collapse_whitespace(&redacted);
    let chars: Vec<char> = collapsed.chars().take(max_chars).collect();
    chars.into_iter().collect()
}

// --- Tests ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- Extraction tests ---

    #[test]
    fn extraction_order_latest_user_then_assistant_then_tool_result() {
        let payload = serde_json::json!({
            "messages": [
                {"role": "user", "content": "first user message"},
                {"role": "assistant", "content": "assistant reply"},
                {"role": "user", "content": "second user message"}
            ]
        });

        let candidates = extract_prompt_source_candidates(&payload);

        assert_eq!(candidates.len(), 3);
        assert_eq!(candidates[0].source_kind, SourceKind::UserMessage);
        assert_eq!(candidates[0].text, "second user message");
        assert_eq!(candidates[1].source_kind, SourceKind::UserMessage);
        assert_eq!(candidates[1].text, "first user message");
        assert_eq!(candidates[2].source_kind, SourceKind::AssistantMessage);
        assert_eq!(candidates[2].text, "assistant reply");
    }

    #[test]
    fn extraction_array_content_text_and_tool_result() {
        let payload = serde_json::json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "tool_result", "text": "tool output here"}
                    ]
                }
            ]
        });

        let candidates = extract_prompt_source_candidates(&payload);

        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].source_kind, SourceKind::UserMessage);
        assert_eq!(candidates[0].text, "hello");
        assert_eq!(candidates[1].source_kind, SourceKind::ToolResult);
        assert_eq!(candidates[1].text, "tool output here");
    }

    #[test]
    fn extraction_no_messages_fallback_raw_prompt() {
        let payload = serde_json::json!({
            "some_field": "value",
            "data": 123
        });

        let candidates = extract_prompt_source_candidates(&payload);

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].source_kind, SourceKind::RawPrompt);
        assert!(candidates[0].text.contains("some_field"));
        assert!(candidates[0].text.contains("value"));
    }

    #[test]
    fn extraction_empty_messages_fallback_raw_prompt() {
        let payload = serde_json::json!({
            "messages": []
        });

        let candidates = extract_prompt_source_candidates(&payload);

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].source_kind, SourceKind::RawPrompt);
    }

    #[test]
    fn extraction_tool_role_messages() {
        let payload = serde_json::json!({
            "messages": [
                {"role": "user", "content": "query"},
                {"role": "tool", "content": "tool result text"}
            ]
        });

        let candidates = extract_prompt_source_candidates(&payload);

        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].source_kind, SourceKind::UserMessage);
        assert_eq!(candidates[0].text, "query");
        assert_eq!(candidates[1].source_kind, SourceKind::ToolResult);
        assert_eq!(candidates[1].text, "tool result text");
    }

    // --- Hash tests ---

    #[test]
    fn exact_hash_changes_on_any_text_change() {
        let h1 = exact_prompt_hash("hello world");
        let h2 = exact_prompt_hash("hello World");
        assert_ne!(h1, h2);

        let h3 = exact_prompt_hash("hello world ");
        assert_ne!(h1, h3);
    }

    #[test]
    fn normalized_hash_collapses_whitespace_case() {
        let h1 = normalized_prompt_hash("Hello  World");
        let h2 = normalized_prompt_hash("hello world");
        assert_eq!(h1, h2);

        let h3 = normalized_prompt_hash("HELLO\t\tWORLD");
        assert_eq!(h1, h3);
    }

    #[test]
    fn normalized_hash_preserves_steering_phrase_equivalence() {
        let h1 = normalized_prompt_hash("do not implement this feature");
        let h2 = normalized_prompt_hash("Do Not Implement This Feature");
        assert_eq!(h1, h2);
    }

    // --- Normalization tests ---

    #[test]
    fn normalization_replaces_uuid() {
        let result = normalize_prompt_text("id is 550e8400-e29b-41d4-a716-446655440000 here");
        assert!(result.contains("<uuid>"));
        assert!(!result.contains("550e8400"));
    }

    #[test]
    fn normalization_replaces_path() {
        let result = normalize_prompt_text("file at /usr/local/bin/python3");
        assert!(result.contains("<path>"));
    }

    #[test]
    fn normalization_replaces_timestamp() {
        let result = normalize_prompt_text("created at 2024-01-15T10:30:00Z");
        assert!(result.contains("<timestamp>"));
        assert!(!result.contains("2024-01-15"));
    }

    #[test]
    fn normalization_replaces_large_text() {
        let large = "x".repeat(1001);
        let text = format!("before\n\n{}\n\nafter", large);
        let result = normalize_prompt_text(&text);
        assert!(result.contains("<large_text>"));
        assert!(!result.contains(&"x".repeat(1001)));
    }

    #[test]
    fn normalization_replaces_system_reminder() {
        let text = "some text\nsystem reminder: please be careful\nmore text";
        let result = normalize_prompt_text(text);
        assert!(result.contains("<system_reminder>"));
    }

    #[test]
    fn normalization_preserves_imperative_phrases() {
        let result = normalize_prompt_text("do not implement this feature");
        assert!(result.contains("do not implement"));
    }

    // --- Redaction tests ---

    #[test]
    fn redaction_bearer_token() {
        let result = redact_evidence_excerpt("Authorization: Bearer mysecrettoken123");
        assert!(result.contains("Bearer <redacted>"));
        assert!(!result.contains("mysecrettoken123"));
    }

    #[test]
    fn redaction_authorization_header() {
        let result = redact_evidence_excerpt("Authorization: Basic abc123");
        assert!(result.contains("Authorization: <redacted>"));
        assert!(!result.contains("Basic"));
    }

    #[test]
    fn redaction_cookie_header() {
        let result = redact_evidence_excerpt("Cookie: session=abc123; user=john");
        assert!(result.contains("Cookie: <redacted>"));
    }

    #[test]
    fn redaction_sk_prefix() {
        let result = redact_evidence_excerpt("key is sk-ant123456789");
        assert!(result.contains("sk-<redacted>"));
        assert!(!result.contains("ant123456789"));
    }

    #[test]
    fn redaction_password_assignment() {
        let result = redact_evidence_excerpt("password=supersecret123");
        assert!(result.contains("password=<redacted>"));
        assert!(!result.contains("supersecret123"));
    }

    #[test]
    fn redaction_token_assignment() {
        let result = redact_evidence_excerpt("token = mytoken456");
        assert!(result.contains("token"));
        assert!(result.contains("<redacted>"));
        assert!(!result.contains("mytoken456"));
    }

    #[test]
    fn redaction_api_key_assignment() {
        let result = redact_evidence_excerpt("api_key=sk_live_abc123");
        assert!(result.contains("api_key="));
        assert!(result.contains("<redacted>"));
    }

    // --- Bounded evidence excerpt tests ---

    #[test]
    fn bounded_evidence_respects_char_count() {
        let text = "a".repeat(1000);
        let result = bounded_evidence_excerpt(&text, 50);
        assert!(result.chars().count() <= 50);
    }

    #[test]
    fn bounded_evidence_redacts_before_bounding() {
        let text = "password=secret123 and more text here";
        let result = bounded_evidence_excerpt(text, 100);
        assert!(result.contains("<redacted>"));
        assert!(!result.contains("secret123"));
        assert!(result.chars().count() <= 100);
    }

    // --- Evidence hash tests ---

    #[test]
    fn evidence_hash_is_deterministic() {
        let h1 = evidence_hash("redacted excerpt text");
        let h2 = evidence_hash("redacted excerpt text");
        assert_eq!(h1, h2);
    }

    #[test]
    fn evidence_hash_differs_for_different_input() {
        let h1 = evidence_hash("text one");
        let h2 = evidence_hash("text two");
        assert_ne!(h1, h2);
    }

    #[test]
    fn sha256_hex_is_64_chars() {
        let hash = sha256_hex_text("test");
        assert_eq!(hash.len(), 64);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
