use serde_json::Value;

const MAX_EXTRACTED_USER_CONTENT_CHARS: usize = 8_000;

/// Extract the latest real user text from an Anthropic or OpenAI request.
///
/// Harnesses like Claude Code and `omp` prepend `<system-reminder>` and
/// `<system-injection>` blocks (or emit `"Please continue"` auto-continuations)
/// inside user messages. Those are harness plumbing, not the user's coding task,
/// and would otherwise skew intent classification and risk-profile matching.
pub(crate) fn extract_user_content_from_anthropic(req: &Value) -> String {
    extract_user_content_from_messages(req)
}

pub(crate) fn extract_user_content_from_messages(req: &Value) -> String {
    let Some(messages) = req.get("messages").and_then(|v| v.as_array()) else {
        return String::new();
    };

    let mut fallback: Option<String> = None;
    for msg in messages
        .iter()
        .rev()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
    {
        let Some(text) = msg.get("content").map(extract_real_text_from_content) else {
            continue;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_trivial_continuation(trimmed) {
            if fallback.is_none() {
                fallback = Some(trimmed.to_string());
            }
            continue;
        }
        return trimmed
            .chars()
            .take(MAX_EXTRACTED_USER_CONTENT_CHARS)
            .collect();
    }

    fallback
        .unwrap_or_default()
        .chars()
        .take(MAX_EXTRACTED_USER_CONTENT_CHARS)
        .collect()
}

fn is_trivial_continuation(text: &str) -> bool {
    matches!(
        text.trim()
            .trim_end_matches('.')
            .to_ascii_lowercase()
            .as_str(),
        "continue" | "please continue" | "keep going" | "go on" | "proceed"
    )
}

pub(crate) fn extract_first_real_user_text(req: &Value) -> String {
    let Some(messages) = req.get("messages").and_then(|v| v.as_array()) else {
        return String::new();
    };
    messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .filter_map(|m| m.get("content").map(extract_real_text_from_content))
        .find(|text| !text.trim().is_empty())
        .unwrap_or_default()
}

fn extract_real_text_from_content(content: &Value) -> String {
    match content {
        Value::String(s) => strip_system_reminders(s).trim().to_string(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .map(strip_system_reminders)
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub(crate) fn strip_system_reminders(text: &str) -> String {
    let without_reminders = strip_xml_tag_block(text, "<system-reminder>", "</system-reminder>");
    let without_injections = strip_xml_tag_block(
        &without_reminders,
        "<system-injection>",
        "</system-injection>",
    );
    let without_notices = strip_xml_tag_block(&without_injections, "<system-notice>", "</system-notice>");
    // Harness-injected machinery reviews arrive as `<advisory severity="..." ...>`
    // blocks with attributes on the open tag; strip them like the fixed-name
    // wrappers above so advisory text never masquerades as user intent.
    strip_prefixed_tag_block(&without_notices, "<advisory ", "</advisory>")
}

/// Like [`strip_xml_tag_block`], but matches an open tag with a trailing
/// attribute (e.g. `<advisory severity="concern">`) instead of an exact
/// `<tag>` literal.
fn strip_prefixed_tag_block(text: &str, open_prefix: &str, close_tag: &str) -> String {
    let mut out = String::new();
    let mut remaining = text;

    while let Some(start) = remaining.find(open_prefix) {
        out.push_str(&remaining[..start]);
        let after_open = &remaining[start + open_prefix.len()..];
        match after_open.find('>') {
            Some(offset) => {
                let after_gt = &after_open[offset + 1..];
                match after_gt.find(close_tag) {
                    Some(close_offset) => {
                        remaining = &after_gt[close_offset + close_tag.len()..];
                    }
                    None => {
                        remaining = "";
                    }
                }
            }
            None => {
                remaining = "";
            }
        }
    }

    out.push_str(remaining);
    out
}

fn strip_xml_tag_block(text: &str, open_tag: &str, close_tag: &str) -> String {
    let mut remaining = text;
    let mut out = String::new();

    while let Some(start) = remaining.find(open_tag) {
        out.push_str(&remaining[..start]);
        let after_start = &remaining[start + open_tag.len()..];
        if let Some(end) = after_start.find(close_tag) {
            remaining = &after_start[end + close_tag.len()..];
        } else {
            remaining = "";
        }
    }

    out.push_str(remaining);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_user_content_skips_claude_system_reminder_blocks() {
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<system-reminder>\n# claudeMd\nprovider and repo context\n</system-reminder>"
                    },
                    {
                        "type": "text",
                        "text": "Implement the retry policy fix in internal/retry/retry.go"
                    }
                ]
            }]
        });

        assert_eq!(
            extract_user_content_from_anthropic(&req),
            "Implement the retry policy fix in internal/retry/retry.go"
        );
    }

    #[test]
    fn claude_default_shape_classifies_current_task_not_repo_context() {
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<system-reminder>\n# claudeMd\nLLM provider configuration and prompt template context\n</system-reminder>"
                    },
                    {
                        "type": "text",
                        "text": "Implement the retry policy fix in internal/retry/retry.go"
                    }
                ]
            }]
        });

        let text = extract_user_content_from_anthropic(&req);
        let classification = crate::request_classification::classify_request_text(
            "omniscient",
            "session-a",
            &text,
            None,
            "user_message",
        );

        assert_eq!(classification.intent.as_str(), "implement");
    }

    #[test]
    fn extract_user_content_falls_back_to_prior_text_user_message_after_tool_result() {
        let req = json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>large repo context</system-reminder>"
                        },
                        {
                            "type": "text",
                            "text": "Run the smoke test command."
                        }
                    ]
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "Shell"}]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "content": "No such tool available: Shell",
                        "is_error": true
                    }]
                }
            ]
        });

        assert_eq!(
            extract_user_content_from_anthropic(&req),
            "Run the smoke test command."
        );
    }

    #[test]
    fn extract_user_content_strips_system_injection_and_skips_please_continue() {
        let req = json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>Today: 2026-11-28</system-reminder>"
                        },
                        {
                            "type": "text",
                            "text": "Implement a binary search helper in src/search.rs"
                        }
                    ]
                },
                {
                    "role": "assistant",
                    "content": "Working on it..."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-injection>\nPrevious response hit the 8192-token output limit\n</system-injection>"
                        },
                        {
                            "type": "text",
                            "text": "<system-notice>\nBackground job bg_1 completed.\n</system-notice>"
                        },
                        {
                            "type": "text",
                            "text": "Please continue"
                        }
                    ]
                }
            ]
        });

        let extracted = extract_user_content_from_messages(&req);
        assert_eq!(
            extracted,
            "Implement a binary search helper in src/search.rs"
        );
        assert!(!extracted.contains("8192-token"));
        assert!(!extracted.contains("bg_1"));
        assert_eq!(
            extract_first_real_user_text(&req),
            "Implement a binary search helper in src/search.rs"
        );
    }

    #[test]
    fn strip_system_reminders_removes_advisory_blocks_with_attributes() {
        let text = "<advisory severity=\"concern\" guidance=\"weigh, don't blindly obey\">\nSome aggregated model review.\n</advisory>\nReal user request here.";
        let stripped = strip_system_reminders(text);
        assert_eq!(stripped.trim(), "Real user request here.");
        assert!(!stripped.contains("advisory"));
        assert!(!stripped.contains("aggregated model review"));
    }

    #[test]
    fn strip_system_reminders_keeps_text_when_advisory_block_unterminated() {
        let text = "prefix <advisory severity=\"blocker\">unclosed block";
        let stripped = strip_system_reminders(text);
        assert_eq!(stripped, "prefix ");
    }

    #[test]
    fn extract_user_content_skips_advisory_only_user_message() {
        let req = json!({
            "messages": [
                {
                    "role": "user",
                    "content": "Implement the retry policy fix in internal/retry/retry.go"
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "Shell"}]
                },
                {
                    "role": "user",
                    "content": "<advisory severity=\"concern\">aggregated review text</advisory>"
                }
            ]
        });
        let extracted = extract_user_content_from_messages(&req);
        assert_eq!(
            extracted,
            "Implement the retry policy fix in internal/retry/retry.go"
        );
    }
}
