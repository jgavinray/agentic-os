//! Failure-lesson composition.
//!
//! Builds a deterministic, bounded text blob that can be persisted as a
//! `trajectory_lesson` event so semantic recall surfaces it on the next
//! similar request.

pub const TRAJECTORY_LESSON_VERSION: &str = "trajectory-lesson-v1";

const MAX_TOTAL_CHARS: usize = 600;
const MAX_REQUEST_CHARS: usize = 300;

/// Fixed template fragments and their character counts.
const PREFIX: &str = "Previous attempt failed: ";
const REQUEST_PREFIX: &str = ". Request was: ";
const TARGETS_PREFIX: &str = ". Files touched: ";
const FINAL_SENTENCE: &str =
    ". Avoid repeating the same approach; make the first edit early and validate.";

/// Compose a failure-lesson string following the exact content rule:
///
/// ```text
/// Previous attempt failed: <reasons joined ', '>. Request was: <first 300 chars
/// of original request>. Files touched: <targets or 'none'>. Avoid repeating
/// the same approach; make the first edit early and validate.
/// ```
///
/// Variable fields (reasons, request, targets) are truncated on character
/// boundaries so the final sentence is always preserved and total output
/// stays ≤ 600 characters.
pub fn compose_failure_lesson(
    reasons: &[&str],
    original_request: &str,
    edit_targets: &[String],
) -> String {
    let reasons_str = reasons.join(", ");
    let truncated_request: String = original_request.chars().take(MAX_REQUEST_CHARS).collect();
    let targets_str = if edit_targets.is_empty() {
        "none".to_string()
    } else {
        edit_targets.join(", ")
    };

    // Budget available for the three variable fields.
    let fixed_len =
        PREFIX.len() + REQUEST_PREFIX.len() + TARGETS_PREFIX.len() + FINAL_SENTENCE.len();
    let budget = MAX_TOTAL_CHARS.saturating_sub(fixed_len);

    // Truncate request to its own cap first.
    let request_len = truncated_request.chars().count();

    // Remaining budget for reasons + targets after the request.
    let remaining = budget.saturating_sub(request_len);

    // Truncate reasons, then targets, to fit within the remaining budget.
    let reasons_len = reasons_str.chars().count();
    let targets_len = targets_str.chars().count();
    let total_var = reasons_len + targets_len;

    let (reasons_str, targets_str) = if total_var <= remaining {
        (reasons_str, targets_str)
    } else {
        // Proportionally allocate the remaining budget, guaranteeing each
        // field gets at least 1 character so the template stays well-formed.
        let reasons_budget = if remaining <= 2 {
            1
        } else {
            let r = remaining * reasons_len / total_var;
            r.max(1).min(remaining - 1)
        };
        let targets_budget = remaining - reasons_budget;

        let truncated_reasons: String = reasons_str.chars().take(reasons_budget).collect();
        let truncated_targets: String = targets_str.chars().take(targets_budget).collect();
        (truncated_reasons, truncated_targets)
    };

    format!(
        "{PREFIX}{reasons_str}{REQUEST_PREFIX}{truncated_request}{TARGETS_PREFIX}{targets_str}{FINAL_SENTENCE}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_render_joined() {
        let lesson = compose_failure_lesson(
            &["reason-a", "reason-b"],
            "short request",
            &["file1.rs".to_string()],
        );
        assert!(lesson.contains("reason-a, reason-b"));
    }

    #[test]
    fn long_request_truncated_to_300_chars() {
        let long = "x".repeat(500);
        let lesson = compose_failure_lesson(&["timeout"], &long, &[]);
        // The request portion in the lesson should be exactly 300 x's
        assert!(lesson.contains("Request was: "));
        let after_prefix = lesson.split("Request was: ").nth(1).unwrap();
        // Extract just the request text (up to the next ". Files touched:")
        let request_part = after_prefix.split(". Files touched:").next().unwrap();
        assert_eq!(request_part.chars().count(), 300);
    }

    #[test]
    fn empty_targets_render_none() {
        let lesson = compose_failure_lesson(&["error"], "a request", &[]);
        assert!(lesson.contains("Files touched: none"));
    }

    #[test]
    fn total_length_at_most_600() {
        // Build a case that would exceed 600 chars without truncation
        let reasons: Vec<String> = (0..20).map(|i| format!("reason-{i}")).collect();
        let reason_refs: Vec<&str> = reasons.iter().map(|s| s.as_str()).collect();
        let request = "r".repeat(400);
        let targets: Vec<String> = (0..10).map(|i| format!("file{i}.rs")).collect();

        let lesson = compose_failure_lesson(&reason_refs, &request, &targets);
        assert!(
            lesson.chars().count() <= 600,
            "lesson length {} exceeds 600",
            lesson.chars().count()
        );
    }

    #[test]
    fn final_sentence_preserved_under_long_reasons_and_targets() {
        // Even when reasons and targets are very long, the final instruction
        // sentence must always appear intact.
        let reasons: Vec<String> = (0..50).map(|i| format!("reason-{i}")).collect();
        let reason_refs: Vec<&str> = reasons.iter().map(|s| s.as_str()).collect();
        let request = "r".repeat(300);
        let targets: Vec<String> = (0..30).map(|i| format!("target-file-{i}.rs")).collect();

        let lesson = compose_failure_lesson(&reason_refs, &request, &targets);
        assert!(
            lesson.chars().count() <= 600,
            "lesson length {} exceeds 600",
            lesson.chars().count()
        );
        assert!(
            lesson.ends_with(FINAL_SENTENCE),
            "final sentence missing; lesson ends with: {}",
            &lesson[lesson.len().saturating_sub(40)..]
        );
    }

    #[test]
    fn multibyte_request_truncation_is_char_safe() {
        // Build a request with multibyte characters (emoji + CJK) that
        // exceeds 300 chars. Truncation must happen on char boundaries and
        // the request segment must not exceed 300 chars.
        let multi: String = "🦀αβγδ".repeat(100); // 5 chars × 100 = 500 chars
        let lesson = compose_failure_lesson(&["timeout"], &multi, &[]);

        // Extract the request segment
        let after_prefix = lesson.split("Request was: ").nth(1).unwrap();
        let request_part = after_prefix.split(". Files touched:").next().unwrap();

        assert!(
            request_part.chars().count() <= MAX_REQUEST_CHARS,
            "request segment has {} chars, exceeds {}",
            request_part.chars().count(),
            MAX_REQUEST_CHARS
        );

        // Verify the segment is valid UTF-8 (it always is for String, but
        // confirm no partial code points leaked from byte-level truncation).
        let _ = std::str::from_utf8(request_part.as_bytes()).unwrap();

        // The final sentence must still be present.
        assert!(
            lesson.ends_with(FINAL_SENTENCE),
            "final sentence missing in multibyte case"
        );
    }
}
