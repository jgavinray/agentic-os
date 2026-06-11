//! Deterministic retry-brief composition.
//!
//! Given captured trajectory data, produces a markdown brief the operator
//! can paste into a stronger-model run so the retry does not re-pay the
//! failed exploration.

/// Inputs collected from the trajectory's captured data.
pub struct RetryBriefInputs {
    pub original_request: String,
    pub verdict: String,
    pub reasons: Vec<String>,
    pub edit_targets: Vec<String>,
    pub turns_used: usize,
}

/// Compose the retry brief markdown from the provided inputs.
///
/// Output follows the skeleton defined in SOW-04 Task 1.
pub fn compose_retry_brief(inputs: &RetryBriefInputs) -> String {
    let files_edited = if inputs.edit_targets.is_empty() {
        "none".to_string()
    } else {
        inputs.edit_targets.join(", ")
    };

    let reasons_str = inputs.reasons.join(", ");

    format!(
        "# Retry Brief\n\n\
         ## Original request\n\
         {original_request}\n\n\
         ## Previous attempt\n\
         - Verdict: {verdict} ({reasons_str})\n\
         - Turns used: {turns}\n\
         - Files already edited: {files_edited}\n\n\
         ## Instructions for this attempt\n\
         - Do not repeat discovery; the request above contains the full task.\n\
         - Address the failure reasons listed before declaring success.\n\
         - Validate with the narrowest command that covers your changes.\n",
        original_request = inputs.original_request,
        verdict = inputs.verdict,
        reasons_str = reasons_str,
        turns = inputs.turns_used,
        files_edited = files_edited,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_with_no_edits_brief() {
        let inputs = RetryBriefInputs {
            original_request: "Add error handling to the login endpoint".to_string(),
            verdict: "failed".to_string(),
            reasons: vec![
                "validation_timeout".to_string(),
                "discovery_loop".to_string(),
            ],
            edit_targets: vec![],
            turns_used: 12,
        };

        let brief = compose_retry_brief(&inputs);

        // Assert section headers appear
        assert!(brief.contains("# Retry Brief"));
        assert!(brief.contains("## Original request"));
        assert!(brief.contains("## Previous attempt"));
        assert!(brief.contains("## Instructions for this attempt"));

        // Assert reasons appear
        assert!(brief.contains("validation_timeout"));
        assert!(brief.contains("discovery_loop"));

        // Assert verdict and turns
        assert!(brief.contains("- Verdict: failed (validation_timeout, discovery_loop)"));
        assert!(brief.contains("- Turns used: 12"));

        // Assert no edits
        assert!(brief.contains("- Files already edited: none"));

        // Assert original request appears
        assert!(brief.contains("Add error handling to the login endpoint"));

        // Assert instruction lines
        assert!(
            brief.contains("- Do not repeat discovery; the request above contains the full task.")
        );
        assert!(brief.contains("- Address the failure reasons listed before declaring success."));
        assert!(brief.contains("- Validate with the narrowest command that covers your changes."));
    }

    #[test]
    fn failed_with_edits_brief() {
        let inputs = RetryBriefInputs {
            original_request: "Refactor the payment module".to_string(),
            verdict: "failed".to_string(),
            reasons: vec!["test_failure".to_string()],
            edit_targets: vec![
                "src/payment/mod.rs".to_string(),
                "src/payment/processor.rs".to_string(),
            ],
            turns_used: 8,
        };

        let brief = compose_retry_brief(&inputs);

        // Assert section headers appear
        assert!(brief.contains("# Retry Brief"));
        assert!(brief.contains("## Original request"));
        assert!(brief.contains("## Previous attempt"));
        assert!(brief.contains("## Instructions for this attempt"));

        // Assert reasons appear
        assert!(brief.contains("test_failure"));

        // Assert verdict and turns
        assert!(brief.contains("- Verdict: failed (test_failure)"));
        assert!(brief.contains("- Turns used: 8"));

        // Assert edit targets appear
        assert!(
            brief.contains("- Files already edited: src/payment/mod.rs, src/payment/processor.rs")
        );

        // Assert original request appears
        assert!(brief.contains("Refactor the payment module"));
    }
}
