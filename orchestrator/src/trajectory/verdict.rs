//! Deterministic trajectory verdicts.
//!
//! Every trajectory that ends receives a stored verdict: `succeeded`, `failed`,
//! or `indeterminate`, with machine-readable reasons. v1 is fully deterministic
//! - no LLM judge.

use crate::orchestration_policy::{EditPolicy, OrchestrationPolicy};
use crate::tool_mediation::TrajectoryToolEvidence;

pub const TRAJECTORY_VERDICT_VERSION: &str = "trajectory-verdict-v1";

/// Deterministic verdict for a completed trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryVerdict {
    Succeeded,
    Failed,
    Indeterminate,
}

impl TrajectoryVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Indeterminate => "indeterminate",
        }
    }
}

/// Result of applying the deterministic verdict rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerdictOutcome {
    pub verdict: TrajectoryVerdict,
    pub reasons: Vec<&'static str>,
    pub recommended_followup: Option<&'static str>,
}

/// Check if the policy allows any file editing.
///
/// Matches the same set of edit-capable policies used by the discovery gate
/// in `validation_gate.rs`.
fn edit_capable(policy: &OrchestrationPolicy) -> bool {
    matches!(
        policy.edit_policy,
        EditPolicy::ScopedEdit
            | EditPolicy::SingleFileEdit
            | EditPolicy::ExplicitFileOnly
            | EditPolicy::MultiFileEdit
    )
}

/// Apply the deterministic verdict rules in order (first match wins).
///
/// Rules:
/// 1. Policy not edit-capable  ->  `indeterminate`, reason `read_only_policy`
/// 2. Edits + validation observed  ->  `succeeded`, reason `edited_and_validated`
/// 3. Edits without validation  ->  `indeterminate`, reason `completion_without_validation`
/// 4. No edits on edit-capable policy  ->  `failed`, reason `no_edits`, followup `escalate_strong`
pub fn deterministic_verdict(
    evidence: &TrajectoryToolEvidence,
    policy: &OrchestrationPolicy,
) -> VerdictOutcome {
    // Rule 1: policy not edit-capable
    if !edit_capable(policy) {
        return VerdictOutcome {
            verdict: TrajectoryVerdict::Indeterminate,
            reasons: vec!["read_only_policy"],
            recommended_followup: None,
        };
    }

    // Rule 2: edits + validation observed
    if evidence.edits_observed && evidence.validation_observed {
        return VerdictOutcome {
            verdict: TrajectoryVerdict::Succeeded,
            reasons: vec!["edited_and_validated"],
            recommended_followup: None,
        };
    }

    // Rule 3: edits without validation
    if evidence.edits_observed && !evidence.validation_observed {
        return VerdictOutcome {
            verdict: TrajectoryVerdict::Indeterminate,
            reasons: vec!["completion_without_validation"],
            recommended_followup: None,
        };
    }

    // Rule 4: no edits on edit-capable policy
    VerdictOutcome {
        verdict: TrajectoryVerdict::Failed,
        reasons: vec!["no_edits"],
        recommended_followup: Some("escalate_strong"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_classification::{
        RequestArtifactType, RequestClassification, RequestIntent,
    };

    fn policy_for(
        intent: RequestIntent,
        artifact_type: RequestArtifactType,
    ) -> OrchestrationPolicy {
        let mut classification = RequestClassification::deterministic(
            format!("event-verdict-{}", intent.as_str()),
            "agentic-os".to_string(),
            "session-verdict".to_string(),
            chrono::Utc::now(),
        );
        classification.intent = intent;
        classification.artifact_type = artifact_type;
        crate::orchestration_policy::derive_orchestration_policy(
            &classification,
            "representative request",
            false,
        )
    }

    #[test]
    fn rule1_read_only_policy_returns_indeterminate() {
        // A read-only policy (Explain intent) should produce indeterminate
        // regardless of evidence.
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: true,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Explain, RequestArtifactType::PlainText);

        let outcome = deterministic_verdict(&evidence, &policy);

        assert_eq!(outcome.verdict, TrajectoryVerdict::Indeterminate);
        assert_eq!(outcome.reasons, vec!["read_only_policy"]);
        assert_eq!(outcome.recommended_followup, None);
    }

    #[test]
    fn rule2_edits_and_validation_returns_succeeded() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: true,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = deterministic_verdict(&evidence, &policy);

        assert_eq!(outcome.verdict, TrajectoryVerdict::Succeeded);
        assert_eq!(outcome.reasons, vec!["edited_and_validated"]);
        assert_eq!(outcome.recommended_followup, None);
    }

    #[test]
    fn rule3_edits_without_validation_returns_indeterminate() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: false,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = deterministic_verdict(&evidence, &policy);

        assert_eq!(outcome.verdict, TrajectoryVerdict::Indeterminate);
        assert_eq!(outcome.reasons, vec!["completion_without_validation"]);
        assert_eq!(outcome.recommended_followup, None);
    }

    #[test]
    fn rule4_no_edits_returns_failed_with_escalate_strong() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: false,
            validation_observed: false,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = deterministic_verdict(&evidence, &policy);

        assert_eq!(outcome.verdict, TrajectoryVerdict::Failed);
        assert_eq!(outcome.reasons, vec!["no_edits"]);
        assert_eq!(outcome.recommended_followup, Some("escalate_strong"));
    }
}
