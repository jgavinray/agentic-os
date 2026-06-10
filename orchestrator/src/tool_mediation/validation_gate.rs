//! Validation gate: turn the policy's validation expectation into an active
//! mid-trajectory signal.
//!
//! The policy can say `targeted_tests`, but a small model frequently edits
//! files and then declares success without ever validating. This gate scans
//! the trajectory evidence on every request: once edits are observed without
//! any validation command, it injects a deterministic reminder and records a
//! `validation_gate` metadata entry. The metadata is copied onto the model
//! response event, where harness feedback can flag a final answer that closed
//! the trajectory with the gap still open (`completion_without_validation`).

use serde_json::{json, Value};

use crate::orchestration_policy::{EditPolicy, OrchestrationPolicy, ValidationPolicy};
use crate::tool_mediation::broadening::TrajectoryToolEvidence;

pub const VALIDATION_GATE_VERSION: &str = "validation-gate-v1";
pub const DISCOVERY_GATE_VERSION: &str = "discovery-gate-v2";
/// Tool-calling turns without a single edit before the discovery gate fires.
pub const DISCOVERY_TURN_THRESHOLD: usize = 4;
/// Turns at which the discovery gate narrows the tool menu to edit + validation only.
pub const DISCOVERY_RESTRICT_THRESHOLD: usize = 6;
/// Turns at which the discovery gate aborts the trajectory entirely.
pub const DISCOVERY_ABORT_THRESHOLD: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryGateStage {
    Silent,
    Nudge,
    Restrict,
    Abort,
}

impl DiscoveryGateStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            DiscoveryGateStage::Silent => "silent",
            DiscoveryGateStage::Nudge => "nudge",
            DiscoveryGateStage::Restrict => "restrict",
            DiscoveryGateStage::Abort => "abort",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ValidationGateOutcome {
    /// Guidance to inject when edits happened but validation has not.
    pub nudge: Option<String>,
    /// `validation_gate` metadata, present whenever the policy requires
    /// validation, so response events always carry the gate state.
    pub metadata: Option<Value>,
}

pub fn evaluate_validation_gate(
    evidence: &TrajectoryToolEvidence,
    policy: &OrchestrationPolicy,
) -> ValidationGateOutcome {
    if !matches!(
        policy.validation_policy,
        ValidationPolicy::Build | ValidationPolicy::TargetedTests | ValidationPolicy::FullTests
    ) {
        return ValidationGateOutcome {
            nudge: None,
            metadata: None,
        };
    }

    let gap = evidence.edits_observed && !evidence.validation_observed;
    let nudge = gap.then(|| {
        format!(
            "== Validation Gate ==\nYou have modified files in this session but have not run \
             validation yet. Required validation: {}. Run the narrowest build/test command that \
             covers your changes and show its output before declaring the task complete.",
            policy.validation_policy.as_str()
        )
    });

    let metadata = Some(json!({
        "validation_gate": {
            "version": VALIDATION_GATE_VERSION,
            "required": policy.validation_policy.as_str(),
            "edits_observed": evidence.edits_observed,
            "validation_observed": evidence.validation_observed,
            "nudge_injected": nudge.is_some(),
        }
    }));

    ValidationGateOutcome { nudge, metadata }
}

/// Check if the policy allows any file editing.
fn edit_capable(policy: &OrchestrationPolicy) -> bool {
    matches!(
        policy.edit_policy,
        EditPolicy::ScopedEdit
            | EditPolicy::SingleFileEdit
            | EditPolicy::ExplicitFileOnly
            | EditPolicy::MultiFileEdit
    )
}

/// Determine the current discovery gate stage from evidence and policy.
///
/// Returns `Silent` when the policy is not edit-capable or edits have already
/// been observed, regardless of turn count. Otherwise maps the exploration
/// turn count to the escalation ladder:
///   < 4 → Silent
///   4–5 → Nudge
///   6–7 → Restrict
///   ≥ 8 → Abort
pub fn discovery_gate_stage(
    evidence: &TrajectoryToolEvidence,
    policy: &OrchestrationPolicy,
) -> DiscoveryGateStage {
    if !edit_capable(policy) || evidence.edits_observed {
        return DiscoveryGateStage::Silent;
    }

    let turns = evidence.exploration_turns;
    if turns >= DISCOVERY_ABORT_THRESHOLD {
        DiscoveryGateStage::Abort
    } else if turns >= DISCOVERY_RESTRICT_THRESHOLD {
        DiscoveryGateStage::Restrict
    } else if turns >= DISCOVERY_TURN_THRESHOLD {
        DiscoveryGateStage::Nudge
    } else {
        DiscoveryGateStage::Silent
    }
}

/// Fire when an edit-capable trajectory keeps exploring instead of working.
///
/// This is the read-loop counterpart of the validation gate: small models on
/// implementation tasks routinely spend every turn gathering facts and never
/// make the first edit. Once the trajectory has spent `DISCOVERY_TURN_THRESHOLD`
/// tool-calling turns without an edit, inject the instruction operators were
/// typing by hand ("no discovery phase; you already have enough facts").
///
/// The escalation ladder adds two stages beyond the original nudge:
///   4–5 turns → Nudge (original text)
///   6–7 turns → Restrict (read tools withdrawn)
///   ≥ 8 turns  → Abort (handler refuses the request)
pub fn evaluate_discovery_gate(
    evidence: &TrajectoryToolEvidence,
    policy: &OrchestrationPolicy,
) -> ValidationGateOutcome {
    let stage = discovery_gate_stage(evidence, policy);

    let nudge = match stage {
        DiscoveryGateStage::Silent => None,
        DiscoveryGateStage::Nudge => Some(format!(
            "== Discovery Gate ==\nYou have spent {} turns gathering facts without making a \
             single edit. Stop discovery now — you already have enough information. Make the \
             first edit the request requires, then validate it. Do not read or list anything \
             else before editing.",
            evidence.exploration_turns
        )),
        DiscoveryGateStage::Restrict => Some(format!(
            "== Discovery Gate ==\nRead access has been withdrawn after {} turns without an \
             edit. Your remaining tools can only edit files and run validation. Make the edit \
             now.",
            evidence.exploration_turns
        )),
        DiscoveryGateStage::Abort => None,
    };

    let metadata = Some(json!({
        "discovery_gate": {
            "version": DISCOVERY_GATE_VERSION,
            "stage": stage.as_str(),
            "exploration_turns": evidence.exploration_turns,
            "nudge_injected": nudge.is_some(),
        }
    }));

    ValidationGateOutcome { nudge, metadata }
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
            format!("event-gate-{}", intent.as_str()),
            "agentic-os".to_string(),
            "session-gate".to_string(),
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
    fn edits_without_validation_produce_nudge_and_gap_metadata() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: false,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_validation_gate(&evidence, &policy);

        let nudge = outcome.nudge.expect("nudge");
        assert!(nudge.contains("have not run validation"));
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["validation_gate"]["edits_observed"], true);
        assert_eq!(metadata["validation_gate"]["validation_observed"], false);
        assert_eq!(metadata["validation_gate"]["nudge_injected"], true);
    }

    #[test]
    fn validated_trajectory_has_metadata_but_no_nudge() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: true,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_validation_gate(&evidence, &policy);

        assert!(outcome.nudge.is_none());
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["validation_gate"]["validation_observed"], true);
    }

    #[test]
    fn read_only_policies_skip_the_gate_entirely() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            validation_observed: false,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Explain, RequestArtifactType::PlainText);

        let outcome = evaluate_validation_gate(&evidence, &policy);

        assert!(outcome.nudge.is_none());
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn no_edits_yet_means_no_nudge() {
        let evidence = TrajectoryToolEvidence::default();
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_validation_gate(&evidence, &policy);

        assert!(outcome.nudge.is_none());
        assert_eq!(
            outcome.metadata.expect("metadata")["validation_gate"]["nudge_injected"],
            false
        );
    }

    #[test]
    fn discovery_gate_fires_after_threshold_read_only_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: DISCOVERY_TURN_THRESHOLD,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_discovery_gate(&evidence, &policy);

        let nudge = outcome.nudge.expect("nudge");
        assert!(nudge.contains("Stop discovery now"), "got: {nudge}");
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["nudge_injected"], true);
        assert_eq!(metadata["discovery_gate"]["stage"], "nudge");
    }

    #[test]
    fn discovery_gate_silent_below_threshold_and_after_first_edit() {
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let early = TrajectoryToolEvidence {
            exploration_turns: DISCOVERY_TURN_THRESHOLD - 1,
            ..Default::default()
        };
        let outcome = evaluate_discovery_gate(&early, &policy);
        assert!(outcome.nudge.is_none());
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "silent");

        let editing = TrajectoryToolEvidence {
            edits_observed: true,
            exploration_turns: DISCOVERY_TURN_THRESHOLD + 3,
            ..Default::default()
        };
        let outcome = evaluate_discovery_gate(&editing, &policy);
        assert!(outcome.nudge.is_none());
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "silent");
    }

    #[test]
    fn discovery_gate_skips_read_only_policies() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: DISCOVERY_TURN_THRESHOLD + 5,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Explain, RequestArtifactType::PlainText);

        let outcome = evaluate_discovery_gate(&evidence, &policy);

        assert!(
            outcome.nudge.is_none(),
            "reading forever is fine on a read-only task"
        );
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "silent");
    }

    // ── Stage boundary tests ──

    #[test]
    fn stage_silent_at_3_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 3,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Silent
        );
    }

    #[test]
    fn stage_nudge_at_4_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 4,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Nudge
        );
    }

    #[test]
    fn stage_nudge_at_5_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 5,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Nudge
        );
    }

    #[test]
    fn stage_restrict_at_6_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 6,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Restrict
        );
    }

    #[test]
    fn stage_restrict_at_7_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 7,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Restrict
        );
    }

    #[test]
    fn stage_abort_at_8_turns() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 8,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Abort
        );
    }

    #[test]
    fn stage_abort_at_9_and_beyond() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 9,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Abort
        );
    }

    #[test]
    fn stage_silent_when_edits_observed_even_at_10_turns() {
        let evidence = TrajectoryToolEvidence {
            edits_observed: true,
            exploration_turns: 10,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        assert_eq!(
            discovery_gate_stage(&evidence, &policy),
            DiscoveryGateStage::Silent
        );
    }

    #[test]
    fn restrict_nudge_withdrawn_text() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 6,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_discovery_gate(&evidence, &policy);
        let nudge = outcome.nudge.expect("restrict stage should have a nudge");
        assert!(
            nudge.contains("Read access has been withdrawn"),
            "got: {nudge}"
        );
        assert!(
            nudge.contains("edit files and run validation"),
            "got: {nudge}"
        );
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "restrict");
    }

    #[test]
    fn abort_stage_has_no_nudge_but_metadata() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 8,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_discovery_gate(&evidence, &policy);
        assert!(outcome.nudge.is_none(), "abort should not nudge");
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "abort");
        assert_eq!(metadata["discovery_gate"]["nudge_injected"], false);
    }

    #[test]
    fn abort_metadata_includes_exploration_turns_for_persistence() {
        // The abort metadata must carry exploration_turns so the persisted
        // request event records how many turns the trajectory spent in
        // discovery before being aborted. This is the data the handler
        // merges into request_metadata before calling
        // begin_and_persist_request().
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 10,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_discovery_gate(&evidence, &policy);
        assert!(outcome.nudge.is_none(), "abort should not nudge");
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["stage"], "abort");
        assert_eq!(metadata["discovery_gate"]["exploration_turns"], 10);
        assert_eq!(
            metadata["discovery_gate"]["version"],
            DISCOVERY_GATE_VERSION
        );
    }

    #[test]
    fn metadata_version_is_v2() {
        let evidence = TrajectoryToolEvidence {
            exploration_turns: 4,
            ..Default::default()
        };
        let policy = policy_for(RequestIntent::Implement, RequestArtifactType::Code);

        let outcome = evaluate_discovery_gate(&evidence, &policy);
        let metadata = outcome.metadata.expect("metadata");
        assert_eq!(metadata["discovery_gate"]["version"], "discovery-gate-v2");
    }
}
