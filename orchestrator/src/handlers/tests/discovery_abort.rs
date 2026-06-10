use serde_json::json;

use crate::proxy_support::merge_request_metadata;

// ---------------------------------------------------------------------------
// The ordering invariant is enforced by the persist_then_check_abort helper
// in handlers/trajectory.rs. The unit tests in that module use a recording
// callback to verify "persist" is called before "abort_check".
//
// The tests below verify the upstream conditions that trigger the abort
// path in both handlers, ensuring the metadata assembled by the handler
// matches what the helper receives.
// ---------------------------------------------------------------------------

/// Verify that the discovery gate produces Abort-stage metadata at the
/// threshold used by both handlers. This is the input that flows into
/// persist_then_check_abort.
#[test]
fn discovery_gate_metadata_triggers_abort_at_threshold() {
    let evidence = crate::tool_mediation::TrajectoryToolEvidence {
        exploration_turns: 8,
        ..Default::default()
    };

    let mut classification = crate::request_classification::RequestClassification::deterministic(
        "event-impl".to_string(),
        "agentic-os".to_string(),
        "session-test".to_string(),
        chrono::Utc::now(),
    );
    classification.intent = crate::request_classification::RequestIntent::Implement;
    classification.artifact_type = crate::request_classification::RequestArtifactType::Code;
    let policy = crate::orchestration_policy::derive_orchestration_policy(
        &classification,
        "implement feature",
        false,
    );

    let discovery_gate = crate::tool_mediation::evaluate_discovery_gate(&evidence, &policy);
    let dg_meta = discovery_gate
        .metadata
        .expect("discovery gate should produce metadata");

    assert_eq!(
        dg_meta["discovery_gate"]["stage"], "abort",
        "abort stage must be set in discovery_gate metadata"
    );
    assert_eq!(
        dg_meta["discovery_gate"]["exploration_turns"], 8,
        "exploration_turns must be recorded for persistence"
    );
}

/// Verify the discovery_gate_stage function returns Abort at the threshold,
/// confirming the handler's early-return condition fires.
#[test]
fn discovery_gate_stage_returns_abort_at_threshold() {
    let evidence = crate::tool_mediation::TrajectoryToolEvidence {
        exploration_turns: 8,
        ..Default::default()
    };
    let mut classification = crate::request_classification::RequestClassification::deterministic(
        "event-impl".to_string(),
        "agentic-os".to_string(),
        "session-test".to_string(),
        chrono::Utc::now(),
    );
    classification.intent = crate::request_classification::RequestIntent::Implement;
    classification.artifact_type = crate::request_classification::RequestArtifactType::Code;
    let policy = crate::orchestration_policy::derive_orchestration_policy(
        &classification,
        "implement feature",
        false,
    );

    let stage = crate::tool_mediation::discovery_gate_stage(&evidence, &policy);
    assert_eq!(stage, crate::tool_mediation::DiscoveryGateStage::Abort);
}

/// Verify that once edits are observed, the abort stage is suppressed
/// even at high turn counts — the handler should not abort.
#[test]
fn discovery_abort_does_not_fire_after_edits_observed() {
    let evidence = crate::tool_mediation::TrajectoryToolEvidence {
        exploration_turns: 10,
        edits_observed: true,
        ..Default::default()
    };
    let mut classification = crate::request_classification::RequestClassification::deterministic(
        "event-impl".to_string(),
        "agentic-os".to_string(),
        "session-test".to_string(),
        chrono::Utc::now(),
    );
    classification.intent = crate::request_classification::RequestIntent::Implement;
    classification.artifact_type = crate::request_classification::RequestArtifactType::Code;
    let policy = crate::orchestration_policy::derive_orchestration_policy(
        &classification,
        "implement feature",
        false,
    );

    let stage = crate::tool_mediation::discovery_gate_stage(&evidence, &policy);
    assert_eq!(stage, crate::tool_mediation::DiscoveryGateStage::Silent);

    let gate = crate::tool_mediation::evaluate_discovery_gate(&evidence, &policy);
    let meta = gate.metadata.expect("metadata");
    assert_eq!(meta["discovery_gate"]["stage"], "silent");
}

/// Verify that the merged request_metadata produced by the handler carries
/// the abort stage so it is persisted by begin_and_persist_request inside
/// persist_then_check_abort. This tests the metadata assembly path, not
/// the ordering — the ordering is tested in handlers/trajectory.rs.
#[test]
fn abort_metadata_is_merged_into_request_metadata() {
    let evidence = crate::tool_mediation::TrajectoryToolEvidence {
        exploration_turns: 8,
        ..Default::default()
    };

    let mut classification = crate::request_classification::RequestClassification::deterministic(
        "event-impl".to_string(),
        "agentic-os".to_string(),
        "session-test".to_string(),
        chrono::Utc::now(),
    );
    classification.intent = crate::request_classification::RequestIntent::Implement;
    classification.artifact_type = crate::request_classification::RequestArtifactType::Code;
    let policy = crate::orchestration_policy::derive_orchestration_policy(
        &classification,
        "implement feature",
        false,
    );

    let discovery_gate = crate::tool_mediation::evaluate_discovery_gate(&evidence, &policy);
    let discovery_gate_metadata = discovery_gate.metadata;

    let request_metadata = merge_request_metadata([
        Some(json!({"tool_mediation": {"allowed_tools": ["FileEdit"]}})),
        Some(json!({"policy_envelope": {"guidance_injected": false}})),
        discovery_gate_metadata,
        None,
        None,
        None,
        None,
        Some(json!({"baseline_arm": "control"})),
    ]);

    let merged = request_metadata.expect("request_metadata should be Some");
    assert_eq!(
        merged["discovery_gate"]["stage"], "abort",
        "merged request_metadata must carry discovery_gate.stage=abort"
    );
    assert_eq!(merged["discovery_gate"]["exploration_turns"], 8);
    assert!(merged.get("tool_mediation").is_some());
    assert!(merged.get("policy_envelope").is_some());
    assert!(merged.get("baseline_arm").is_some());
}
