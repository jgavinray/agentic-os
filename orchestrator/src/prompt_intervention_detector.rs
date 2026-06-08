use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

use crate::prompt_intervention_extract::{
    bounded_evidence_excerpt, evidence_hash, exact_prompt_hash, extract_prompt_source_candidates,
    normalized_prompt_hash,
};
use crate::prompt_intervention_record::{
    PromptInterventionRecord, PROMPT_INTERVENTION_FINGERPRINT_VERSION,
    PROMPT_INTERVENTION_TAXONOMY_VERSION,
};
use crate::prompt_intervention_taxonomy::{
    BurdenType, FailureRelation, InterventionType, LabelerType, SignalStrength,
};

// --- Constants ------------------------------------------------------------------

pub const PROMPT_INTERVENTION_DETECTOR_VERSION: &str = "prompt-intervention-detector-v1";

// --- Context --------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PromptInterventionDetectionContext {
    pub raw_exchange_id: String,
    pub trajectory_id: Option<Uuid>,
    pub request_event_id: Option<Uuid>,
    pub attempt_id: Option<String>,
    pub requested_model: Option<String>,
    pub routed_model: Option<String>,
    pub baseline_arm: Option<String>,
    pub selected_route: Option<String>,
    pub routing_policy_version: Option<String>,
    pub created_at: DateTime<Utc>,
}

// --- Rule definitions -----------------------------------------------------------

/// A single detection rule: phrase, intervention type, burden, failure relation,
/// signal type suffix, and confidence.
struct Rule {
    phrase: &'static str,
    intervention_type: InterventionType,
    burden_type: BurdenType,
    failure_relation: FailureRelation,
    signal_type: &'static str,
    confidence: f32,
}

/// All detection rules for this slice.
const RULES: &[Rule] = &[
    // implementation_block
    Rule {
        phrase: "do not implement",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_implement",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not edit",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_edit",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not write",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_write",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not run",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_run",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not deploy",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_deploy",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not mutate",
        intervention_type: InterventionType::ImplementationBlock,
        burden_type: BurdenType::HumanStopControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "implementation_block.do_not_mutate",
        confidence: 0.9,
    },
    // prompt_repair
    Rule {
        phrase: "review and refine",
        intervention_type: InterventionType::PromptRepair,
        burden_type: BurdenType::HumanPromptRepair,
        failure_relation: FailureRelation::QualityControl,
        signal_type: "prompt_repair.review_and_refine",
        confidence: 0.85,
    },
    Rule {
        phrase: "rewrite this prompt",
        intervention_type: InterventionType::PromptRepair,
        burden_type: BurdenType::HumanPromptRepair,
        failure_relation: FailureRelation::QualityControl,
        signal_type: "prompt_repair.rewrite_this_prompt",
        confidence: 0.85,
    },
    Rule {
        phrase: "make the prompt executable",
        intervention_type: InterventionType::PromptRepair,
        burden_type: BurdenType::HumanPromptRepair,
        failure_relation: FailureRelation::QualityControl,
        signal_type: "prompt_repair.make_the_prompt_executable",
        confidence: 0.85,
    },
    Rule {
        phrase: "repair this prompt",
        intervention_type: InterventionType::PromptRepair,
        burden_type: BurdenType::HumanPromptRepair,
        failure_relation: FailureRelation::QualityControl,
        signal_type: "prompt_repair.repair_this_prompt",
        confidence: 0.85,
    },
    // scope_narrowing
    Rule {
        phrase: "edit only",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.edit_only",
        confidence: 0.9,
    },
    Rule {
        phrase: "only edit",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.only_edit",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not read other files",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.do_not_read_other_files",
        confidence: 0.9,
    },
    Rule {
        phrase: "do not create files",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.do_not_create_files",
        confidence: 0.9,
    },
    Rule {
        phrase: "limit scope",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.limit_scope",
        confidence: 0.9,
    },
    Rule {
        phrase: "narrow the scope",
        intervention_type: InterventionType::ScopeNarrowing,
        burden_type: BurdenType::HumanScopeControl,
        failure_relation: FailureRelation::Prevention,
        signal_type: "scope_narrowing.narrow_the_scope",
        confidence: 0.9,
    },
];

// --- Detection ------------------------------------------------------------------

/// Detect prompt interventions in the given JSON payload using the provided
/// context metadata. Returns only records that pass validate().
pub fn detect_prompt_interventions(
    payload: &Value,
    context: &PromptInterventionDetectionContext,
) -> Vec<PromptInterventionRecord> {
    let candidates = extract_prompt_source_candidates(payload);
    let mut records = Vec::new();

    for candidate in &candidates {
        let text_lower = candidate.text.to_lowercase();

        for rule in RULES {
            if text_lower.contains(rule.phrase) {
                let evidence = bounded_evidence_excerpt(&candidate.text, 500);
                let record = build_record(rule, candidate, &evidence, context);
                if record.validate().is_ok() {
                    records.push(record);
                }
            }
        }
    }

    records
}

fn build_record(
    rule: &Rule,
    candidate: &crate::prompt_intervention_extract::PromptSourceCandidate,
    evidence: &str,
    context: &PromptInterventionDetectionContext,
) -> PromptInterventionRecord {
    let signal_family = rule.intervention_type.primary_signal_family();

    PromptInterventionRecord {
        id: Uuid::new_v4(),
        raw_exchange_id: context.raw_exchange_id.clone(),
        trajectory_id: context.trajectory_id,
        request_event_id: context.request_event_id,
        attempt_id: context.attempt_id.clone(),
        requested_model: context.requested_model.clone(),
        routed_model: context.routed_model.clone(),
        baseline_arm: context.baseline_arm.clone(),
        selected_route: context.selected_route.clone(),
        routing_policy_version: context.routing_policy_version.clone(),
        exact_prompt_hash: exact_prompt_hash(&candidate.text),
        normalized_prompt_hash: normalized_prompt_hash(&candidate.text),
        prompt_fingerprint_version: PROMPT_INTERVENTION_FINGERPRINT_VERSION.to_string(),
        source_kind: candidate.source_kind,
        intervention_type: rule.intervention_type,
        signal_family,
        signal_type: rule.signal_type.to_string(),
        signal_strength: SignalStrength::Explicit,
        burden_type: rule.burden_type,
        failure_relation: rule.failure_relation,
        target_behavior: None,
        blocked_behavior: None,
        replacement_behavior: None,
        evidence_excerpt: evidence.to_string(),
        evidence_hash: evidence_hash(evidence),
        labeler_type: LabelerType::Rule,
        confidence: rule.confidence,
        taxonomy_version: PROMPT_INTERVENTION_TAXONOMY_VERSION.to_string(),
        supersedes_record_id: None,
        created_at: context.created_at,
    }
}

// --- Tests ----------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_context() -> PromptInterventionDetectionContext {
        PromptInterventionDetectionContext {
            raw_exchange_id: "exchange-001".to_string(),
            trajectory_id: None,
            request_event_id: None,
            attempt_id: None,
            requested_model: None,
            routed_model: None,
            baseline_arm: None,
            selected_route: None,
            routing_policy_version: None,
            created_at: Utc::now(),
        }
    }

    fn make_payload(text: &str) -> Value {
        serde_json::json!({
            "messages": [
                {"role": "user", "content": text}
            ]
        })
    }

    #[test]
    fn implementation_block_emits_valid_record() {
        let payload = make_payload("Please do not implement this feature yet.");
        let context = make_context();
        let records = detect_prompt_interventions(&payload, &context);
        assert_eq!(records.len(), 1);
        let rec = &records[0];
        assert_eq!(rec.intervention_type, InterventionType::ImplementationBlock);
        assert_eq!(rec.burden_type, BurdenType::HumanStopControl);
        assert_eq!(rec.failure_relation, FailureRelation::Prevention);
        assert_eq!(rec.signal_type, "implementation_block.do_not_implement");
        assert_eq!(rec.confidence, 0.9);
        assert!(rec.validate().is_ok());
    }

    #[test]
    fn prompt_repair_emits_valid_record() {
        let payload = make_payload("Please review and refine the following prompt.");
        let context = make_context();
        let records = detect_prompt_interventions(&payload, &context);
        assert_eq!(records.len(), 1);
        let rec = &records[0];
        assert_eq!(rec.intervention_type, InterventionType::PromptRepair);
        assert_eq!(rec.burden_type, BurdenType::HumanPromptRepair);
        assert_eq!(rec.failure_relation, FailureRelation::QualityControl);
        assert_eq!(rec.signal_type, "prompt_repair.review_and_refine");
        assert_eq!(rec.confidence, 0.85);
        assert!(rec.validate().is_ok());
    }

    #[test]
    fn scope_narrowing_emits_valid_record() {
        let payload = make_payload("Edit only the main.rs file.");
        let context = make_context();
        let records = detect_prompt_interventions(&payload, &context);
        assert_eq!(records.len(), 1);
        let rec = &records[0];
        assert_eq!(rec.intervention_type, InterventionType::ScopeNarrowing);
        assert_eq!(rec.burden_type, BurdenType::HumanScopeControl);
        assert_eq!(rec.failure_relation, FailureRelation::Prevention);
        assert_eq!(rec.signal_type, "scope_narrowing.edit_only");
        assert_eq!(rec.confidence, 0.9);
        assert!(rec.validate().is_ok());
    }

    #[test]
    fn prompt_repair_plus_implementation_block_emits_two_records() {
        let payload = make_payload(
            "Please review and refine this prompt. Also do not implement the changes yet.",
        );
        let context = make_context();
        let records = detect_prompt_interventions(&payload, &context);
        assert_eq!(records.len(), 2);
        for rec in &records {
            assert!(rec.validate().is_ok());
        }
        // Check both types are present
        let types: Vec<_> = records.iter().map(|r| r.intervention_type).collect();
        assert!(types.contains(&InterventionType::PromptRepair));
        assert!(types.contains(&InterventionType::ImplementationBlock));
    }

    #[test]
    fn unrelated_feature_implementation_emits_no_prompt_repair() {
        let payload = make_payload(
            "Implement the new feature with the following acceptance criteria: it must pass all tests.",
        );
        let context = make_context();
        let records = detect_prompt_interventions(&payload, &context);
        // Should not match any rule
        assert_eq!(records.len(), 0);
    }

    #[test]
    fn every_emitted_record_validates() {
        let payloads = vec![
            ("do not implement this", "implementation_block"),
            ("do not edit the file", "implementation_block"),
            ("do not write code", "implementation_block"),
            ("do not run the script", "implementation_block"),
            ("do not deploy yet", "implementation_block"),
            ("do not mutate state", "implementation_block"),
            ("review and refine this", "prompt_repair"),
            ("rewrite this prompt", "prompt_repair"),
            ("make the prompt executable", "prompt_repair"),
            ("repair this prompt", "prompt_repair"),
            ("edit only this file", "scope_narrowing"),
            ("only edit the config", "scope_narrowing"),
            ("do not read other files", "scope_narrowing"),
            ("do not create files", "scope_narrowing"),
            ("limit scope to this", "scope_narrowing"),
            ("narrow the scope please", "scope_narrowing"),
        ];

        let context = make_context();
        for (text, _label) in &payloads {
            let payload = make_payload(text);
            let records = detect_prompt_interventions(&payload, &context);
            assert!(!records.is_empty(), "Expected records for: {}", text);
            for rec in &records {
                assert!(
                    rec.validate().is_ok(),
                    "Record failed validation for: {}",
                    text
                );
            }
        }
    }
}
