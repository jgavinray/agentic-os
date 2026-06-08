use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::prompt_intervention_taxonomy::{
    BurdenType, FailureRelation, InterventionType, LabelerType, SignalFamily, SignalStrength,
    SourceKind,
};

// --- Constants ------------------------------------------------------------------

pub const PROMPT_INTERVENTION_TAXONOMY_VERSION: &str = "prompt-intervention-taxonomy-v1";
pub const PROMPT_INTERVENTION_FINGERPRINT_VERSION: &str = "prompt-intervention-fingerprint-v1";

// --- Record ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptInterventionRecord {
    pub id: Uuid,
    pub raw_exchange_id: String,
    pub trajectory_id: Option<Uuid>,
    pub request_event_id: Option<Uuid>,
    pub attempt_id: Option<String>,
    pub requested_model: Option<String>,
    pub routed_model: Option<String>,
    pub baseline_arm: Option<String>,
    pub selected_route: Option<String>,
    pub routing_policy_version: Option<String>,
    pub exact_prompt_hash: String,
    pub normalized_prompt_hash: String,
    pub prompt_fingerprint_version: String,
    pub source_kind: SourceKind,
    pub intervention_type: InterventionType,
    pub signal_family: SignalFamily,
    pub signal_type: String,
    pub signal_strength: SignalStrength,
    pub burden_type: BurdenType,
    pub failure_relation: FailureRelation,
    pub target_behavior: Option<String>,
    pub blocked_behavior: Option<String>,
    pub replacement_behavior: Option<String>,
    pub evidence_excerpt: String,
    pub evidence_hash: String,
    pub labeler_type: LabelerType,
    pub confidence: f32,
    pub taxonomy_version: String,
    pub supersedes_record_id: Option<Uuid>,
    pub created_at: DateTime<Utc>,
}

// --- Error ----------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptInterventionRecordError {
    EmptyField(&'static str),
    ConfidenceOutOfRange,
    ConfidenceNotFinite,
    SignalFamilyMismatch,
    EvidenceExcerptTooLong,
}

impl std::fmt::Display for PromptInterventionRecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PromptInterventionRecordError::EmptyField(name) => {
                write!(f, "empty required field: {}", name)
            }
            PromptInterventionRecordError::ConfidenceOutOfRange => {
                write!(f, "confidence out of range 0.0..=1.0")
            }
            PromptInterventionRecordError::ConfidenceNotFinite => {
                write!(f, "confidence is not finite")
            }
            PromptInterventionRecordError::SignalFamilyMismatch => {
                write!(
                    f,
                    "signal_family does not match intervention_type.primary_signal_family()"
                )
            }
            PromptInterventionRecordError::EvidenceExcerptTooLong => {
                write!(f, "evidence_excerpt exceeds 500 Unicode scalar values")
            }
        }
    }
}

// --- Impl -----------------------------------------------------------------------

impl PromptInterventionRecord {
    /// Validates the record against the contract rules.
    pub fn validate(&self) -> Result<(), PromptInterventionRecordError> {
        // Required non-empty string fields
        if self.raw_exchange_id.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField("raw_exchange_id"));
        }
        if self.exact_prompt_hash.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField(
                "exact_prompt_hash",
            ));
        }
        if self.normalized_prompt_hash.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField(
                "normalized_prompt_hash",
            ));
        }
        if self.prompt_fingerprint_version.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField(
                "prompt_fingerprint_version",
            ));
        }
        if self.signal_type.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField("signal_type"));
        }
        if self.evidence_excerpt.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField(
                "evidence_excerpt",
            ));
        }
        if self.evidence_hash.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField("evidence_hash"));
        }
        if self.taxonomy_version.trim().is_empty() {
            return Err(PromptInterventionRecordError::EmptyField(
                "taxonomy_version",
            ));
        }

        // Confidence must be finite and in [0.0, 1.0]
        if !self.confidence.is_finite() {
            return Err(PromptInterventionRecordError::ConfidenceNotFinite);
        }
        if self.confidence < 0.0 || self.confidence > 1.0 {
            return Err(PromptInterventionRecordError::ConfidenceOutOfRange);
        }

        // signal_family must equal intervention_type.primary_signal_family()
        if self.signal_family != self.intervention_type.primary_signal_family() {
            return Err(PromptInterventionRecordError::SignalFamilyMismatch);
        }

        // evidence_excerpt must be at most 500 Unicode scalar values
        if self.evidence_excerpt.chars().count() > 500 {
            return Err(PromptInterventionRecordError::EvidenceExcerptTooLong);
        }

        Ok(())
    }

    /// Returns true only when the record is valid, not superseded, has a
    /// meaningful signal, and confidence is high enough.
    pub fn is_headline_eligible(&self) -> bool {
        if self.validate().is_err() {
            return false;
        }
        if self.supersedes_record_id.is_some() {
            return false;
        }
        if self.signal_family == SignalFamily::NoSignal {
            return false;
        }
        if self.signal_strength == SignalStrength::Ambiguous {
            return false;
        }
        if self.confidence < 0.75 {
            return false;
        }
        true
    }
}

// --- Tests ----------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_valid_record() -> PromptInterventionRecord {
        PromptInterventionRecord {
            id: Uuid::new_v4(),
            raw_exchange_id: "exchange-001".to_string(),
            trajectory_id: None,
            request_event_id: None,
            attempt_id: None,
            requested_model: None,
            routed_model: None,
            baseline_arm: None,
            selected_route: None,
            routing_policy_version: None,
            exact_prompt_hash: "abc123".to_string(),
            normalized_prompt_hash: "def456".to_string(),
            prompt_fingerprint_version: PROMPT_INTERVENTION_FINGERPRINT_VERSION.to_string(),
            source_kind: SourceKind::RawPrompt,
            intervention_type: InterventionType::StopAndRedirect,
            signal_family: SignalFamily::Steering,
            signal_type: "stop_redirect".to_string(),
            signal_strength: SignalStrength::Explicit,
            burden_type: BurdenType::HumanStopControl,
            failure_relation: FailureRelation::Prevention,
            target_behavior: None,
            blocked_behavior: None,
            replacement_behavior: None,
            evidence_excerpt: "Prompt contained explicit stop directive".to_string(),
            evidence_hash: "hash001".to_string(),
            labeler_type: LabelerType::Rule,
            confidence: 0.9,
            taxonomy_version: PROMPT_INTERVENTION_TAXONOMY_VERSION.to_string(),
            supersedes_record_id: None,
            created_at: Utc::now(),
        }
    }

    #[test]
    fn valid_record_passes_validation() {
        let record = make_valid_record();
        assert!(record.validate().is_ok());
    }

    #[test]
    fn empty_raw_exchange_id_fails() {
        let mut record = make_valid_record();
        record.raw_exchange_id = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField("raw_exchange_id"))
        );
    }

    #[test]
    fn empty_exact_prompt_hash_fails() {
        let mut record = make_valid_record();
        record.exact_prompt_hash = "   ".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField(
                "exact_prompt_hash"
            ))
        );
    }

    #[test]
    fn empty_normalized_prompt_hash_fails() {
        let mut record = make_valid_record();
        record.normalized_prompt_hash = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField(
                "normalized_prompt_hash"
            ))
        );
    }

    #[test]
    fn empty_prompt_fingerprint_version_fails() {
        let mut record = make_valid_record();
        record.prompt_fingerprint_version = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField(
                "prompt_fingerprint_version"
            ))
        );
    }

    #[test]
    fn empty_signal_type_fails() {
        let mut record = make_valid_record();
        record.signal_type = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField("signal_type"))
        );
    }

    #[test]
    fn empty_evidence_excerpt_fails() {
        let mut record = make_valid_record();
        record.evidence_excerpt = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField(
                "evidence_excerpt"
            ))
        );
    }

    #[test]
    fn empty_evidence_hash_fails() {
        let mut record = make_valid_record();
        record.evidence_hash = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField("evidence_hash"))
        );
    }

    #[test]
    fn empty_taxonomy_version_fails() {
        let mut record = make_valid_record();
        record.taxonomy_version = "".to_string();
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EmptyField(
                "taxonomy_version"
            ))
        );
    }

    #[test]
    fn confidence_nan_fails() {
        let mut record = make_valid_record();
        record.confidence = f32::NAN;
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::ConfidenceNotFinite)
        );
    }

    #[test]
    fn confidence_below_zero_fails() {
        let mut record = make_valid_record();
        record.confidence = -0.1;
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::ConfidenceOutOfRange)
        );
    }

    #[test]
    fn confidence_above_one_fails() {
        let mut record = make_valid_record();
        record.confidence = 1.5;
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::ConfidenceOutOfRange)
        );
    }

    #[test]
    fn signal_family_mismatch_fails() {
        let mut record = make_valid_record();
        // StopAndRedirect -> Steering, but set to RiskControl
        record.signal_family = SignalFamily::RiskControl;
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::SignalFamilyMismatch)
        );
    }

    #[test]
    fn long_evidence_excerpt_fails() {
        let mut record = make_valid_record();
        // 501 chars
        record.evidence_excerpt = "a".repeat(501);
        assert_eq!(
            record.validate(),
            Err(PromptInterventionRecordError::EvidenceExcerptTooLong)
        );
    }

    #[test]
    fn evidence_excerpt_at_limit_passes() {
        let mut record = make_valid_record();
        record.evidence_excerpt = "a".repeat(500);
        assert!(record.validate().is_ok());
    }

    // --- Headline eligibility tests ---

    #[test]
    fn headline_eligible_valid_record() {
        let record = make_valid_record();
        assert!(record.is_headline_eligible());
    }

    #[test]
    fn headline_excludes_ambiguous_strength() {
        let mut record = make_valid_record();
        record.signal_strength = SignalStrength::Ambiguous;
        assert!(!record.is_headline_eligible());
    }

    #[test]
    fn headline_excludes_no_signal() {
        let mut record = make_valid_record();
        record.intervention_type = InterventionType::Other;
        record.signal_family = SignalFamily::NoSignal;
        assert!(!record.is_headline_eligible());
    }

    #[test]
    fn headline_excludes_superseded() {
        let mut record = make_valid_record();
        record.supersedes_record_id = Some(Uuid::new_v4());
        assert!(!record.is_headline_eligible());
    }

    #[test]
    fn headline_excludes_low_confidence() {
        let mut record = make_valid_record();
        record.confidence = 0.74;
        assert!(!record.is_headline_eligible());
    }

    #[test]
    fn headline_excludes_invalid_record() {
        let mut record = make_valid_record();
        record.raw_exchange_id = "".to_string();
        assert!(!record.is_headline_eligible());
    }

    #[test]
    fn headline_eligible_at_exact_threshold() {
        let mut record = make_valid_record();
        record.confidence = 0.75;
        assert!(record.is_headline_eligible());
    }

    // --- Serde roundtrip ---

    #[test]
    fn serde_roundtrip_preserves_valid_record() {
        let record = make_valid_record();
        let json = serde_json::to_string(&record).unwrap();
        let deserialized: PromptInterventionRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(record, deserialized);
    }
}
