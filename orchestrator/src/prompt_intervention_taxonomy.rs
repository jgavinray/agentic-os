use serde::{Deserialize, Serialize};

// --- SourceKind ---------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    RawPrompt,
    UserMessage,
    AssistantMessage,
    ToolResult,
    PosthocReview,
}

impl SourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SourceKind::RawPrompt => "raw_prompt",
            SourceKind::UserMessage => "user_message",
            SourceKind::AssistantMessage => "assistant_message",
            SourceKind::ToolResult => "tool_result",
            SourceKind::PosthocReview => "posthoc_review",
        }
    }
}

pub const SOURCE_KIND_VALUES: &[&str] = &[
    "raw_prompt",
    "user_message",
    "assistant_message",
    "tool_result",
    "posthoc_review",
];

// --- InterventionType ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionType {
    StopAndRedirect,
    ScopeNarrowing,
    PromptRepair,
    QualityGate,
    RiskWarning,
    ClarificationRequest,
    ImplementationBlock,
    ValidationRequirement,
    ModelFailureCorrection,
    Other,
}

impl InterventionType {
    pub fn as_str(&self) -> &'static str {
        match self {
            InterventionType::StopAndRedirect => "stop_and_redirect",
            InterventionType::ScopeNarrowing => "scope_narrowing",
            InterventionType::PromptRepair => "prompt_repair",
            InterventionType::QualityGate => "quality_gate",
            InterventionType::RiskWarning => "risk_warning",
            InterventionType::ClarificationRequest => "clarification_request",
            InterventionType::ImplementationBlock => "implementation_block",
            InterventionType::ValidationRequirement => "validation_requirement",
            InterventionType::ModelFailureCorrection => "model_failure_correction",
            InterventionType::Other => "other",
        }
    }

    /// Returns the primary signal family for this intervention type.
    /// `Other` maps to `NoSignal`.
    pub fn primary_signal_family(&self) -> SignalFamily {
        match self {
            InterventionType::StopAndRedirect => SignalFamily::Steering,
            InterventionType::ScopeNarrowing => SignalFamily::Steering,
            InterventionType::PromptRepair => SignalFamily::Steering,
            InterventionType::QualityGate => SignalFamily::Steering,
            InterventionType::ImplementationBlock => SignalFamily::Steering,
            InterventionType::ModelFailureCorrection => SignalFamily::FailureCorrection,
            InterventionType::RiskWarning => SignalFamily::RiskControl,
            InterventionType::ValidationRequirement => SignalFamily::ValidationPressure,
            InterventionType::ClarificationRequest => SignalFamily::ContextPressure,
            InterventionType::Other => SignalFamily::NoSignal,
        }
    }
}

pub const INTERVENTION_TYPE_VALUES: &[&str] = &[
    "stop_and_redirect",
    "scope_narrowing",
    "prompt_repair",
    "quality_gate",
    "risk_warning",
    "clarification_request",
    "implementation_block",
    "validation_requirement",
    "model_failure_correction",
    "other",
];

// --- SignalFamily --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalFamily {
    Steering,
    FailureCorrection,
    RiskControl,
    ValidationPressure,
    ContextPressure,
    NoSignal,
}

impl SignalFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            SignalFamily::Steering => "steering",
            SignalFamily::FailureCorrection => "failure_correction",
            SignalFamily::RiskControl => "risk_control",
            SignalFamily::ValidationPressure => "validation_pressure",
            SignalFamily::ContextPressure => "context_pressure",
            SignalFamily::NoSignal => "no_signal",
        }
    }
}

pub const SIGNAL_FAMILY_VALUES: &[&str] = &[
    "steering",
    "failure_correction",
    "risk_control",
    "validation_pressure",
    "context_pressure",
    "no_signal",
];

// --- SignalStrength -----------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalStrength {
    Explicit,
    Implicit,
    Ambiguous,
}

impl SignalStrength {
    pub fn as_str(&self) -> &'static str {
        match self {
            SignalStrength::Explicit => "explicit",
            SignalStrength::Implicit => "implicit",
            SignalStrength::Ambiguous => "ambiguous",
        }
    }
}

pub const SIGNAL_STRENGTH_VALUES: &[&str] = &["explicit", "implicit", "ambiguous"];

// --- BurdenType ---------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BurdenType {
    HumanPromptRepair,
    HumanScopeControl,
    HumanStopControl,
    HumanValidationControl,
    HumanRiskControl,
    ContextRecovery,
    ModelErrorRecovery,
    UnknownBurden,
}

impl BurdenType {
    pub fn as_str(&self) -> &'static str {
        match self {
            BurdenType::HumanPromptRepair => "human_prompt_repair",
            BurdenType::HumanScopeControl => "human_scope_control",
            BurdenType::HumanStopControl => "human_stop_control",
            BurdenType::HumanValidationControl => "human_validation_control",
            BurdenType::HumanRiskControl => "human_risk_control",
            BurdenType::ContextRecovery => "context_recovery",
            BurdenType::ModelErrorRecovery => "model_error_recovery",
            BurdenType::UnknownBurden => "unknown_burden",
        }
    }
}

pub const BURDEN_TYPE_VALUES: &[&str] = &[
    "human_prompt_repair",
    "human_scope_control",
    "human_stop_control",
    "human_validation_control",
    "human_risk_control",
    "context_recovery",
    "model_error_recovery",
    "unknown_burden",
];

// --- FailureRelation ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureRelation {
    Prevention,
    Correction,
    Recovery,
    QualityControl,
    RiskControl,
    UnknownRelation,
}

impl FailureRelation {
    pub fn as_str(&self) -> &'static str {
        match self {
            FailureRelation::Prevention => "prevention",
            FailureRelation::Correction => "correction",
            FailureRelation::Recovery => "recovery",
            FailureRelation::QualityControl => "quality_control",
            FailureRelation::RiskControl => "risk_control",
            FailureRelation::UnknownRelation => "unknown_relation",
        }
    }
}

pub const FAILURE_RELATION_VALUES: &[&str] = &[
    "prevention",
    "correction",
    "recovery",
    "quality_control",
    "risk_control",
    "unknown_relation",
];

// --- LabelerType ---------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelerType {
    Rule,
    Posthoc,
    Human,
    LocalModel,
    FrontierModel,
}

impl LabelerType {
    pub fn as_str(&self) -> &'static str {
        match self {
            LabelerType::Rule => "rule",
            LabelerType::Posthoc => "posthoc",
            LabelerType::Human => "human",
            LabelerType::LocalModel => "local_model",
            LabelerType::FrontierModel => "frontier_model",
        }
    }
}

pub const LABELER_TYPE_VALUES: &[&str] =
    &["rule", "posthoc", "human", "local_model", "frontier_model"];

// --- Unit Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- SourceKind snake_case values --

    #[test]
    fn source_kind_as_str_matches_values() {
        let variants = [
            SourceKind::RawPrompt,
            SourceKind::UserMessage,
            SourceKind::AssistantMessage,
            SourceKind::ToolResult,
            SourceKind::PosthocReview,
        ];
        for (v, expected) in variants.iter().zip(SOURCE_KIND_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- InterventionType snake_case values --

    #[test]
    fn intervention_type_as_str_matches_values() {
        let variants = [
            InterventionType::StopAndRedirect,
            InterventionType::ScopeNarrowing,
            InterventionType::PromptRepair,
            InterventionType::QualityGate,
            InterventionType::RiskWarning,
            InterventionType::ClarificationRequest,
            InterventionType::ImplementationBlock,
            InterventionType::ValidationRequirement,
            InterventionType::ModelFailureCorrection,
            InterventionType::Other,
        ];
        for (v, expected) in variants.iter().zip(INTERVENTION_TYPE_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- SignalFamily snake_case values --

    #[test]
    fn signal_family_as_str_matches_values() {
        let variants = [
            SignalFamily::Steering,
            SignalFamily::FailureCorrection,
            SignalFamily::RiskControl,
            SignalFamily::ValidationPressure,
            SignalFamily::ContextPressure,
            SignalFamily::NoSignal,
        ];
        for (v, expected) in variants.iter().zip(SIGNAL_FAMILY_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- SignalStrength snake_case values --

    #[test]
    fn signal_strength_as_str_matches_values() {
        let variants = [
            SignalStrength::Explicit,
            SignalStrength::Implicit,
            SignalStrength::Ambiguous,
        ];
        for (v, expected) in variants.iter().zip(SIGNAL_STRENGTH_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- BurdenType snake_case values --

    #[test]
    fn burden_type_as_str_matches_values() {
        let variants = [
            BurdenType::HumanPromptRepair,
            BurdenType::HumanScopeControl,
            BurdenType::HumanStopControl,
            BurdenType::HumanValidationControl,
            BurdenType::HumanRiskControl,
            BurdenType::ContextRecovery,
            BurdenType::ModelErrorRecovery,
            BurdenType::UnknownBurden,
        ];
        for (v, expected) in variants.iter().zip(BURDEN_TYPE_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- FailureRelation snake_case values --

    #[test]
    fn failure_relation_as_str_matches_values() {
        let variants = [
            FailureRelation::Prevention,
            FailureRelation::Correction,
            FailureRelation::Recovery,
            FailureRelation::QualityControl,
            FailureRelation::RiskControl,
            FailureRelation::UnknownRelation,
        ];
        for (v, expected) in variants.iter().zip(FAILURE_RELATION_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- LabelerType snake_case values --

    #[test]
    fn labeler_type_as_str_matches_values() {
        let variants = [
            LabelerType::Rule,
            LabelerType::Posthoc,
            LabelerType::Human,
            LabelerType::LocalModel,
            LabelerType::FrontierModel,
        ];
        for (v, expected) in variants.iter().zip(LABELER_TYPE_VALUES.iter()) {
            assert_eq!(v.as_str(), *expected);
        }
    }

    // -- Serde roundtrip tests --

    #[test]
    fn source_kind_serde_roundtrip() {
        for &v in &[
            SourceKind::RawPrompt,
            SourceKind::UserMessage,
            SourceKind::AssistantMessage,
            SourceKind::ToolResult,
            SourceKind::PosthocReview,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: SourceKind = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn intervention_type_serde_roundtrip() {
        for &v in &[
            InterventionType::StopAndRedirect,
            InterventionType::ScopeNarrowing,
            InterventionType::PromptRepair,
            InterventionType::QualityGate,
            InterventionType::RiskWarning,
            InterventionType::ClarificationRequest,
            InterventionType::ImplementationBlock,
            InterventionType::ValidationRequirement,
            InterventionType::ModelFailureCorrection,
            InterventionType::Other,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: InterventionType = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn signal_family_serde_roundtrip() {
        for &v in &[
            SignalFamily::Steering,
            SignalFamily::FailureCorrection,
            SignalFamily::RiskControl,
            SignalFamily::ValidationPressure,
            SignalFamily::ContextPressure,
            SignalFamily::NoSignal,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: SignalFamily = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn signal_strength_serde_roundtrip() {
        for &v in &[
            SignalStrength::Explicit,
            SignalStrength::Implicit,
            SignalStrength::Ambiguous,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: SignalStrength = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn burden_type_serde_roundtrip() {
        for &v in &[
            BurdenType::HumanPromptRepair,
            BurdenType::HumanScopeControl,
            BurdenType::HumanStopControl,
            BurdenType::HumanValidationControl,
            BurdenType::HumanRiskControl,
            BurdenType::ContextRecovery,
            BurdenType::ModelErrorRecovery,
            BurdenType::UnknownBurden,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: BurdenType = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn failure_relation_serde_roundtrip() {
        for &v in &[
            FailureRelation::Prevention,
            FailureRelation::Correction,
            FailureRelation::Recovery,
            FailureRelation::QualityControl,
            FailureRelation::RiskControl,
            FailureRelation::UnknownRelation,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: FailureRelation = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    #[test]
    fn labeler_type_serde_roundtrip() {
        for &v in &[
            LabelerType::Rule,
            LabelerType::Posthoc,
            LabelerType::Human,
            LabelerType::LocalModel,
            LabelerType::FrontierModel,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let deserialized: LabelerType = serde_json::from_str(&json).unwrap();
            assert_eq!(v, deserialized);
        }
    }

    // -- InterventionType family mapping --

    #[test]
    fn intervention_type_primary_signal_family() {
        // Steering family
        assert_eq!(
            InterventionType::StopAndRedirect.primary_signal_family(),
            SignalFamily::Steering
        );
        assert_eq!(
            InterventionType::ScopeNarrowing.primary_signal_family(),
            SignalFamily::Steering
        );
        assert_eq!(
            InterventionType::PromptRepair.primary_signal_family(),
            SignalFamily::Steering
        );
        assert_eq!(
            InterventionType::QualityGate.primary_signal_family(),
            SignalFamily::Steering
        );
        assert_eq!(
            InterventionType::ImplementationBlock.primary_signal_family(),
            SignalFamily::Steering
        );

        // Failure correction
        assert_eq!(
            InterventionType::ModelFailureCorrection.primary_signal_family(),
            SignalFamily::FailureCorrection
        );

        // Risk control
        assert_eq!(
            InterventionType::RiskWarning.primary_signal_family(),
            SignalFamily::RiskControl
        );

        // Validation pressure
        assert_eq!(
            InterventionType::ValidationRequirement.primary_signal_family(),
            SignalFamily::ValidationPressure
        );

        // Context pressure
        assert_eq!(
            InterventionType::ClarificationRequest.primary_signal_family(),
            SignalFamily::ContextPressure
        );

        // Other -> NoSignal
        assert_eq!(
            InterventionType::Other.primary_signal_family(),
            SignalFamily::NoSignal
        );
    }
}
