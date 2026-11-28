pub mod adapter;
pub mod config;
pub mod escalation;
pub mod router;

#[cfg(test)]
mod tests;

pub use adapter::{apply_model_adapter, estimate_prompt_tokens};
pub use config::{
    BackendConfig, BackendKind, FleetConfig, FleetRole, ModelFamily, PrefixMode, ReasoningEffort,
    RiskProfile,
};
pub use escalation::{evaluate_escalation, EscalationDecision, TrajectorySignals};
pub use router::{FleetRouter, KvGuardError, ResolvedTarget, RouteRequest};
