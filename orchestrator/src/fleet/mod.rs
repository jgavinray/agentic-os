pub mod adapter;
pub mod config;
pub mod escalation;
pub mod router;

#[cfg(test)]
mod tests;

pub use adapter::{apply_model_adapter, estimate_prompt_tokens};
pub use config::{
    BackendConfig, BackendKind, DEFAULT_MAX_IN_FLIGHT, FleetConfig, FleetRole, ModelFamily,
    PrefixMode, ReasoningEffort, RiskProfile,
};
pub use escalation::{evaluate_escalation, EscalationDecision, TrajectorySignals};
pub(crate) use escalation::scope_creep_nudge_text;
pub use router::HEAVY_STEPDOWN_COOLDOWN_TURNS;
pub use router::{
    CapacityExhausted, DEFAULT_PREFILL_RATE, FleetRouter, FleetTuning, KvGuardError, LoadSnapshot,
    ResolvedTarget, RouteRequest,
};
