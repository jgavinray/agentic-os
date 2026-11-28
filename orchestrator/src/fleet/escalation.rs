use serde::{Deserialize, Serialize};

use crate::fleet::config::{FleetRole, ReasoningEffort, RiskProfile};

/// Deterministic verification and policy-violation signals collected for the
/// active trajectory from Postgres (`agent_events`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectorySignals {
    /// Trailing consecutive failed validation/test/compile/lint events since
    /// the last passing validation.
    pub consecutive_validation_failures: u32,
    /// Number of `tool_authorization_decision` events with `deny` or `terminate`
    /// in this trajectory.
    pub policy_denials: u32,
    /// Optional most recent failure signature for logging/metadata.
    pub last_failure_signature: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscalationDecision {
    pub role: FleetRole,
    pub effort: ReasoningEffort,
    pub escalated: bool,
    /// True when the escalation warrants breaking sticky KV affinity to move
    /// to a heavier model tier.
    pub break_sticky_affinity: bool,
    pub reason: String,
    pub matched_risk_profiles: Vec<String>,
}

/// Pure deterministic escalation policy:
///
/// - Risk profiles set a minimum floor on role and reasoning effort.
/// - 0–1 consecutive validation failures and 0 policy denials: stay on the current warm backend and base effort to preserve KV prefix cache.
/// - 2 consecutive validation failures or 1 policy denial: bump reasoning effort one notch while staying on the warm backend when possible.
/// - 3+ consecutive validation failures or 2+ policy denials: escalate to the next heavier fleet tier, break sticky affinity, and raise effort to at least `High`.
pub fn evaluate_escalation(
    base_role: FleetRole,
    base_effort: ReasoningEffort,
    signals: &TrajectorySignals,
    matched_profiles: &[&RiskProfile],
) -> EscalationDecision {
    let mut role = base_role;
    let mut effort = base_effort;
    let mut escalated = false;
    let mut break_sticky_affinity = false;
    let mut reasons: Vec<&'static str> = Vec::new();
    let matched_names: Vec<String> = matched_profiles.iter().map(|p| p.name.clone()).collect();

    for profile in matched_profiles {
        if let Some(min_role) = profile.min_role {
            if min_role.tier_rank() > role.tier_rank() {
                role = min_role;
                escalated = true;
                reasons.push("risk_profile_role_floor");
            }
        }
        if let Some(min_effort) = profile.min_effort {
            if min_effort > effort {
                effort = min_effort;
                escalated = true;
                reasons.push("risk_profile_effort_floor");
            }
        }
    }

    if signals.consecutive_validation_failures >= 3 {
        let next_role = role.escalate();
        if next_role != role {
            role = next_role;
            break_sticky_affinity = true;
        }
        if effort < ReasoningEffort::High {
            effort = ReasoningEffort::High;
        } else {
            effort = effort.bump();
        }
        escalated = true;
        reasons.push("validation_failure_streak_tier_escalation");
    } else if signals.consecutive_validation_failures == 2 {
        effort = effort.bump();
        escalated = true;
        reasons.push("validation_failure_streak_effort_bump");
    }

    if signals.policy_denials >= 2 {
        let next_role = role.escalate();
        if next_role != role {
            role = next_role;
            break_sticky_affinity = true;
        }
        if effort < ReasoningEffort::High {
            effort = ReasoningEffort::High;
        }
        escalated = true;
        reasons.push("policy_denial_tier_escalation");
    } else if signals.policy_denials == 1 {
        effort = effort.bump();
        escalated = true;
        reasons.push("policy_denial_effort_bump");
    }

    reasons.dedup();
    let reason = if reasons.is_empty() {
        "base_route".to_string()
    } else {
        reasons.join("+")
    };

    EscalationDecision {
        role,
        effort,
        escalated,
        break_sticky_affinity,
        reason,
        matched_risk_profiles: matched_names,
    }
}
