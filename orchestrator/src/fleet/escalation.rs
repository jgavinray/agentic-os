use serde::{Deserialize, Serialize};

use crate::fleet::config::{FleetRole, ReasoningEffort, RiskProfile};

/// Deterministic verification, loop-detection, and policy-violation signals
/// collected for the active trajectory from Postgres (`agent_events`) and the
/// incoming message history.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectorySignals {
    /// Trailing consecutive failed validation/test/compile/lint events since
    /// the last passing validation.
    pub consecutive_validation_failures: u32,
    /// Number of `tool_authorization_decision` events with `deny` or `terminate`
    /// in this trajectory.
    pub policy_denials: u32,
    /// Consecutive `stream_loop_detected` events since the last healthy
    /// assistant turn (`degenerate_loop` or `empty_length_truncation`).
    #[serde(default)]
    pub degenerate_loops: u32,
    /// Identical tool-call repeats detected across recent assistant turns in the
    /// incoming request `messages` array.
    #[serde(default)]
    pub repeated_tool_calls: u32,
    /// Consecutive failing tool results trailing in the incoming request
    /// `messages` array.
    #[serde(default)]
    pub consecutive_tool_errors: u32,
    /// Optional most recent failure signature for logging/metadata.
    pub last_failure_signature: Option<String>,
}

impl TrajectorySignals {
    /// Merge signals inferred directly from the incoming request's `messages`
    /// history (for harnesses like `omp`/`pi` that do not post `/v1/validations`).
    pub fn merge_message_loop(&mut self, msg: &crate::loop_guard::MessageLoopSignals) {
        self.repeated_tool_calls = self.repeated_tool_calls.max(msg.repeated_tool_calls);
        self.consecutive_tool_errors =
            self.consecutive_tool_errors.max(msg.consecutive_tool_errors);
        if self.last_failure_signature.is_none() {
            self.last_failure_signature = msg.signature.clone();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscalationDecision {
    pub role: FleetRole,
    pub effort: ReasoningEffort,
    pub escalated: bool,
    /// True when the escalation warrants breaking sticky KV affinity to move
    /// to a heavier model tier or unstick from a looping backend.
    pub break_sticky_affinity: bool,
    pub reason: String,
    pub matched_risk_profiles: Vec<String>,
}

/// Pure deterministic escalation policy:
///
/// - Risk profiles set a minimum floor on role and reasoning effort.
/// - 0–1 consecutive validation failures and 0 policy denials/loops: stay on the current warm backend and base effort to preserve KV prefix cache.
/// - 2 consecutive validation/tool errors or 1 policy denial: bump reasoning effort one notch while staying on the warm backend when possible.
/// - 3+ consecutive validation/tool failures or 2+ policy denials or 3+ identical tool-call repeats: escalate tier, break sticky affinity, and raise effort.
/// - 1+ degenerate stream loop or empty `length` truncation: escalate off the stuck backend immediately, break sticky affinity, and keep effort bounded (unless a risk profile requires `High`).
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
    let mut risk_min_effort: Option<ReasoningEffort> = None;

    for profile in matched_profiles {
        if let Some(min_role) = profile.min_role {
            if min_role.tier_rank() > role.tier_rank() {
                role = min_role;
                escalated = true;
                reasons.push("risk_profile_role_floor");
            }
        }
        if let Some(min_effort) = profile.min_effort {
            risk_min_effort = Some(risk_min_effort.map_or(min_effort, |cur| cur.max(min_effort)));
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

    if signals.degenerate_loops >= 1 {
        role = if signals.degenerate_loops >= 2 {
            FleetRole::Heavy
        } else {
            role.escalate()
        };
        break_sticky_affinity = true;
        escalated = true;
        let effort_cap = risk_min_effort
            .unwrap_or(ReasoningEffort::Medium)
            .max(ReasoningEffort::Medium);
        if effort > effort_cap {
            effort = effort_cap;
        }
        reasons.push("degenerate_loop_escalation");
    }

    if signals.repeated_tool_calls >= 3 {
        let next_role = role.escalate();
        if next_role != role {
            role = next_role;
        }
        break_sticky_affinity = true;
        if effort < ReasoningEffort::High {
            effort = ReasoningEffort::High;
        }
        escalated = true;
        reasons.push("repeated_tool_call_loop_escalation");
    }

    if signals.consecutive_tool_errors >= 3 {
        let next_role = role.escalate();
        if next_role != role {
            role = next_role;
        }
        break_sticky_affinity = true;
        if effort < ReasoningEffort::High {
            effort = ReasoningEffort::High;
        } else {
            effort = effort.bump();
        }
        escalated = true;
        reasons.push("consecutive_tool_error_escalation");
    } else if signals.consecutive_tool_errors == 2 {
        effort = effort.bump();
        escalated = true;
        reasons.push("consecutive_tool_error_effort_bump");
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
