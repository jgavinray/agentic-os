use serde::{Deserialize, Serialize};

use crate::fleet::config::{FleetRole, ReasoningEffort, RiskProfile};

/// Deterministic verification, loop-detection, and policy-violation signals
/// collected for the active trajectory from Postgres (`agent_events`) and the
/// incoming message history.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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
    /// Optional structured judgment signals from TypeSafe Jev (`/v1/systemone`).
    #[serde(default)]
    pub judge_signals: Option<crate::typesafe_judge::JudgeEscalationSignals>,
    /// The most recent turn was itself escalated and still ended stalled or
    /// errored: the escalation tier did not resolve the failure, so the next
    /// escalation goes one tier higher instead of repeating.
    #[serde(default)]
    pub failed_escalation: bool,
    /// Optional most recent failure signature for logging/metadata.
    pub last_failure_signature: Option<String>,
    /// Trailing consecutive post-turn judgments where the judge answered
    /// `request_accomplished = "not_accomplished"`. Reset by any `accomplished`
    /// or `partial` judgment. Drives effort bump / tier escalation in
    /// `evaluate_escalation`.
    #[serde(default)]
    pub not_accomplished_streak: u32,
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

    /// Merge System One (`TypeSafe Jev`) pre-route or persisted post-turn judgment signals.
    pub fn merge_judge_signals(&mut self, incoming: crate::typesafe_judge::JudgeEscalationSignals) {
        let merged = match self.judge_signals.take() {
            Some(existing) => crate::typesafe_judge::JudgeEscalationSignals {
                suggested_role: incoming.suggested_role.or(existing.suggested_role),
                high_risk_domain: existing.high_risk_domain || incoming.high_risk_domain,
                user_dissatisfied: existing.user_dissatisfied || incoming.user_dissatisfied,
                tools_failing: existing.tools_failing || incoming.tools_failing,
                assistant_stalled: existing.assistant_stalled || incoming.assistant_stalled,
                unverified_completion_claim: existing.unverified_completion_claim
                    || incoming.unverified_completion_claim,
                task_kind_probability: incoming
                    .task_kind_probability
                    .or(existing.task_kind_probability),
                summary: incoming.summary.or(existing.summary),
            },
            None => incoming,
        };
        if self.last_failure_signature.is_none() {
            if merged.assistant_stalled {
                self.last_failure_signature = Some("typesafe_assistant_stalled".to_string());
            } else if merged.unverified_completion_claim {
                self.last_failure_signature =
                    Some("typesafe_unverified_completion_claim".to_string());
            } else if merged.user_dissatisfied && merged.tools_failing {
                self.last_failure_signature =
                    Some("typesafe_dissatisfied_with_failing_tools".to_string());
            }
        }
        self.judge_signals = Some(merged);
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

    // Closed-loop escalation: when the previous escalation tier itself
    // produced a stalled/errored turn, repeating the same tier is wasted
    // compute — push one tier above the role the other signals would pick.
    if signals.failed_escalation {
        let next = role.escalate().escalate();
        if next != role {
            role = next;
        }
        break_sticky_affinity = true;
        escalated = true;
        reasons.push("failed_escalation_tier_jump");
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

    if let Some(judge) = signals.judge_signals.as_ref() {
        // Cascade draft: a low-margin classification routed to a cheaper draft
        // tier keeps its effort one notch above the baseline so the draft is
        // checked harder without paying for the heavier role up front.
        if let (Some(p), false) = (
            judge.task_kind_probability,
            judge.high_risk_domain
                || judge.assistant_stalled
                || judge.user_dissatisfied
                || judge.tools_failing,
        ) {
            if p < crate::typesafe_judge::CHOICE_MIN_PROBABILITY {
                effort = effort.bump();
                escalated = true;
                reasons.push("cascade_draft_low_margin");
            }
        }
        if judge.high_risk_domain {
            if FleetRole::Agent.tier_rank() > role.tier_rank() {
                role = FleetRole::Agent;
            }
            if effort < ReasoningEffort::High {
                effort = ReasoningEffort::High;
            }
            escalated = true;
            reasons.push("typesafe_high_risk_domain");
        }
        if judge.assistant_stalled {
            let next_role = role.escalate();
            if next_role != role {
                role = next_role;
            }
            break_sticky_affinity = true;
            escalated = true;
            reasons.push("typesafe_assistant_stalled");
        }
        if judge.user_dissatisfied && judge.tools_failing {
            let next_role = role.escalate();
            if next_role != role {
                role = next_role;
            }
            break_sticky_affinity = true;
            if effort < ReasoningEffort::High {
                effort = ReasoningEffort::High;
            }
            escalated = true;
            reasons.push("typesafe_dissatisfied_with_failing_tools");
        } else if judge.user_dissatisfied {
            effort = effort.bump();
            escalated = true;
            reasons.push("typesafe_user_dissatisfied");
        }
        if judge.unverified_completion_claim {
            role = if role.tier_rank() < FleetRole::Critic.tier_rank() {
                FleetRole::Critic
            } else {
                role.escalate()
            };
            break_sticky_affinity = true;
            escalated = true;
            reasons.push("typesafe_unverified_completion_critic");
        }
    }

    if signals.not_accomplished_streak >= 2 {
        let next_role = role.escalate();
        if next_role != role {
            role = next_role;
            break_sticky_affinity = true;
        }
        if effort < ReasoningEffort::High {
            effort = ReasoningEffort::High;
        }
        escalated = true;
        reasons.push("not_accomplished_streak_tier_escalation");
    } else if signals.not_accomplished_streak == 1 {
        effort = effort.bump();
        escalated = true;
        reasons.push("not_accomplished_streak_effort_bump");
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
