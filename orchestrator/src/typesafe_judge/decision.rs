use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::fleet::FleetRole;
use crate::typesafe_judge::questions::{
    CASCADE_DRAFT_ON_LOW_MARGIN, CHOICE_MIN_PROBABILITY, NOUL_YES_THRESHOLD,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SystemOneUsage {
    pub input_tokens: i32,
    pub output_tokens: i32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneAnswer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: HashMap<String, f64>,
    },
    Score {
        score: f64,
        confidence: f64,
        probabilities: HashMap<String, f64>,
    },
    #[serde(other)]
    Other,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub answers: HashMap<String, SystemOneAnswer>,
    #[serde(default)]
    pub usage: Option<SystemOneUsage>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JudgeEscalationSignals {
    pub suggested_role: Option<FleetRole>,
    pub high_risk_domain: bool,
    pub user_dissatisfied: bool,
    pub tools_failing: bool,
    pub assistant_stalled: bool,
    pub unverified_completion_claim: bool,
    /// Calibrated probability of the chosen task_kind. Below
    /// CHOICE_MIN_PROBABILITY the routing decision is low-margin and the
    /// trajectory is drafted on the cheaper tier with verification flagged.
    pub task_kind_probability: Option<f64>,
    pub summary: Option<String>,
}

#[derive(Clone, Debug)]
pub struct PreRouteDecision {
    pub signals: JudgeEscalationSignals,
    pub decision_taken: String,
    pub task_kind: Option<String>,
    pub task_kind_probability: Option<f64>,
    pub reaction_type: Option<String>,
    pub reaction_probability: Option<f64>,
    pub probabilities: Value,
}

#[derive(Clone, Debug)]
pub struct PostTurnDecision {
    pub turn_outcome: Option<String>,
    pub verification_passed: Option<f64>,
    pub unverified_completion_claim: Option<f64>,
    pub flag_unverified_completion: bool,
    pub scope_creep: Option<f64>,
    pub flag_scope_creep: bool,
    pub request_accomplished: Option<String>,
    pub request_accomplished_probability: Option<f64>,
    pub decision_taken: String,
}

pub fn noul_prob(resp: &SystemOneResponse, key: &str) -> Option<f64> {
    match resp.answers.get(key) {
        Some(SystemOneAnswer::Noul { noul }) => Some(*noul),
        _ => None,
    }
}

fn choice_answer<'a>(
    resp: &'a SystemOneResponse,
    key: &str,
) -> Option<(&'a str, f64, &'a HashMap<String, f64>)> {
    match resp.answers.get(key) {
        Some(SystemOneAnswer::Choice {
            choice,
            confidence,
            probabilities,
        }) => Some((choice.as_str(), *confidence, probabilities)),
        _ => None,
    }
}

/// Deterministic truth table mapping calibrated System One probabilities from
/// TypeSafe Jev onto structured fleet routing & escalation signals.
pub fn decide_pre_route(resp: &SystemOneResponse) -> PreRouteDecision {
    let mut task_kind = None;
    let mut task_kind_probability = None;
    let mut suggested_role = None;
    let mut task_kind_probs = Value::Null;

    if let Some((choice, _confidence, probs)) = choice_answer(resp, "task_kind") {
        task_kind = Some(choice.to_string());
        let top_prob = probs.get(choice).copied().unwrap_or(0.0);
        task_kind_probability = Some(top_prob);
        task_kind_probs = json!(probs);
        // Above the margin gate the role is trusted outright. Below it the
        // best-guess role still flows out (cascade draft tier) together with
        // the probability, so the router can draft cheap and verify hard.
        if top_prob >= CHOICE_MIN_PROBABILITY || CASCADE_DRAFT_ON_LOW_MARGIN {
            suggested_role = match choice {
                "quick_question" => Some(FleetRole::Fast),
                "code_implementation" => Some(FleetRole::Coder),
                "debugging_root_cause" | "architecture_planning" => Some(FleetRole::Agent),
                "code_review_critic" => Some(FleetRole::Critic),
                _ => None,
            };
        }
    }

    let mut reaction_type = None;
    let mut reaction_probability = None;
    let mut reaction_probs = Value::Null;
    if let Some((choice, _confidence, probs)) = choice_answer(resp, "reaction_type") {
        reaction_type = Some(choice.to_string());
        reaction_probability = Some(probs.get(choice).copied().unwrap_or(0.0));
        reaction_probs = json!(probs);
    }

    let p_high_risk = noul_prob(resp, "high_risk_domain");
    let p_dissatisfied = noul_prob(resp, "user_dissatisfied_or_correcting");
    let p_tools_failing = noul_prob(resp, "recent_tools_failing_or_unreliable");
    let p_stalled = noul_prob(resp, "assistant_stalled");

    let high_risk_domain = p_high_risk.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let user_dissatisfied = p_dissatisfied.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let tools_failing = p_tools_failing.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let assistant_stalled = p_stalled.is_some_and(|p| p >= NOUL_YES_THRESHOLD);

    let low_margin = task_kind_probability.is_some_and(|p| p < CHOICE_MIN_PROBABILITY);
    let decision_taken = if assistant_stalled {
        "escalate_stalled"
    } else if user_dissatisfied && tools_failing {
        "escalate_dissatisfied_with_failing_tools"
    } else if high_risk_domain {
        "high_risk_floor"
    } else if user_dissatisfied {
        "bump_effort_dissatisfied"
    } else if low_margin && suggested_role.is_some() {
        "cascade_draft_low_margin"
    } else if suggested_role.is_some() {
        "route_task_kind"
    } else {
        "neutral_preserve_sticky"
    }
    .to_string();

    let probabilities = json!({
        "task_kind": task_kind_probs,
        "reaction_type": reaction_probs,
        "high_risk_domain": p_high_risk,
        "user_dissatisfied_or_correcting": p_dissatisfied,
        "recent_tools_failing_or_unreliable": p_tools_failing,
        "assistant_stalled": p_stalled,
    });

    let summary = format!(
        "decision={decision_taken} task_kind={} reaction={} high_risk={:.2} dissatisfied={:.2} tools_failing={:.2} stalled={:.2}",
        task_kind.as_deref().unwrap_or("none"),
        reaction_type.as_deref().unwrap_or("none"),
        p_high_risk.unwrap_or(0.0),
        p_dissatisfied.unwrap_or(0.0),
        p_tools_failing.unwrap_or(0.0),
        p_stalled.unwrap_or(0.0),
    );

    PreRouteDecision {
        signals: JudgeEscalationSignals {
            suggested_role,
            high_risk_domain,
            user_dissatisfied,
            tools_failing,
            assistant_stalled,
            unverified_completion_claim: false,
            task_kind_probability,
            summary: Some(summary),
        },
        decision_taken,
        task_kind,
        task_kind_probability,
        reaction_type,
        reaction_probability,
        probabilities,
    }
}

/// Whole-trajectory review verdict (L2.1 / arXiv L3).
#[derive(Debug, Clone)]
pub struct TrajectoryReviewDecision {
    pub task_accomplished: Option<String>,
    pub evidence_quality: Option<String>,
    pub review_confidence: Option<f64>,
    pub decision_taken: String,
}

pub fn decide_trajectory_review(resp: &SystemOneResponse) -> TrajectoryReviewDecision {
    let task_accomplished =
        choice_answer(resp, "task_accomplished").map(|(choice, _, _)| choice.to_string());
    let evidence_quality =
        choice_answer(resp, "evidence_quality").map(|(choice, _, _)| choice.to_string());
    let review_confidence = noul_prob(resp, "review_confidence");
    let decision_taken = if task_accomplished.is_some() {
        "recorded_review"
    } else {
        "fallback_on_error"
    }
    .to_string();
    TrajectoryReviewDecision {
        task_accomplished,
        evidence_quality,
        review_confidence,
        decision_taken,
    }
}

pub fn decide_post_turn(resp: &SystemOneResponse) -> PostTurnDecision {
    let turn_outcome = choice_answer(resp, "turn_outcome").map(|(choice, _, _)| choice.to_string());
    let verification_passed = noul_prob(resp, "verification_passed");
    let unverified_completion_claim = noul_prob(resp, "unverified_completion_claim");
    let flag_unverified_completion =
        unverified_completion_claim.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let scope_creep = noul_prob(resp, "scope_creep");
    let flag_scope_creep = scope_creep.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let (request_accomplished, request_accomplished_probability) =
        match choice_answer(resp, "request_accomplished") {
            Some((choice, _, probs)) => (
                Some(choice.to_string()),
                Some(probs.get(choice).copied().unwrap_or(0.0)),
            ),
            None => (None, None),
        };

    let decision_taken = if flag_unverified_completion {
        "flag_unverified_completion"
    } else {
        "recorded_outcome"
    }
    .to_string();

    PostTurnDecision {
        turn_outcome,
        verification_passed,
        unverified_completion_claim,
        flag_unverified_completion,
        scope_creep,
        flag_scope_creep,
        request_accomplished,
        request_accomplished_probability,
        decision_taken,
    }
}
