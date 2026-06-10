//! Trajectory turn budget: hard stop when a trajectory exceeds its turn cap.
//!
//! A "turn" is one row in `litellm_call_ledger` for the trajectory. When the
//! configured cap is reached the orchestrator refuses to proxy the next
//! request and returns HTTP 429 before calling LiteLLM.

use serde_json::{json, Value};

pub const TRAJECTORY_BUDGET_VERSION: &str = "trajectory-budget-v1";

#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryBudgetOutcome {
    pub exhausted: bool,
    /// `trajectory_budget` metadata, present whenever the cap is enabled.
    pub metadata: Option<Value>,
}

pub fn evaluate_trajectory_budget(turns_used: usize, turn_cap: usize) -> TrajectoryBudgetOutcome {
    if turn_cap == 0 {
        return TrajectoryBudgetOutcome {
            exhausted: false,
            metadata: None,
        };
    }

    let exhausted = turns_used >= turn_cap;
    let metadata = Some(json!({
        "trajectory_budget": {
            "version": TRAJECTORY_BUDGET_VERSION,
            "turns_used": turns_used,
            "turn_cap": turn_cap,
            "exhausted": exhausted,
        }
    }));

    TrajectoryBudgetOutcome {
        exhausted,
        metadata,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_cap_returns_not_exhausted_with_no_metadata() {
        let outcome = evaluate_trajectory_budget(100, 0);
        assert!(!outcome.exhausted);
        assert!(outcome.metadata.is_none());
    }

    #[test]
    fn under_cap_returns_not_exhausted_with_metadata() {
        let outcome = evaluate_trajectory_budget(3, 10);
        assert!(!outcome.exhausted);
        let meta = outcome.metadata.expect("metadata");
        assert_eq!(meta["trajectory_budget"]["turns_used"], 3);
        assert_eq!(meta["trajectory_budget"]["turn_cap"], 10);
        assert_eq!(meta["trajectory_budget"]["exhausted"], false);
        assert_eq!(
            meta["trajectory_budget"]["version"],
            TRAJECTORY_BUDGET_VERSION
        );
    }

    #[test]
    fn at_cap_returns_exhausted_with_metadata() {
        let outcome = evaluate_trajectory_budget(10, 10);
        assert!(outcome.exhausted);
        let meta = outcome.metadata.expect("metadata");
        assert_eq!(meta["trajectory_budget"]["turns_used"], 10);
        assert_eq!(meta["trajectory_budget"]["turn_cap"], 10);
        assert_eq!(meta["trajectory_budget"]["exhausted"], true);
    }

    #[test]
    fn over_cap_returns_exhausted_with_metadata() {
        let outcome = evaluate_trajectory_budget(15, 10);
        assert!(outcome.exhausted);
        let meta = outcome.metadata.expect("metadata");
        assert_eq!(meta["trajectory_budget"]["turns_used"], 15);
        assert_eq!(meta["trajectory_budget"]["turn_cap"], 10);
        assert_eq!(meta["trajectory_budget"]["exhausted"], true);
    }
}
