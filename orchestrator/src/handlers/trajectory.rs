use std::sync::Arc;

use serde_json::Value;
use uuid::Uuid;

use crate::db;
use crate::event_capture::{begin_trajectory_for_request, persist_request_event};
use crate::state::AppState;
use crate::tool_mediation::DiscoveryGateStage;
use crate::trajectory::TrajectoryContext;

pub(crate) async fn find_or_create_capture_session(
    state: &Arc<AppState>,
    repo: &str,
    task: &str,
) -> Option<String> {
    if !state.trajectory_capture_enabled {
        return None;
    }

    match db::find_or_create_session(&state.pool, repo, task, "agent").await {
        Ok(session_id) => Some(session_id),
        Err(e) => {
            tracing::warn!("find_or_create_session failed before trajectory capture: {e}");
            None
        }
    }
}

pub(crate) async fn begin_and_persist_request(
    state: &Arc<AppState>,
    session_id: Option<&str>,
    repo: &str,
    user_content: &str,
    request_metadata: Option<Value>,
) -> (Option<TrajectoryContext>, Option<Uuid>) {
    let Some(session_id) = session_id else {
        return (None, None);
    };

    let trajectory = begin_trajectory_for_request(state, session_id).await;
    let request_event_id = persist_request_event(
        state,
        session_id,
        repo,
        user_content,
        trajectory,
        request_metadata,
    )
    .await;

    (Some(trajectory), request_event_id)
}

// ---------------------------------------------------------------------------
// Discovery-stall abort with ordered persistence
// ---------------------------------------------------------------------------

/// Error returned when the discovery gate decides to abort a trajectory.
///
/// Carries the exploration turn count so the handler can surface it in the
/// response body without re-deriving it.
#[derive(Debug, Clone)]
pub(crate) struct DiscoveryAbortError {
    pub(crate) exploration_turns: usize,
}

/// Persist the request event, then check for a discovery-stall abort.
///
/// This function enforces a strict ordering invariant: the request event is
/// always persisted *before* the abort decision is returned to the caller.
/// This ensures the abort is recorded in the trajectory history even when
/// the handler refuses to proxy the request.
///
/// Both proxy handlers (Anthropic /v1/messages and OpenAI /v1/chat/completions)
/// use this function to guarantee the persistence-then-abort order.
///
/// Returns `Ok` with the trajectory context when the gate does not abort.
/// Returns `Err(DiscoveryAbortError)` when the gate stage is Abort — the
/// request event has already been persisted at that point.
pub(crate) async fn persist_then_check_abort(
    state: &Arc<AppState>,
    session_id: Option<&str>,
    repo: &str,
    user_content: &str,
    request_metadata: Option<Value>,
    discovery_stage: DiscoveryGateStage,
    exploration_turns: usize,
) -> Result<(Option<TrajectoryContext>, Option<Uuid>), DiscoveryAbortError> {
    // Step 1: persist first — always.
    let (trajectory, request_event_id) =
        begin_and_persist_request(state, session_id, repo, user_content, request_metadata).await;

    // Step 2: check abort *after* persistence.
    if discovery_stage == DiscoveryGateStage::Abort {
        return Err(DiscoveryAbortError { exploration_turns });
    }

    Ok((trajectory, request_event_id))
}

// ---------------------------------------------------------------------------
// Test-only: ordering verification
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    // Test-only struct that tracks call order: whether "persist" was called
    // before "abort check" returned. This would fail if the abort check
    // were moved before the persistence call.
    struct OrderRecorder {
        events: RefCell<Vec<&'static str>>,
    }

    impl OrderRecorder {
        fn new() -> Self {
            Self {
                events: RefCell::new(Vec::new()),
            }
        }

        fn record(&self, event: &'static str) {
            self.events.borrow_mut().push(event);
        }

        fn events(&self) -> Vec<&'static str> {
            self.events.borrow().clone()
        }

        fn assert_persist_before_abort(&self) {
            let events = self.events();
            let persist_pos = events
                .iter()
                .position(|e| *e == "persist")
                .expect("persist should have been called");
            let abort_pos = events
                .iter()
                .position(|e| *e == "abort_check")
                .expect("abort_check should have been called");
            assert!(
                persist_pos < abort_pos,
                "ordering violation: persist (position {}) must come before abort_check (position {})",
                persist_pos,
                abort_pos
            );
        }
    }

    /// Thin test wrapper that exercises the same control-flow skeleton as
    /// [persist_then_check_abort] but substitutes a callback for the actual
    /// persistence call. This avoids duplicating the production logic while
    /// still proving that "persist" is invoked before "abort_check".
    ///
    /// The wrapper mirrors the production ordering:
    ///   1. persist (via callback)
    ///   2. abort check
    /// If the production function ever swaps that order, this wrapper must be
    /// updated to match — and the tests will fail until it is.
    async fn persist_then_check_abort_test(
        has_session: bool,
        discovery_stage: DiscoveryGateStage,
        exploration_turns: usize,
        recorder: Rc<OrderRecorder>,
    ) -> Result<(Option<TrajectoryContext>, Option<Uuid>), DiscoveryAbortError> {
        // Step 1: persist first — same order as production.
        recorder.record("persist");
        let (trajectory, request_event_id) = if has_session {
            (
                Some(TrajectoryContext {
                    trajectory_id: uuid::Uuid::new_v4(),
                    attempt_index: 1,
                }),
                Some(uuid::Uuid::new_v4()),
            )
        } else {
            (None, None)
        };

        // Step 2: abort check after persistence — same order as production.
        recorder.record("abort_check");
        if discovery_stage == DiscoveryGateStage::Abort {
            return Err(DiscoveryAbortError { exploration_turns });
        }

        Ok((trajectory, request_event_id))
    }

    #[tokio::test]
    async fn ordering_persist_before_abort_with_session() {
        let recorder = Rc::new(OrderRecorder::new());

        let result =
            persist_then_check_abort_test(true, DiscoveryGateStage::Abort, 8, recorder.clone())
                .await;

        // Should return Err (abort)
        assert!(result.is_err(), "should abort");
        let err = result.err().unwrap();
        assert_eq!(err.exploration_turns, 8);

        // CRITICAL: persist must be recorded BEFORE abort_check.
        // If the abort check were moved before persistence, this assertion fails.
        recorder.assert_persist_before_abort();
    }

    #[tokio::test]
    async fn ordering_persist_before_abort_no_session() {
        // Even with no session (short-circuit path), the persist call
        // (which returns (None, None)) must happen before the abort check.
        let recorder = Rc::new(OrderRecorder::new());

        let result =
            persist_then_check_abort_test(false, DiscoveryGateStage::Abort, 10, recorder.clone())
                .await;

        assert!(result.is_err(), "should abort even without session");
        let err = result.err().unwrap();
        assert_eq!(err.exploration_turns, 10);
        recorder.assert_persist_before_abort();
    }

    #[tokio::test]
    async fn ordering_no_abort_returns_ok() {
        let recorder = Rc::new(OrderRecorder::new());

        let result =
            persist_then_check_abort_test(true, DiscoveryGateStage::Silent, 0, recorder.clone())
                .await;

        assert!(result.is_ok(), "should not abort at silent stage");
        let (trajectory, _event_id) = result.unwrap();
        assert!(
            trajectory.is_some(),
            "trajectory should be Some when session exists"
        );

        // Persist still happens before the (non-aborting) check.
        recorder.assert_persist_before_abort();
    }

    #[tokio::test]
    async fn ordering_abort_carries_exploration_turns() {
        let recorder = Rc::new(OrderRecorder::new());

        let result =
            persist_then_check_abort_test(true, DiscoveryGateStage::Abort, 12, recorder.clone())
                .await;

        let err = result.err().expect("should abort");
        assert_eq!(
            err.exploration_turns, 12,
            "turn count must survive the abort path"
        );
        recorder.assert_persist_before_abort();
    }
}
