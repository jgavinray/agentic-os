use deadpool_postgres::Pool;
use uuid::Uuid;

use crate::db_types::AgentEvent;

pub async fn emit_trajectory_result_once(
    pool: &Pool,
    embedder: Option<&crate::embedder::Embedder>,
    qdrant_url: Option<&str>,
    trajectory_id: Uuid,
    boundary_reason: Option<crate::trajectory::BoundaryReason>,
    judge: Option<&crate::typesafe_judge::TypeSafeJudge>,
    background_work: &std::sync::Arc<tokio::sync::Semaphore>,
    capture_pool: Option<&deadpool_postgres::Pool>,
) -> Result<bool, anyhow::Error> {
    let events = crate::db_trajectory::get_trajectory(pool, trajectory_id).await?;
    let source_events: Vec<_> = events
        .into_iter()
        .filter(|event| {
            event.event_role.as_deref()
                != Some(crate::trajectory::EventRole::TrajectoryResult.as_str())
        })
        .collect();
    let Some(first_event) = source_events.first() else {
        return Ok(false);
    };
    let summary =
        crate::trajectory::summarize_trajectory(trajectory_id, &source_events, boundary_reason);
    emit_interruption_diagnostic(pool, trajectory_id, &first_event, &source_events, boundary_reason).await;
    let result_event = crate::trajectory::trajectory_result_event(
        &first_event.session_id,
        &first_event.repo,
        summary.clone(),
    );
    let inserted = insert_trajectory_result_event(pool, &result_event).await?;
    if inserted {
        crate::telemetry::record_trajectory_result(&summary);
        if let (Some(embedder), Some(qdrant_url)) = (embedder, qdrant_url) {
            let _ = crate::qdrant::store_event(embedder, qdrant_url, &result_event)
                .await
                .map_err(|e| {
                    tracing::warn!(
                        trajectory_id = %trajectory_id,
                        "trajectory result stored in postgres but qdrant indexing failed: {e}"
                    );
                    e
                });
        }
    }
    if inserted {
        spawn_trajectory_review(judge, background_work, capture_pool, trajectory_id, &first_event, &source_events, &summary);
    }
    Ok(inserted)
}

/// Fire-and-forget whole-trajectory review (L2.1 / arXiv L3): one
/// independent-context judgment per completed trajectory. Bounded by the
/// `background_work` semaphore (default 4) so an idle sweep over thousands
/// of trajectories cannot fan out thousands of concurrent judge calls.
fn spawn_trajectory_review(
    judge: Option<&crate::typesafe_judge::TypeSafeJudge>,
    background_work: &std::sync::Arc<tokio::sync::Semaphore>,
    capture_pool: Option<&deadpool_postgres::Pool>,
    trajectory_id: Uuid,
    first_event: &AgentEvent,
    source_events: &[AgentEvent],
    summary: &crate::trajectory::TrajectoryResultSummary,
) {
    let Some(judge) = judge else {
        return;
    };
    // Same repo/enable gate as the post-turn judge path: no reviews for repos
    // outside TYPESAFE_REPO_ALLOWLIST, none when TYPESAFE_POST_TURN_ENABLED=false.
    if !judge.post_turn_enabled(&first_event.repo) {
        return;
    }
    // Only review trajectories that claimed progress; idle-timeout empties
    // and single-message sessions carry no reviewable work.
    if summary.total_model_calls == 0 {
        return;
    }
    let mut original_request: Option<String> = None;
    let mut user_messages: Vec<String> = Vec::new();
    let mut assistant_responses: Vec<String> = Vec::new();
    let mut tool_outputs: Vec<String> = Vec::new();
    for event in source_events {
        match event.event_type.as_str() {
            "user_message" => {
                let content = event
                    .metadata
                    .get("payload")
                    .and_then(|p| p.get("content"))
                    .and_then(|c| c.as_str())
                    .or_else(|| event.summary.is_empty().then(|| event.summary.as_str()))
                    .unwrap_or(&event.summary);
                if original_request.is_none() {
                    original_request = Some(content.to_string());
                }
                user_messages.push(content.to_string());
            }
            "assistant_message" => assistant_responses.push(event.summary.clone()),
            "tool_result" => tool_outputs.push(event.summary.clone()),
            _ => {}
        }
    }
    let Some(original_request) = original_request else {
        return;
    };
    let ctx = crate::typesafe_judge::TrajectoryReviewContext {
        trajectory_id,
        session_id: Some(first_event.session_id.clone()),
        repo: first_event.repo.clone(),
        original_request,
        user_messages,
        assistant_responses,
        tool_outputs,
        final_status: summary.final_status.as_str().to_string(),
        success: summary.success,
        total_tool_calls: summary.total_tool_calls,
        total_validations: summary.total_validations,
        models_used: summary.models_used.clone(),
        files_touched: summary.files_touched.clone(),
    };
    let judge = judge.clone();
    let capture_pool = capture_pool.cloned();
    let gate = background_work.clone();
    tokio::spawn(async move {
        let _permit = match gate.acquire_owned().await {
            Ok(permit) => permit,
            Err(e) => {
                tracing::warn!("background work gate closed, skipping trajectory review: {e}");
                return;
            }
        };
        match judge
            .evaluate_trajectory_review(capture_pool.as_ref(), ctx)
            .await
        {
            Ok(decision) => {
                tracing::info!(
                    trajectory_id = %trajectory_id,
                    task_accomplished = ?decision.task_accomplished,
                    evidence_quality = ?decision.evidence_quality,
                    "trajectory review completed"
                );
            }
            Err(e) => {
                tracing::warn!(trajectory_id = %trajectory_id, "trajectory review failed: {e}");
            }
        }
    });
}

async fn insert_trajectory_result_event(
    pool: &Pool,
    event: &AgentEvent,
) -> Result<bool, anyhow::Error> {
    crate::trajectory::validate_event_role(event.event_role.as_deref())?;
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let rows = conn
            .execute(
                "INSERT INTO agent_events
                 (id, session_id, repo, actor, event_type, summary, evidence, metadata, correlation_id, parent_event_id, trajectory_id, attempt_index, event_role, summary_level)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                 ON CONFLICT DO NOTHING",
                &[
                    &event.id,
                    &event.session_id,
                    &event.repo,
                    &event.actor,
                    &event.event_type,
                    &event.summary,
                    &event.evidence,
                    &event.metadata,
                    &event.correlation_id,
                    &event.parent_event_id,
                    &event.trajectory_id,
                    &event.attempt_index,
                    &event.event_role,
                    &event.summary_level,
                ],
            )
            .await?;
        Ok(rows == 1)
    }
    .await;
    crate::telemetry::record_db_query(
        "insert_trajectory_result_event",
        started.elapsed(),
        result.is_ok(),
    );
    result
}

/// Early-warning diagnostic for judge over-claiming: the trailing post-turn
/// judgment said `accomplished`, yet the user sent a new message mid-trajectory
/// (BoundaryReason::NewUserMessage), ending it as `abandoned`. This measures
/// P(user continued | judge said accomplished) vs the not-accomplished baseline.
///
/// Deliberately NOT a harness_outcome_events row: a mid-work user message is
/// not a human rejection, and `accepted=false` there would poison calibration.
/// This is a separate diagnostic channel in agent_events.
async fn emit_interruption_diagnostic(
    pool: &Pool,
    trajectory_id: Uuid,
    first_event: &AgentEvent,
    source_events: &[AgentEvent],
    boundary_reason: Option<crate::trajectory::BoundaryReason>,
) {
    let Some(req) =
        interruption_diagnostic_request(trajectory_id, first_event, source_events, boundary_reason)
    else {
        return;
    };
    let event = match crate::db::event_from_append_request(&req) {
        Ok(event) => event,
        Err(e) => {
            tracing::warn!(trajectory_id = %trajectory_id, "invalid interruption diagnostic event: {e}");
            return;
        }
    };
    if let Err(e) = crate::db::insert_event(pool, &event).await {
        tracing::warn!(trajectory_id = %trajectory_id, "failed to persist interruption diagnostic: {e}");
    }
}

/// Pure gate + request builder for the interruption diagnostic. Returns None
/// unless the trajectory ended on a user message while the trailing judge
/// verdict said `accomplished`.
fn interruption_diagnostic_request(
    trajectory_id: Uuid,
    first_event: &AgentEvent,
    source_events: &[AgentEvent],
    boundary_reason: Option<crate::trajectory::BoundaryReason>,
) -> Option<crate::state::AppendEventRequest> {
    if boundary_reason != Some(crate::trajectory::BoundaryReason::NewUserMessage) {
        return None;
    }
    let trailing_judgment = source_events
        .iter()
        .rev()
        .find(|event| event.event_type == "typesafe_post_turn_judgment")?;
    let metadata = &trailing_judgment.metadata;
    if metadata.get("request_accomplished").and_then(|v| v.as_str()) != Some("accomplished") {
        return None;
    }
    Some(crate::state::AppendEventRequest {
        session_id: first_event.session_id.clone(),
        repo: first_event.repo.clone(),
        actor: Some("orchestrator".to_string()),
        event_type: "trajectory_interruption_diagnostic".to_string(),
        summary: "judge said accomplished but user sent a new message mid-trajectory".to_string(),
        evidence: None,
        metadata: Some(serde_json::json!({
            "judge_verdict": "accomplished",
            "judge_turn_outcome": metadata.get("turn_outcome"),
            "judge_probability": metadata.get("request_accomplished_probability"),
            "boundary_reason": "new_user_message",
            // Same status derive_status assigns to the trajectory_result, so
            // the diagnostic channel never contradicts it. Under L0.2 this is
            // "completed" when the trailing judgment gates it (the common case
            // here), "succeeded" when a patch+validation chain also exists.
            "final_status": crate::trajectory::summary_status::derive_status(source_events, boundary_reason).as_str(),
        })),
        correlation_id: Some(trajectory_id),
        parent_event_id: None,
        trajectory_id: Some(trajectory_id),
        attempt_index: trailing_judgment.attempt_index,
        event_role: Some("judgment".to_string()),
        task: None,
        error_type: None,
        error_description: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn event(event_type: &str, metadata: serde_json::Value) -> AgentEvent {
        AgentEvent {
            id: Uuid::new_v4().to_string(),
            session_id: "sess-1".to_string(),
            repo: "repo-1".to_string(),
            actor: "agent".to_string(),
            event_type: event_type.to_string(),
            summary: String::new(),
            evidence: None,
            metadata,
            correlation_id: None,
            parent_event_id: None,
            trajectory_id: None,
            attempt_index: Some(1),
            event_role: None,
            created_at: chrono::Utc::now(),
            summary_level: 0,
        }
    }

    #[test]
    fn diagnostic_fires_when_accomplished_and_new_user_message() {
        let trajectory_id = Uuid::new_v4();
        let events = vec![
            event("user_message", json!({})),
            event(
                "typesafe_post_turn_judgment",
                json!({"request_accomplished": "accomplished", "turn_outcome": "answered_question"}),
            ),
        ];
        let req = interruption_diagnostic_request(
            trajectory_id,
            &events[0],
            &events,
            Some(crate::trajectory::BoundaryReason::NewUserMessage),
        );
        let req = req.expect("diagnostic should fire");
        assert_eq!(req.event_type, "trajectory_interruption_diagnostic");
        assert_eq!(req.trajectory_id, Some(trajectory_id));
        assert_eq!(req.event_role.as_deref(), Some("judgment"));
        let metadata = req.metadata.expect("metadata");
        assert_eq!(metadata["judge_verdict"], "accomplished");
        assert_eq!(metadata["boundary_reason"], "new_user_message");
        // L0.2: the diagnostic's final_status must match what derive_status
        // assigns the trajectory_result — trailing accomplished judgment +
        // NewUserMessage boundary classifies as "completed", not "abandoned".
        assert_eq!(metadata["final_status"], "completed");
    }

    #[test]
    fn diagnostic_silent_when_not_accomplished() {
        let trajectory_id = Uuid::new_v4();
        let events = vec![event(
            "typesafe_post_turn_judgment",
            json!({"request_accomplished": "not_accomplished", "turn_outcome": "errored"}),
        )];
        let req = interruption_diagnostic_request(
            trajectory_id,
            &events[0],
            &events,
            Some(crate::trajectory::BoundaryReason::NewUserMessage),
        );
        assert!(req.is_none());
    }

    #[test]
    fn diagnostic_silent_on_idle_timeout_boundary() {
        let trajectory_id = Uuid::new_v4();
        let events = vec![event(
            "typesafe_post_turn_judgment",
            json!({"request_accomplished": "accomplished"}),
        )];
        let req = interruption_diagnostic_request(
            trajectory_id,
            &events[0],
            &events,
            Some(crate::trajectory::BoundaryReason::IdleTimeout),
        );
        assert!(req.is_none());
    }

    #[test]
    fn diagnostic_silent_without_judgment() {
        let trajectory_id = Uuid::new_v4();
        let events = vec![event("user_message", json!({}))];
        let req = interruption_diagnostic_request(
            trajectory_id,
            &events[0],
            &events,
            Some(crate::trajectory::BoundaryReason::NewUserMessage),
        );
        assert!(req.is_none());
    }

    #[test]
    fn diagnostic_uses_trailing_judgment_only() {
        let trajectory_id = Uuid::new_v4();
        let events = vec![
            event(
                "typesafe_post_turn_judgment",
                json!({"request_accomplished": "accomplished"}),
            ),
            event(
                "typesafe_post_turn_judgment",
                json!({"request_accomplished": "not_accomplished"}),
            ),
        ];
        let req = interruption_diagnostic_request(
            trajectory_id,
            &events[0],
            &events,
            Some(crate::trajectory::BoundaryReason::NewUserMessage),
        );
        assert!(req.is_none(), "trailing verdict is not_accomplished");
    }
}
