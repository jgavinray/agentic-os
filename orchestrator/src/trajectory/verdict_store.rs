//! Capture-side storage for trajectory verdicts.
//!
//! Every completed trajectory receives a stored verdict row. This module
//! follows the same init / query / best-effort insert pattern as
//! `tool_mediation/edit_targets.rs`.

use crate::trajectory::verdict::{TrajectoryVerdict, VerdictOutcome, TRAJECTORY_VERDICT_VERSION};
use deadpool_postgres::Pool;
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTrajectoryVerdict {
    pub verdict: String,
    pub reasons: Vec<String>,
    pub recommended_followup: Option<String>,
}

/// Initialize capture-side storage for trajectory verdicts.
pub async fn init(pool: &Pool) -> Result<(), anyhow::Error> {
    let conn = pool.get().await?;
    conn.batch_execute(
        "CREATE TABLE IF NOT EXISTS trajectory_verdicts (
            id UUID PRIMARY KEY,
            trajectory_id UUID NOT NULL,
            verdict TEXT NOT NULL,
            reasons TEXT[] NOT NULL DEFAULT '{}',
            recommended_followup TEXT,
            verdict_version TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS trajectory_verdicts_trajectory_idx
            ON trajectory_verdicts(trajectory_id, created_at DESC);",
    )
    .await?;
    Ok(())
}

/// Return the latest verdict for a trajectory, ordered by created_at DESC.
pub async fn latest_verdict(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Option<StoredTrajectoryVerdict>, anyhow::Error> {
    let conn = pool.get().await?;
    let row = conn
        .query_opt(
            "SELECT verdict, reasons, recommended_followup FROM trajectory_verdicts
             WHERE trajectory_id = $1 ORDER BY created_at DESC LIMIT 1",
            &[&trajectory_id],
        )
        .await?;
    Ok(row.map(|row| StoredTrajectoryVerdict {
        verdict: row.get::<_, String>(0),
        reasons: row.get::<_, Vec<String>>(1),
        recommended_followup: row.get::<_, Option<String>>(2),
    }))
}

/// Record a verdict. Best-effort: storage failure must not break the call path.
#[allow(clippy::too_many_arguments)]
pub fn record_verdict_best_effort(
    capture_pool: Option<&Pool>,
    event_pool: &Pool,
    embedder: Arc<crate::embedder::Embedder>,
    qdrant_url: String,
    session_id: String,
    repo: String,
    trajectory: crate::trajectory::TrajectoryContext,
    outcome: &VerdictOutcome,
) {
    let Some(capture_pool) = capture_pool else {
        return;
    };
    let capture_pool = capture_pool.clone();
    let event_pool = event_pool.clone();
    let trajectory_id = trajectory.trajectory_id;
    let attempt_index = trajectory.attempt_index;
    let verdict = outcome.verdict.as_str().to_string();
    let reasons: Vec<String> = outcome.reasons.iter().map(|s| (*s).to_string()).collect();
    let recommended_followup = outcome.recommended_followup.map(|s| s.to_string());
    let verdict_version = TRAJECTORY_VERDICT_VERSION.to_string();
    tokio::spawn(async move {
        let result: Result<(), anyhow::Error> = async {
            let conn = capture_pool.get().await?;
            conn.execute(
                "INSERT INTO trajectory_verdicts (id, trajectory_id, verdict, reasons, recommended_followup, verdict_version)
                 VALUES ($1, $2, $3, $4, $5, $6)",
                &[
                    &Uuid::new_v4(),
                    &trajectory_id,
                    &verdict,
                    &reasons,
                    &recommended_followup,
                    &verdict_version,
                ],
            )
            .await?;
            Ok(())
        }
        .await;
        if let Err(e) = result {
            tracing::warn!("trajectory_verdicts insert failed: {e}");
        }

        if verdict == TrajectoryVerdict::Failed.as_str() {
            persist_failure_lesson_best_effort(
                capture_pool,
                event_pool,
                embedder,
                qdrant_url,
                session_id,
                repo,
                trajectory_id,
                attempt_index,
                reasons,
            )
            .await;
        }
    });
}

#[allow(clippy::too_many_arguments)]
async fn persist_failure_lesson_best_effort(
    capture_pool: Pool,
    event_pool: Pool,
    embedder: Arc<crate::embedder::Embedder>,
    qdrant_url: String,
    session_id: String,
    repo: String,
    trajectory_id: Uuid,
    attempt_index: i32,
    reasons: Vec<String>,
) {
    let original_request = match crate::db::first_user_message_content(&event_pool, trajectory_id)
        .await
    {
        Ok(Some(content)) => content,
        Ok(None) => {
            tracing::warn!(trajectory_id = %trajectory_id, "trajectory lesson skipped: original request not found");
            return;
        }
        Err(e) => {
            tracing::warn!(trajectory_id = %trajectory_id, "trajectory lesson original request lookup failed: {e}");
            return;
        }
    };
    let edit_targets = match crate::tool_mediation::edit_targets::all_targets(
        &capture_pool,
        trajectory_id,
    )
    .await
    {
        Ok(targets) => targets,
        Err(e) => {
            tracing::warn!(trajectory_id = %trajectory_id, "trajectory lesson edit target lookup failed: {e}");
            Vec::new()
        }
    };
    let reason_refs: Vec<&str> = reasons.iter().map(String::as_str).collect();
    let lesson =
        crate::trajectory::compose_failure_lesson(&reason_refs, &original_request, &edit_targets);
    let req = failure_lesson_event_request(session_id, repo, trajectory_id, attempt_index, lesson);
    if let Err(e) =
        crate::db::append_event_from_request(&event_pool, embedder.as_ref(), &qdrant_url, &req)
            .await
    {
        tracing::warn!(trajectory_id = %trajectory_id, "trajectory lesson persistence failed: {e}");
    }
}

fn failure_lesson_event_request(
    session_id: String,
    repo: String,
    trajectory_id: Uuid,
    attempt_index: i32,
    lesson: String,
) -> crate::state::AppendEventRequest {
    crate::state::AppendEventRequest {
        session_id,
        repo,
        actor: Some("trajectory".to_string()),
        event_type: "trajectory_lesson".to_string(),
        summary: lesson.chars().take(500).collect(),
        evidence: None,
        metadata: Some(json!({
            "event_type": "trajectory_lesson",
            "event_role": crate::trajectory::EventRole::Failure.as_str(),
            "trajectory_id": trajectory_id,
            "attempt_index": attempt_index,
            "trajectory_lesson": {
                "version": crate::trajectory::TRAJECTORY_LESSON_VERSION,
                "source_trajectory_id": trajectory_id.to_string(),
            },
        })),
        correlation_id: Some(trajectory_id),
        parent_event_id: None,
        trajectory_id: Some(trajectory_id),
        attempt_index: Some(attempt_index),
        event_role: Some(crate::trajectory::EventRole::Failure.as_str().to_string()),
        task: None,
        error_type: None,
        error_description: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_lesson_event_request_sets_metadata_and_truncates_summary() {
        let trajectory_id = Uuid::new_v4();
        let lesson = "x".repeat(600);
        let req = failure_lesson_event_request(
            "session-1".to_string(),
            "repo-a".to_string(),
            trajectory_id,
            2,
            lesson,
        );

        assert_eq!(req.session_id, "session-1");
        assert_eq!(req.repo, "repo-a");
        assert_eq!(req.actor.as_deref(), Some("trajectory"));
        assert_eq!(req.event_type, "trajectory_lesson");
        assert_eq!(
            req.event_role.as_deref(),
            Some(crate::trajectory::EventRole::Failure.as_str())
        );
        assert_eq!(req.summary.chars().count(), 500);
        assert_eq!(req.correlation_id, Some(trajectory_id));
        assert_eq!(req.trajectory_id, Some(trajectory_id));
        assert_eq!(req.attempt_index, Some(2));
        let metadata = req.metadata.as_ref().unwrap();
        assert_eq!(metadata["event_type"], "trajectory_lesson");
        assert_eq!(
            metadata["event_role"],
            crate::trajectory::EventRole::Failure.as_str()
        );
        assert_eq!(metadata["trajectory_id"], trajectory_id.to_string());
        assert_eq!(metadata["attempt_index"], 2);
        assert_eq!(
            metadata["trajectory_lesson"]["version"],
            crate::trajectory::TRAJECTORY_LESSON_VERSION
        );
        assert_eq!(
            metadata["trajectory_lesson"]["source_trajectory_id"],
            trajectory_id.to_string()
        );
    }
}
