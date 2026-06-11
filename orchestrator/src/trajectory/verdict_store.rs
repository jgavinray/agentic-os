//! Capture-side storage for trajectory verdicts.
//!
//! Every completed trajectory receives a stored verdict row. This module
//! follows the same init / query / best-effort insert pattern as
//! `tool_mediation/edit_targets.rs`.

use crate::trajectory::verdict::{VerdictOutcome, TRAJECTORY_VERDICT_VERSION};
use deadpool_postgres::Pool;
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
pub fn record_verdict_best_effort(
    pool: Option<&Pool>,
    trajectory_id: Uuid,
    outcome: &VerdictOutcome,
) {
    let Some(pool) = pool else {
        return;
    };
    let pool = pool.clone();
    let verdict = outcome.verdict.as_str().to_string();
    let reasons: Vec<String> = outcome.reasons.iter().map(|s| (*s).to_string()).collect();
    let recommended_followup = outcome.recommended_followup.map(|s| s.to_string());
    let verdict_version = TRAJECTORY_VERDICT_VERSION.to_string();
    tokio::spawn(async move {
        let result: Result<(), anyhow::Error> = async {
            let conn = pool.get().await?;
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
    });
}
