//! Per-trajectory edit-target tracking for stateful single-file enforcement.
//!
//! `single_file_edit` means one file per trajectory, but a single authorize
//! call cannot see what the trajectory already edited. This capture-side table
//! records the target path of every allowed file edit keyed by trajectory id;
//! the authorize route consults the first recorded target and denies edits to
//! a different file for the rest of the trajectory.

use deadpool_postgres::Pool;
use uuid::Uuid;

/// Initialize capture-side storage for trajectory edit targets.
pub async fn init(pool: &Pool) -> Result<(), anyhow::Error> {
    let conn = pool.get().await?;
    conn.batch_execute(
        "CREATE TABLE IF NOT EXISTS trajectory_edit_targets (
            id UUID PRIMARY KEY,
            trajectory_id UUID NOT NULL,
            target_path TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS trajectory_edit_targets_trajectory_idx
            ON trajectory_edit_targets(trajectory_id, created_at ASC);",
    )
    .await?;
    Ok(())
}

/// First edit target recorded for the trajectory, if any.
pub async fn first_target(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Option<String>, anyhow::Error> {
    let conn = pool.get().await?;
    let row = conn
        .query_opt(
            "SELECT target_path FROM trajectory_edit_targets
             WHERE trajectory_id = $1 ORDER BY created_at ASC LIMIT 1",
            &[&trajectory_id],
        )
        .await?;
    Ok(row.map(|row| row.get::<_, String>(0)))
}

/// All edit targets recorded for the trajectory, oldest first.
pub async fn all_targets(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Vec<String>, anyhow::Error> {
    let conn = pool.get().await?;
    let rows = conn
        .query(
            "SELECT target_path FROM trajectory_edit_targets
             WHERE trajectory_id = $1 ORDER BY created_at ASC",
            &[&trajectory_id],
        )
        .await?;
    Ok(rows.into_iter().map(|r| r.get::<_, String>(0)).collect())
}

/// Deterministic validation-credibility check: does the validator output
/// reference any file this trajectory edited? A passing validation that never
/// names an edited file is not credible evidence for the edit.
///
/// Returns None when there is nothing to compare (no edits recorded or no
/// content), so callers treat absence as "unknown", not "uncovered".
pub fn validation_covers_edits(content: &str, edit_targets: &[String]) -> Option<bool> {
    if content.is_empty() || edit_targets.is_empty() {
        return None;
    }
    let content_lower = content.to_lowercase();
    Some(
        edit_targets
            .iter()
            .any(|target| content_lower.contains(&target.to_lowercase())),
    )
}

#[cfg(test)]
mod tests {
    use super::validation_covers_edits;

    #[test]
    fn covers_edits_matches_referenced_file() {
        let targets = vec!["src/fleet/router.rs".to_string()];
        assert_eq!(
            validation_covers_edits("ok. 587 passed -- src/fleet/router.rs", &targets),
            Some(true)
        );
    }

    #[test]
    fn covers_edits_flags_unreferenced_pass() {
        let targets = vec!["src/fleet/router.rs".to_string()];
        assert_eq!(
            validation_covers_edits("ok. 12 passed in 3.2s (src/other.rs)", &targets),
            Some(false)
        );
    }

    #[test]
    fn covers_edits_unknown_when_no_edits_or_content() {
        assert_eq!(validation_covers_edits("", &[]), None);
        assert_eq!(validation_covers_edits("any output", &[]), None);
        assert_eq!(
            validation_covers_edits("", &["src/main.rs".to_string()]),
            None
        );
    }
}
/// Record an allowed edit target. Best-effort: storage failure must not break
/// the authorization path.
pub fn record_target_best_effort(pool: Option<&Pool>, trajectory_id: Uuid, target_path: String) {
    let Some(pool) = pool else {
        return;
    };
    let pool = pool.clone();
    tokio::spawn(async move {
        let result: Result<(), anyhow::Error> = async {
            let conn = pool.get().await?;
            conn.execute(
                "INSERT INTO trajectory_edit_targets (id, trajectory_id, target_path)
                 VALUES ($1, $2, $3)",
                &[&Uuid::new_v4(), &trajectory_id, &target_path],
            )
            .await?;
            Ok(())
        }
        .await;
        if let Err(e) = result {
            tracing::warn!("trajectory_edit_targets insert failed: {e}");
        }
    });
}
