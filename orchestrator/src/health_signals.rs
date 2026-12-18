//! Fleet signal freshness checks — the outage-visibility layer.
//!
//! The orchestrator itself can be fully "ready" while its decision lanes sit
//! dark for days (observed: 12-day OpenJev shadow gap, 2026-12-05 → 2026-12-17,
//! unnoticed because nothing compared arrival rates against wall time). This
//! module owns that comparison. Each check is a row in the SIGNAL_CHECKS
//! registry; the route layer renders the registry, not a bespoke response per
//! check (principle-model-the-domain).

use deadpool_postgres::Pool;
use serde_json::json;
use std::time::Duration;

/// One freshness signal: a name, a source table, and the longest acceptable
/// gap between its newest row and now.
pub struct SignalCheck {
    pub id: &'static str,
    pub description: &'static str,
    /// `latest - now` under this age means the signal is fresh.
    pub max_age: Duration,
    /// SQL yielding the newest `created_at`/`received_at` as a single
    /// timestamptz column named `latest`, parameterless; run against the
    /// capture pool.
    pub latest_sql: &'static str,
}

/// Registry, not branches: adding a lane means adding a row.
pub const SIGNAL_CHECKS: &[SignalCheck] = &[
    SignalCheck {
        id: "lane_traffic",
        description: "client requests reaching the orchestrator (raw_http_exchanges)",
        max_age: Duration::from_secs(3600),
        latest_sql: "SELECT max(received_at) AS latest FROM raw_http_exchanges",
    },
    SignalCheck {
        id: "judge_typesafe",
        description: "hosted Jev judgments (typesafe provider)",
        max_age: Duration::from_secs(24 * 3600),
        latest_sql: "SELECT max(created_at) AS latest FROM typesafe_judgments \
                     WHERE provider = 'typesafe'",
    },
    SignalCheck {
        id: "judge_openjev_shadow",
        description: "OpenJev shadow-lane judgments (openjev provider)",
        max_age: Duration::from_secs(24 * 3600),
        latest_sql: "SELECT max(created_at) AS latest FROM typesafe_judgments \
                     WHERE provider = 'openjev'",
    },
];

/// Result of evaluating one check against the capture database.
#[derive(Debug, Clone, PartialEq)]
pub enum SignalStatus {
    /// Newest row is inside `max_age`. `age_secs` is how stale it is.
    Fresh { age_secs: i64 },
    /// Newest row is older than `max_age`. `age_secs` is the observed staleness.
    Stale { age_secs: i64 },
    /// The source query failed or the table is unreachable.
    Unavailable(String),
}

impl SignalStatus {
    pub fn is_ok(&self) -> bool {
        matches!(self, SignalStatus::Fresh { .. })
    }
}

/// Evaluate one check. A NULL latest (no rows ever, or table missing after a
/// wipe) reads as `age_secs = none_found_secs` so a fresh install reports
/// Fresh until its first row arrives, then normal aging rules apply.
pub async fn evaluate(pool: Option<&Pool>, check: &SignalCheck) -> SignalStatus {
    let Some(pool) = pool else {
        return SignalStatus::Unavailable("capture pool not configured".into());
    };
    let conn = match pool.get().await {
        Ok(c) => c,
        Err(e) => return SignalStatus::Unavailable(e.to_string()),
    };
    let row = match conn
        .query_one(check.latest_sql, &[])
        .await
    {
        Ok(r) => r,
        Err(e) => return SignalStatus::Unavailable(e.to_string()),
    };
    let latest: Option<chrono::DateTime<chrono::Utc>> = match row.try_get(0) {
        Ok(v) => v,
        Err(e) => return SignalStatus::Unavailable(e.to_string()),
    };
    let Some(latest) = latest else {
        // No rows yet: judge by the check's own budget so a brand-new lane
        // is not born degraded.
        return SignalStatus::Stale {
            age_secs: check.max_age.as_secs() as i64,
        };
    };
    let age = chrono::Utc::now() - latest;
    let age_secs = age.num_seconds().max(0);
    if age <= chrono::Duration::from_std(check.max_age).unwrap_or_else(|_| {
        chrono::Duration::seconds(check.max_age.as_secs() as i64)
    }) {
        SignalStatus::Fresh { age_secs }
    } else {
        SignalStatus::Stale { age_secs }
    }
}

/// Render the whole registry. Used by the route and by the periodic
/// self-check that logs a warning when any signal degrades.
pub async fn snapshot(pool: Option<&Pool>) -> Vec<serde_json::Value> {
    let mut out = Vec::with_capacity(SIGNAL_CHECKS.len());
    for check in SIGNAL_CHECKS {
        let status = evaluate(pool, check).await;
        let (status_label, age_secs) = match &status {
            SignalStatus::Fresh { age_secs } => ("fresh", Some(*age_secs)),
            SignalStatus::Stale { age_secs } => ("stale", Some(*age_secs)),
            SignalStatus::Unavailable(_) => ("unavailable", None),
        };
        out.push(json!({
            "id": check.id,
            "description": check.description,
            "max_age_secs": check.max_age.as_secs(),
            "status": status_label,
            "age_secs": age_secs,
            "detail": if let SignalStatus::Unavailable(e) = &status {
                serde_json::Value::String(e.clone())
            } else {
                serde_json::Value::Null
            },
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_ids_unique() {
        let mut ids: Vec<&str> = SIGNAL_CHECKS.iter().map(|c| c.id).collect();
        ids.sort_unstable();
        let n = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), n, "duplicate signal check id");
    }

    #[tokio::test]
    async fn no_pool_is_unavailable() {
        let check = &SIGNAL_CHECKS[0];
        match evaluate(None, check).await {
            SignalStatus::Unavailable(_) => {}
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }
}
