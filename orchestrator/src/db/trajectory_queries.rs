use deadpool_postgres::Pool;
use uuid::Uuid;

use crate::db_event_rows::{row_to_event, rows_to_events};
use crate::db_types::AgentEvent;

pub async fn get_trajectory(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Vec<AgentEvent>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let rows = conn
            .query(
                "SELECT id, session_id, repo, actor, event_type, summary, evidence, metadata, correlation_id, parent_event_id, trajectory_id, attempt_index, event_role, created_at, summary_level
                 FROM agent_events
                 WHERE trajectory_id = $1
                 ORDER BY attempt_index ASC NULLS LAST, created_at ASC, id ASC",
                &[&trajectory_id],
            )
            .await?;
        Ok(rows_to_events(rows))
    }
    .await;
    crate::telemetry::record_db_query("get_trajectory", started.elapsed(), result.is_ok());
    result
}

pub async fn get_trajectory_attempts(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Vec<i32>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let rows = conn
            .query(
                "SELECT DISTINCT attempt_index
                 FROM agent_events
                 WHERE trajectory_id = $1
                   AND attempt_index IS NOT NULL
                 ORDER BY attempt_index ASC",
                &[&trajectory_id],
            )
            .await?;
        Ok(rows
            .into_iter()
            .map(|row| row.get("attempt_index"))
            .collect())
    }
    .await;
    crate::telemetry::record_db_query("get_trajectory_attempts", started.elapsed(), result.is_ok());
    result
}

pub async fn get_trajectory_result(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Option<AgentEvent>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let row = conn
            .query_opt(
                "SELECT id, session_id, repo, actor, event_type, summary, evidence, metadata, correlation_id, parent_event_id, trajectory_id, attempt_index, event_role, created_at, summary_level
                 FROM agent_events
                 WHERE trajectory_id = $1
                   AND event_role = 'trajectory_result'
                 ORDER BY created_at ASC
                 LIMIT 1",
                &[&trajectory_id],
            )
            .await?;
        Ok(row.map(row_to_event))
    }
    .await;
    crate::telemetry::record_db_query("get_trajectory_result", started.elapsed(), result.is_ok());
    result
}

pub async fn latest_trajectory_event_for_session(
    pool: &Pool,
    session_id: &str,
) -> Result<Option<AgentEvent>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let row = conn
            .query_opt(
                "SELECT id, session_id, repo, actor, event_type, summary, evidence, metadata, correlation_id, parent_event_id, trajectory_id, attempt_index, event_role, created_at, summary_level
                 FROM agent_events
                 WHERE session_id = $1
                   AND trajectory_id IS NOT NULL
                 ORDER BY created_at DESC, id DESC
                 LIMIT 1",
                &[&session_id],
            )
            .await?;
        Ok(row.map(row_to_event))
    }
    .await;
    crate::telemetry::record_db_query(
        "latest_trajectory_event_for_session",
        started.elapsed(),
        result.is_ok(),
    );
    result
}

/// Wall-clock time of the newest event on a trajectory: the mutation cutoff
/// for context-pack cache freshness. Best-effort; None means no events and
/// therefore no cutoff.
pub async fn latest_trajectory_mutation_at(
    pool: &Pool,
    trajectory_id: Uuid,
) -> Result<Option<chrono::DateTime<chrono::Utc>>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let row = conn
            .query_opt(
                "SELECT max(created_at) AS latest FROM agent_events WHERE trajectory_id = $1",
                &[&trajectory_id],
            )
            .await?;
        Ok(row.and_then(|r| {
            r.try_get::<_, Option<chrono::DateTime<chrono::Utc>>>(0)
                .ok()
                .flatten()
        }))
    }
    .await;
    crate::telemetry::record_db_query(
        "latest_trajectory_mutation_at",
        started.elapsed(),
        result.is_ok(),
    );
    result
}

pub async fn idle_trajectory_ids(
    pool: &Pool,
    idle_timeout_sec: u64,
    limit: i64,
) -> Result<Vec<Uuid>, anyhow::Error> {
    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let rows = conn
            .query(
                "WITH latest AS (
                    SELECT trajectory_id, max(created_at) AS last_event_at
                    FROM agent_events
                    WHERE trajectory_id IS NOT NULL
                    GROUP BY trajectory_id
                )
                SELECT latest.trajectory_id
                FROM latest
                WHERE latest.last_event_at < now() - ($1::text || ' seconds')::interval
                  AND NOT EXISTS (
                      SELECT 1
                      FROM agent_events result
                      WHERE result.trajectory_id = latest.trajectory_id
                        AND result.event_role = 'trajectory_result'
                  )
                ORDER BY latest.last_event_at ASC
                LIMIT $2",
                &[&idle_timeout_sec.to_string(), &limit],
            )
            .await?;
        Ok(rows
            .into_iter()
            .map(|row| row.get("trajectory_id"))
            .collect())
    }
    .await;
    crate::telemetry::record_db_query("idle_trajectory_ids", started.elapsed(), result.is_ok());
    result
}

/// Inspect recent validation and tool-authorization events for a session (or
/// trajectory) to drive deterministic backend escalation without an LLM call.
pub async fn recent_trajectory_signals(
    pool: &Pool,
    session_id: Option<&str>,
    trajectory_id: Option<Uuid>,
) -> Result<(Option<Uuid>, crate::fleet::TrajectorySignals), anyhow::Error> {
    let resolved_tid = match trajectory_id {
        Some(tid) => Some(tid),
        None => match session_id {
            Some(sid) => latest_trajectory_event_for_session(pool, sid)
                .await?
                .and_then(|event| event.trajectory_id),
            None => None,
        },
    };
    if session_id.is_none() && resolved_tid.is_none() {
        return Ok((None, crate::fleet::TrajectorySignals::default()));
    }

    let started = std::time::Instant::now();
    let result = async {
        let conn = pool.get().await?;
        let rows = if let Some(sid) = session_id {
            conn.query(
                "SELECT event_type, metadata
                 FROM agent_events
                 WHERE session_id = $1
                   AND event_type IN (
                       'validation_result',
                       'test_result',
                       'compile_result',
                       'lint_result',
                       'tool_authorization_decision',
                       'stream_loop_detected',
                       'assistant_message',
                       'typesafe_post_turn_judgment',
                       'scope_drift_detected',
                       'user_message'
                   )
                 ORDER BY created_at DESC, id DESC
                 LIMIT 96",
                &[&sid],
            )
            .await?
        } else {
            let tid = resolved_tid.expect("checked above");
            conn.query(
                "SELECT event_type, metadata
                 FROM agent_events
                 WHERE trajectory_id = $1
                   AND event_type IN (
                       'validation_result',
                       'test_result',
                       'compile_result',
                       'lint_result',
                       'tool_authorization_decision',
                       'stream_loop_detected',
                       'assistant_message',
                       'typesafe_post_turn_judgment',
                       'scope_drift_detected',
                       'user_message'
                   )
                 ORDER BY created_at DESC, id DESC
                 LIMIT 96",
                &[&tid],
            )
            .await?
        };

        let events: Vec<(String, serde_json::Value)> = rows
            .into_iter()
            .map(|row| (row.get("event_type"), row.get("metadata")))
            .collect();
        let signals = parse_trajectory_signals(&events);
        Ok((resolved_tid, signals))
    }
    .await;
    crate::telemetry::record_db_query(
        "recent_trajectory_signals",
        started.elapsed(),
        result.is_ok(),
    );
    result
}

/// Bounded-unblock routing state (fleet escalation rules 1-3).
///
/// Events arrive newest-first. The most recent `user_message` event carries
/// the previous turn's `fleet_routing` metadata (served backend, role,
/// escalation reason, and the persisted `signals` snapshot with the
/// cooldown/peer-switch counters). The most recent
/// `typesafe_post_turn_judgment` event carries the previous turn's outcome
/// (`turn_outcome`: stalled/errored vs progressed/completed), which decides
/// whether the Heavy streak advances clean or stalled.
///
/// Absent fields default to 0/false, which keeps old trajectories on the
/// legacy behavior.
pub(crate) fn parse_routing_state(
    events: &[(String, serde_json::Value)],
) -> crate::fleet::TrajectorySignals {
    let mut state = crate::fleet::TrajectorySignals::default();
    let mut saw_request = false;
    // Previous turn outcome, from the newest post-turn judgment at or after
    // the request event. None = unknown (treated as clean for streak
    // purposes only when the request itself is the newest event).
    let mut turn_outcome: Option<String> = None;
    let mut request_accomplished: Option<String> = None;
    for (event_type, metadata) in events {
        if event_type == "typesafe_post_turn_judgment" && !saw_request {
            if turn_outcome.is_none() {
                turn_outcome = metadata
                    .get("turn_outcome")
                    .or_else(|| metadata.pointer("/payload/turn_outcome"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                request_accomplished = metadata
                    .get("request_accomplished")
                    .or_else(|| metadata.pointer("/payload/request_accomplished"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
            }
        }
        if event_type != "user_message" || saw_request {
            continue;
        }
        saw_request = true;
        let Some(fleet) = metadata
            .get("fleet_routing")
            .or_else(|| metadata.pointer("/payload/fleet_routing"))
        else {
            continue;
        };
        let role = fleet
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let backend_id = fleet
            .get("backend_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let reason = fleet
            .get("escalation_reason")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        // Counters carried in the persisted signals snapshot: the streaks
        // count the turns BEFORE the one this request event describes, so
        // seed from them and let the judgment outcome below advance them.
        // Without this seeding a stalled streak maxes at 1 and the retry
        // cap (>= 2) can never fire from parsed state.
        if let Some(prev) = fleet.get("signals") {
            if let Some(cd) = prev
                .get("stepdown_cooldown_turns")
                .and_then(serde_json::Value::as_u64)
            {
                // Decrement: the stamped turn already counted as one of the
                // cooldown turns.
                state.stepdown_cooldown_turns = cd.saturating_sub(1) as u32;
            }
            if prev
                .get("peer_switch_tried")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                state.peer_switch_tried = true;
            }
            if let Some(n) = prev
                .get("consecutive_clean_heavy_turns")
                .and_then(serde_json::Value::as_u64)
            {
                state.consecutive_clean_heavy_turns = n as u32;
            }
            if let Some(n) = prev
                .get("consecutive_stalled_heavy_turns")
                .and_then(serde_json::Value::as_u64)
            {
                state.consecutive_stalled_heavy_turns = n as u32;
            }
        }
        // Peer-switch bookkeeping: the previous turn's own routing reason
        // records that a peer switch was already applied for this streak.
        if reason.contains("same_tier_peer_switch") {
            state.peer_switch_tried = true;
        }
        // Rule 2 reset: the peer switch is an attempt for ONE failure
        // streak, not a trajectory-wide flag. A clean/progressed previous
        // turn resolved the streak, and a step-down from Heavy starts a
        // fresh cycle — both make the trajectory eligible for same-tier
        // peer switching on the next stall. (The step-down marker comes
        // from the previous turn's own routing reason; the progressed
        // judgment comes from the outcome above.)
        let prev_progressed = matches!(
            turn_outcome.as_deref(),
            Some("progressed") | Some("completed_task") | Some("answered_question")
        ) && request_accomplished.as_deref() != Some("not_accomplished");
        if prev_progressed || reason.contains("heavy_step_down") {
            state.peer_switch_tried = false;
        }
        // Lower-tier detection: Coder/Agent roles are the lower tiers that
        // get the peer-switch attempt before Heavy promotion.
        state.lower_tier_backend = matches!(role, "coder" | "agent");
        if !backend_id.is_empty() {
            state.previous_backend_id = Some(backend_id.to_string());
        }
        // Heavy streaks, tri-state per spec 3a/3b. Clean = progressed AND
        // not not_accomplished. Stalled = stalled/errored, or failed per
        // request_accomplished. Everything else (intermediate_tool_hop,
        // unknown) advances neither streak: Heavy simply keeps the turn
        // pending until a genuinely clean or stalled judgment arrives, so
        // the dwell step-down never fires on a mid-work or unverified turn.
        if role == "heavy" {
            state.on_heavy = true;
            let outcome = turn_outcome.as_deref();
            let accomplished = request_accomplished.as_deref();
            let stalled = matches!(outcome, Some("stalled") | Some("errored"));
            let failed = accomplished == Some("not_accomplished");
            let progressed = matches!(
                outcome,
                Some("progressed") | Some("completed_task") | Some("answered_question")
            );
            let terminal = stalled || progressed;
            if stalled {
                state.consecutive_stalled_heavy_turns =
                    state.consecutive_stalled_heavy_turns.saturating_add(1);
                state.consecutive_clean_heavy_turns = 0;
            } else if progressed && !failed {
                state.consecutive_clean_heavy_turns =
                    state.consecutive_clean_heavy_turns.saturating_add(1);
                state.consecutive_stalled_heavy_turns = 0;
            } else if failed && terminal {
                // Spec 3b: "stalled or failed" — a TERMINAL not_accomplished
                // turn advances the stalled (retry-cap) streak. A mid-work
                // intermediate_tool_hop judged not_accomplished is
                // non-terminal and advances neither streak, matching the
                // not_accomplished_streak_ignores_intermediate_tool_hop
                // convention: it cannot trip the retry cap to Critic.
                state.consecutive_stalled_heavy_turns =
                    state.consecutive_stalled_heavy_turns.saturating_add(1);
                state.consecutive_clean_heavy_turns = 0;
            }
        } else {
            state.on_heavy = false;
            state.consecutive_clean_heavy_turns = 0;
            state.consecutive_stalled_heavy_turns = 0;
        }
        break;
    }
    state
}

pub(crate) fn parse_trajectory_signals(
    events: &[(String, serde_json::Value)],
) -> crate::fleet::TrajectorySignals {
    let mut consecutive_validation_failures: u32 = 0;
    let mut validation_streak_open = true;
    let mut policy_denials: u32 = 0;
    let mut degenerate_loops: u32 = 0;
    let mut loop_streak_open = true;
    let mut unverified_claim_open = true;
    let mut unverified_completion_claim = false;
    let mut failed_escalation_open = true;
    let mut signals_failed_escalation = false;
    let mut last_failure_signature: Option<String> = None;
    let mut not_accomplished_streak: u32 = 0;
    let mut accomplished_streak_open = true;
    let mut scope_creep_open = true;
    let mut scope_creep_flagged = false;
    let mut drifted_paths: Vec<String> = Vec::new();
    let mut drift_collection_open = true;

    for (event_type, metadata) in events {
        if event_type == "tool_authorization_decision" {
            let decision = metadata
                .get("decision")
                .or_else(|| metadata.pointer("/tool_authorization/decision"))
                .or_else(|| metadata.pointer("/payload/decision"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if matches!(decision, "deny" | "terminate") {
                policy_denials = policy_denials.saturating_add(1);
            }
            continue;
        }

        if event_type == "stream_loop_detected" {
            if loop_streak_open {
                degenerate_loops = degenerate_loops.saturating_add(1);
                if last_failure_signature.is_none() {
                    last_failure_signature = metadata
                        .get("signature")
                        .or_else(|| metadata.get("kind"))
                        .or_else(|| metadata.pointer("/payload/signature"))
                        .or_else(|| metadata.pointer("/payload/kind"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                }
            }
            continue;
        }

        if event_type == "scope_drift_detected" {
            // Collect drift paths newer than the previous turn boundary:
            // the collection closes at the first user_message (the previous
            // turn's request), so paths from finished turns do not leak
            // into the current nudge. A clean turn also closes it.
            if drift_collection_open && drifted_paths.len() < 5 {
                let paths = metadata
                    .get("drifted_paths")
                    .or_else(|| metadata.pointer("/payload/drifted_paths"))
                    .and_then(serde_json::Value::as_array);
                if let Some(paths) = paths {
                    for p in paths {
                        if let Some(s) = p.as_str() {
                            if !s.is_empty()
                                && !drifted_paths.iter().any(|d| d == s)
                                && drifted_paths.len() < 5
                            {
                                drifted_paths.push(s.to_string());
                            }
                        }
                    }
                }
            }
            continue;
        }

        if event_type == "user_message" {
            // Turn boundary (events arrive newest-first): everything older
            // belongs to the previous turn or earlier — stop collecting.
            drift_collection_open = false;
            continue;
        }

        if event_type == "typesafe_post_turn_judgment" {
            if scope_creep_open {
                let flagged = metadata
                    .get("flag_scope_creep")
                    .or_else(|| metadata.pointer("/payload/flag_scope_creep"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if flagged {
                    scope_creep_flagged = true;
                    if last_failure_signature.is_none() {
                        last_failure_signature =
                            Some("typesafe_scope_creep".to_string());
                    }
                }
                // Most recent judgment decides: true sets the flag, false
                // stops looking so a clean turn clears it.
                scope_creep_open = false;
            }
            if failed_escalation_open {
                let was_escalated = metadata
                    .get("escalated")
                    .or_else(|| metadata.pointer("/payload/escalated"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let outcome = metadata
                    .get("turn_outcome")
                    .or_else(|| metadata.pointer("/payload/turn_outcome"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if was_escalated && matches!(outcome, "stalled" | "errored") {
                    signals_failed_escalation = true;
                }
                failed_escalation_open = false;
            }
            if unverified_claim_open {
                let flagged = metadata
                    .get("flag_unverified_completion")
                    .or_else(|| metadata.pointer("/payload/flag_unverified_completion"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if flagged {
                    unverified_completion_claim = true;
                    if last_failure_signature.is_none() {
                        last_failure_signature =
                            Some("typesafe_unverified_completion_claim".to_string());
                    }
                } else {
                    unverified_claim_open = false;
                }
            }
            if accomplished_streak_open {
                let outcome = metadata
                    .get("turn_outcome")
                    .or_else(|| metadata.pointer("/payload/turn_outcome"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let is_terminal = matches!(
                    outcome,
                    "completed_task" | "answered_question" | "stalled" | "errored"
                );
                if is_terminal {
                    let acc = metadata
                        .get("request_accomplished")
                        .or_else(|| metadata.pointer("/payload/request_accomplished"))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if acc == "not_accomplished" {
                        not_accomplished_streak = not_accomplished_streak.saturating_add(1);
                    } else {
                        accomplished_streak_open = false;
                        not_accomplished_streak = 0;
                    }
                }
            }
            continue;
        }

        if event_type == "assistant_message" {
            let is_anomaly = metadata.get("stream_loop_anomaly").is_some()
                || metadata.pointer("/payload/stream_loop_anomaly").is_some();
            if !is_anomaly {
                loop_streak_open = false;
                unverified_claim_open = false;
                // A healthy assistant turn closes the current window: drift
                // events older than it belong to a resolved turn.
                drift_collection_open = false;
            }
            continue;
        }

        if matches!(
            event_type.as_str(),
            "validation_result" | "test_result" | "compile_result" | "lint_result"
        ) && validation_streak_open
        {
            let passed = metadata
                .get("success")
                .or_else(|| metadata.get("pass"))
                .or_else(|| metadata.pointer("/payload/success"))
                .or_else(|| metadata.pointer("/payload/pass"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if passed {
                validation_streak_open = false;
            } else {
                consecutive_validation_failures = consecutive_validation_failures.saturating_add(1);
                if last_failure_signature.is_none() {
                    last_failure_signature = metadata
                        .get("failure_signature")
                        .or_else(|| metadata.get("signature"))
                        .or_else(|| metadata.get("failure_reason"))
                        .or_else(|| metadata.pointer("/payload/failure_signature"))
                        .or_else(|| metadata.pointer("/payload/signature"))
                        .or_else(|| metadata.pointer("/payload/failure_reason"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty() && *s != "unknown")
                        .map(str::to_string);
                }
            }
        }
    }

    let judge_signals = if unverified_completion_claim {
        Some(crate::typesafe_judge::JudgeEscalationSignals {
            unverified_completion_claim: true,
            summary: Some("prior turn made unverified completion claim".to_string()),
            ..Default::default()
        })
    } else {
        None
    };

    crate::fleet::TrajectorySignals {
        consecutive_validation_failures,
        policy_denials,
        degenerate_loops,
        repeated_tool_calls: 0,
        consecutive_tool_errors: 0,
        judge_signals,
        failed_escalation: signals_failed_escalation,
        last_failure_signature,
        not_accomplished_streak,
        scope_creep_flagged,
        drifted_paths,
        // Bounded-unblock state (rules 1-3) lives in the routing metadata of
        // the request event one turn back; parse_routing_state() fills it.
        ..parse_routing_state(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn parses_failed_escalation_from_escalated_stalled_post_turn() {
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "escalated": true,
                    "turn_outcome": "stalled",
                    "flag_unverified_completion": false,
                }),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(signals.failed_escalation);
    }

    #[test]
    fn no_failed_escalation_when_turn_was_not_escalated() {
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "escalated": false,
                    "turn_outcome": "stalled",
                    "flag_unverified_completion": false,
                }),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(!signals.failed_escalation);
    }

    #[test]
    fn no_failed_escalation_when_escalated_turn_progressed() {
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "escalated": true,
                    "turn_outcome": "progressed",
                    "flag_unverified_completion": false,
                }),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(!signals.failed_escalation);
    }

    #[test]
    fn parses_nested_payload_validation_failures_and_stops_at_pass() {
        let events = vec![
            (
                "test_result".to_string(),
                json!({"repo": "r", "payload": {"success": false, "signature": "cargo_test_fail"}}),
            ),
            (
                "test_result".to_string(),
                json!({"repo": "r", "payload": {"success": false, "signature": "unknown"}}),
            ),
            (
                "validation_result".to_string(),
                json!({"repo": "r", "payload": {"success": true}}),
            ),
            (
                "test_result".to_string(),
                json!({"repo": "r", "payload": {"success": false, "signature": "older_fail"}}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.consecutive_validation_failures, 2);
        assert_eq!(
            signals.last_failure_signature.as_deref(),
            Some("cargo_test_fail")
        );
    }

    #[test]
    fn stream_loop_detected_tracks_streak_and_clears_only_on_healthy_assistant_turn() {
        // An anomaly-tagged assistant_message does NOT clear the degenerate_loop streak.
        let active_loop = vec![
            (
                "assistant_message".to_string(),
                json!({"stream_loop_anomaly": {"kind": "degenerate_loop"}}),
            ),
            (
                "stream_loop_detected".to_string(),
                json!({"kind": "degenerate_loop", "signature": "degenerate_loop:reasoning_block_repeat"}),
            ),
            (
                "test_result".to_string(),
                json!({"payload": {"success": false, "signature": "cargo_test_fail"}}),
            ),
        ];
        let signals = parse_trajectory_signals(&active_loop);
        assert_eq!(signals.degenerate_loops, 1);
        assert_eq!(signals.consecutive_validation_failures, 1);
        assert_eq!(
            signals.last_failure_signature.as_deref(),
            Some("degenerate_loop:reasoning_block_repeat")
        );

        // A newer healthy assistant_message clears degenerate_loops back to 0.
        let recovered = vec![
            ("assistant_message".to_string(), json!({"model": "GLM-5.3-EXL3"})),
            (
                "assistant_message".to_string(),
                json!({"stream_loop_anomaly": {"kind": "degenerate_loop"}}),
            ),
            (
                "stream_loop_detected".to_string(),
                json!({"kind": "degenerate_loop", "signature": "degenerate_loop:reasoning_block_repeat"}),
            ),
        ];
        let cleared = parse_trajectory_signals(&recovered);
        assert_eq!(cleared.degenerate_loops, 0);
    }

    #[test]
    fn typesafe_post_turn_unverified_claim_triggers_until_next_healthy_turn() {
        let flagged = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"flag_unverified_completion": true, "unverified_completion_claim": 0.91}),
            ),
            ("assistant_message".to_string(), json!({"model": "GLM-5.3-Flash"})),
        ];
        let signals = parse_trajectory_signals(&flagged);
        assert!(signals
            .judge_signals
            .as_ref()
            .is_some_and(|j| j.unverified_completion_claim));

        // Once a subsequent assistant turn completes cleanly, unverified claim clears.
        let cleared = vec![
            ("assistant_message".to_string(), json!({"model": "dsv41"})),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"flag_unverified_completion": true}),
            ),
        ];
        let after = parse_trajectory_signals(&cleared);
        assert!(after.judge_signals.is_none());
    }

    #[test]
    fn not_accomplished_streak_counts_consecutive_not_accomplished() {
        // Events are newest-first (ORDER BY created_at DESC).
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "not_accomplished"}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "not_accomplished"}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.not_accomplished_streak, 2);
    }

    #[test]
    fn not_accomplished_streak_resets_on_accomplished() {
        // Newest-first: accomplished (newest) resets the streak.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "accomplished"}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "not_accomplished"}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "not_accomplished"}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.not_accomplished_streak, 0);
    }

    #[test]
    fn not_accomplished_streak_resets_on_partial() {
        // Newest-first: partial (newest) resets the streak.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "partial"}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "completed_task", "request_accomplished": "not_accomplished"}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.not_accomplished_streak, 0);
    }

    #[test]
    fn not_accomplished_streak_ignores_intermediate_tool_hop() {
        // intermediate_tool_hop turns are non-terminal and must not count.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "intermediate_tool_hop", "request_accomplished": "not_accomplished"}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"turn_outcome": "intermediate_tool_hop", "request_accomplished": "not_accomplished"}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.not_accomplished_streak, 0);
    }

    #[test]
    fn not_accomplished_streak_zero_when_field_absent() {
        let events = vec![(
            "typesafe_post_turn_judgment".to_string(),
            json!({"turn_outcome": "completed_task"}),
        )];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.not_accomplished_streak, 0);
    }
}

#[cfg(test)]
mod heavy_streak_tests {
    use super::*;
    use serde_json::json;

    // Events arrive newest-first: the judgment for the previous turn, then
    // the user_message whose fleet_routing served it.
    fn heavy_events(
        outcome: &str,
        accomplished: &str,
        signals: serde_json::Value,
    ) -> Vec<(String, serde_json::Value)> {
        vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "turn_outcome": outcome,
                    "request_accomplished": accomplished,
                }),
            ),
            (
                "user_message".to_string(),
                json!({
                    "fleet_routing": {
                        "role": "heavy",
                        "backend_id": "glm53",
                        "escalation_reason": "",
                        "signals": signals,
                    }
                }),
            ),
        ]
    }

    #[test]
    fn clean_heavy_turn_requires_progressed_and_accomplished() {
        // Spec 3a: progressed + not_accomplished is NOT clean — no
        // step-down eligibility from an unverified turn.
        let events = heavy_events(
            "progressed",
            "not_accomplished",
            json!({"consecutive_clean_heavy_turns": 0, "consecutive_stalled_heavy_turns": 0}),
        );
        let state = parse_routing_state(&events);
        assert_eq!(state.consecutive_clean_heavy_turns, 0);
        assert_eq!(state.consecutive_stalled_heavy_turns, 1);
    }

    #[test]
    fn intermediate_tool_hop_not_accomplished_advances_neither_streak() {
        // Mid-work Heavy turn judged not_accomplished: non-terminal, so it
        // must not trip the retry cap to Critic nor count as clean.
        let events = heavy_events(
            "intermediate_tool_hop",
            "not_accomplished",
            json!({"consecutive_clean_heavy_turns": 0, "consecutive_stalled_heavy_turns": 1}),
        );
        let state = parse_routing_state(&events);
        assert_eq!(state.consecutive_clean_heavy_turns, 0);
        assert_eq!(state.consecutive_stalled_heavy_turns, 1);
    }

    #[test]
    fn terminal_not_accomplished_heavy_turn_advances_stalled_streak() {
        // Spec 3b: a terminal not_accomplished turn is a failure — the
        // retry-cap streak advances from the seeded value.
        let events = heavy_events(
            "progressed",
            "not_accomplished",
            json!({"consecutive_clean_heavy_turns": 1, "consecutive_stalled_heavy_turns": 1}),
        );
        let state = parse_routing_state(&events);
        assert_eq!(state.consecutive_stalled_heavy_turns, 2);
        assert_eq!(state.consecutive_clean_heavy_turns, 0);
    }

    #[test]
    fn stalled_heavy_streak_seeds_from_previous_turn() {
        // Seeding check: two consecutive stalled Heavy turns reach 2 so the
        // retry cap (>= 2) is reachable from parsed state.
        let events = heavy_events(
            "stalled",
            "unjudged",
            json!({"consecutive_clean_heavy_turns": 0, "consecutive_stalled_heavy_turns": 1}),
        );
        let state = parse_routing_state(&events);
        assert_eq!(state.consecutive_stalled_heavy_turns, 2);
    }
}

#[cfg(test)]
mod pr18_regression_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn completed_task_enum_counts_as_clean_heavy_turn() {
        // Bug 2: the judge emits "completed_task"/"answered_question", never
        // "completed" — those terminal outcomes must advance the clean
        // streak (dwell step-down eligibility).
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "turn_outcome": "completed_task",
                    "request_accomplished": "accomplished",
                }),
            ),
            (
                "user_message".to_string(),
                json!({
                    "fleet_routing": {
                        "role": "heavy",
                        "backend_id": "glm53",
                        "escalation_reason": "",
                        "signals": {
                            "consecutive_clean_heavy_turns": 0,
                            "consecutive_stalled_heavy_turns": 1,
                        },
                    }
                }),
            ),
        ];
        let state = parse_routing_state(&events);
        assert_eq!(state.consecutive_clean_heavy_turns, 1);
        assert_eq!(state.consecutive_stalled_heavy_turns, 0);
    }

    #[test]
    fn clean_turn_resets_peer_switch_tried() {
        // Bug 3: a clean/progressed turn resolves the failure streak, so
        // the trajectory must be eligible for same-tier peer switching on
        // the next stall — peer_switch_tried resets to false.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "turn_outcome": "progressed",
                    "request_accomplished": "accomplished",
                }),
            ),
            (
                "user_message".to_string(),
                json!({
                    "fleet_routing": {
                        "role": "agent",
                        "backend_id": "qwen4-35b",
                        "escalation_reason": "same_tier_peer_switch",
                        "signals": {
                            "peer_switch_tried": true,
                        },
                    }
                }),
            ),
        ];
        let state = parse_routing_state(&events);
        assert!(!state.peer_switch_tried);
    }

    #[test]
    fn heavy_step_down_resets_peer_switch_tried() {
        // Bug 3 counterpart: stepping down from Heavy starts a fresh cycle.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "turn_outcome": "progressed",
                    "request_accomplished": "accomplished",
                }),
            ),
            (
                "user_message".to_string(),
                json!({
                    "fleet_routing": {
                        "role": "coder",
                        "backend_id": "glm205",
                        "escalation_reason": "heavy_step_down:cooldown=2",
                        "signals": {
                            "peer_switch_tried": true,
                        },
                    }
                }),
            ),
        ];
        let state = parse_routing_state(&events);
        assert!(!state.peer_switch_tried);
    }

    #[test]
    fn failed_streak_keeps_peer_switch_tried() {
        // No false reset: a stalled turn must NOT re-enable the peer switch
        // for the same streak.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({
                    "turn_outcome": "stalled",
                    "request_accomplished": "unjudged",
                }),
            ),
            (
                "user_message".to_string(),
                json!({
                    "fleet_routing": {
                        "role": "agent",
                        "backend_id": "qwen4-35b",
                        "escalation_reason": "same_tier_peer_switch",
                        "signals": {
                            "peer_switch_tried": true,
                        },
                    }
                }),
            ),
        ];
        let state = parse_routing_state(&events);
        assert!(state.peer_switch_tried);
    }
}

#[cfg(test)]
mod scope_creep_signal_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn newest_scope_creep_judgment_sets_flag() {
        // Test 1: the newest judgment with flag_scope_creep = true sets
        // scope_creep_flagged.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"flag_scope_creep": true}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(signals.scope_creep_flagged);
    }

    #[test]
    fn clean_judgment_clears_scope_creep_flag() {
        // Test 2: the newest judgment with flag_scope_creep = false clears
        // the flag even when an older judgment flagged it.
        let events = vec![
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"flag_scope_creep": false}),
            ),
            (
                "typesafe_post_turn_judgment".to_string(),
                json!({"flag_scope_creep": true}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(!signals.scope_creep_flagged);
    }

    #[test]
    fn scope_drift_populates_and_dedupes_capped_paths() {
        // Test 3a: scope_drift_detected events populate drifted_paths,
        // deduped, capped at 5.
        let events = vec![
            (
                "scope_drift_detected".to_string(),
                json!({"drifted_paths": ["a.rs", "b.rs", "a.rs"]}),
            ),
            (
                "scope_drift_detected".to_string(),
                json!({"drifted_paths": ["c.rs", "d.rs", "e.rs", "f.rs"]}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(
            signals.drifted_paths,
            vec![
                "a.rs".to_string(),
                "b.rs".to_string(),
                "c.rs".to_string(),
                "d.rs".to_string(),
                "e.rs".to_string()
            ]
        );
    }

    #[test]
    fn scope_drift_clears_after_subsequent_clean_turn() {
        // Test 3b: a healthy assistant turn after the drift closes the
        // collection window — older drift events do not re-populate.
        let events = vec![
            (
                "assistant_message".to_string(),
                json!({"model_name": "m"}),
            ),
            (
                "scope_drift_detected".to_string(),
                json!({"drifted_paths": ["a.rs"]}),
            ),
            (
                "user_message".to_string(),
                json!({"fleet_routing": {}}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert!(signals.drifted_paths.is_empty());
    }

    #[test]
    fn scope_drift_before_turn_boundary_still_counts() {
        // Positive control for the boundary: drift events newer than any
        // user_message/assistant turn populate the paths.
        let events = vec![
            (
                "scope_drift_detected".to_string(),
                json!({"drifted_paths": ["x.rs"]}),
            ),
            (
                "user_message".to_string(),
                json!({"fleet_routing": {}}),
            ),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.drifted_paths, vec!["x.rs".to_string()]);
        assert_eq!(signals.consecutive_validation_failures, 0);
    }

    #[test]
    fn user_messages_never_count_as_validation_failures() {
        // Regression test: `user_message` events are fetched for turn boundaries
        // and routing state and must not fall through to the validation-streak
        // counter (which previously incremented consecutive_validation_failures
        // on every turn).
        let events = vec![
            ("user_message".to_string(), json!({"fleet_routing": {}})),
            ("assistant_message".to_string(), json!({"model_name": "m"})),
            ("user_message".to_string(), json!({"fleet_routing": {}})),
            ("assistant_message".to_string(), json!({"model_name": "m"})),
            ("user_message".to_string(), json!({"fleet_routing": {}})),
            ("user_message".to_string(), json!({"fleet_routing": {}})),
            ("user_message".to_string(), json!({"fleet_routing": {}})),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.consecutive_validation_failures, 0);
    }

    #[test]
    fn unknown_event_types_do_not_increment_validation_failures() {
        // Defense in depth: only explicit validation event types may advance
        // consecutive_validation_failures.
        let events = vec![
            ("future_diagnostic_event".to_string(), json!({"info": "x"})),
            ("test_result".to_string(), json!({"success": false})),
            ("user_message".to_string(), json!({"fleet_routing": {}})),
            ("compile_result".to_string(), json!({"success": false})),
            ("validation_result".to_string(), json!({"success": true})),
            ("lint_result".to_string(), json!({"success": false})),
        ];
        let signals = parse_trajectory_signals(&events);
        assert_eq!(signals.consecutive_validation_failures, 2);
    }
}
