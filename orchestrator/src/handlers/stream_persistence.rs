use crate::db;
use std::sync::Arc;
use uuid::Uuid;
use crate::event_capture::{
    capture_tool_results_background, persist_exchange_with_metadata, persist_model_response_event,
};
use crate::execution_feedback::CapturedToolResult;
pub(crate) use crate::handlers_stream_persistence_types::{
    StreamCompletionPersistence, StreamResponseFormat,
};
use crate::loop_guard::StreamLoopAnomaly;
use crate::sse::{
    extract_assistant_from_anthropic_sse, extract_assistant_from_sse,
    extract_token_usage_from_anthropic_sse, extract_token_usage_from_sse,
    optional_token_usage_from_sse,
};
use crate::state::{AppState, AppendEventRequest};
use crate::telemetry;

pub(crate) async fn persist_stream_loop_event(
    state: &AppState,
    session_id: Option<&str>,
    repo: &str,
    trajectory: Option<crate::trajectory::TrajectoryContext>,
    request_event_id: Option<uuid::Uuid>,
    correlation_id: Option<uuid::Uuid>,
    anomaly: &StreamLoopAnomaly,
) {
    let Some(session_id) = session_id else {
        return;
    };
    let summary: String = format!("{}: {} ({})", anomaly.kind, anomaly.reason, anomaly.detail)
        .chars()
        .take(500)
        .collect();
    let req = AppendEventRequest {
        session_id: session_id.to_string(),
        repo: repo.to_string(),
        actor: Some("orchestrator".to_string()),
        event_type: "stream_loop_detected".to_string(),
        summary,
        evidence: None,
        metadata: serde_json::to_value(anomaly).ok(),
        correlation_id: trajectory.map(|t| t.trajectory_id).or(correlation_id),
        parent_event_id: request_event_id,
        trajectory_id: trajectory.map(|t| t.trajectory_id),
        attempt_index: trajectory.map(|t| t.attempt_index),
        // Same all-or-nothing lineage invariant as scope_drift_detected.
        event_role: trajectory.map(|_| "tool_call".to_string()),
        task: None,
        error_type: Some(anomaly.kind.clone()),
        error_description: Some(anomaly.detail.clone()),
    };
    if let Err(e) = db::append_event_from_request(
        &state.pool,
        state.embedder.as_deref(),
        state.qdrant_url.as_deref(),
        &req,
    )
    .await
    {
        tracing::warn!(repo, "failed to persist stream_loop_detected event: {e}");
    }
}

pub(crate) async fn persist_stream_completion(completion: StreamCompletionPersistence) {
    let mut capture = completion.capture.clone();
    capture.response_status = Some(axum::http::StatusCode::OK.as_u16() as i32);
    capture.response_headers = Some(serde_json::json!({"content-type": ["text/event-stream"]}));
    capture.raw_response_body = Some(completion.raw_bytes.clone());
    crate::client_capture::record_best_effort(completion.state.capture_pool.as_ref(), capture)
        .await;

    let raw = String::from_utf8_lossy(&completion.raw_bytes);
    let usage = match completion.response_format {
        StreamResponseFormat::ChatCompletions => extract_token_usage_from_sse(&raw),
        StreamResponseFormat::AnthropicMessages => extract_token_usage_from_anthropic_sse(&raw),
    };
    telemetry::record_tokens(
        &completion.state.metrics,
        &usage,
        &completion.state.default_model,
    );
    if !usage.is_empty() {
        if let Err(e) = db::record_token_usage(
            &completion.state.pool,
            &completion.requested_model,
            &completion.state.default_model,
            &completion.namespace,
            &completion.repo,
            &usage,
        )
        .await
        {
            tracing::warn!("failed to record token usage: {e}");
        }
    }

    let assistant_content = match completion.response_format {
        StreamResponseFormat::ChatCompletions => extract_assistant_from_sse(&raw),
        StreamResponseFormat::AnthropicMessages => extract_assistant_from_anthropic_sse(&raw),
    };
    // Tool results live in the incoming request's messages (role=tool /
    // type=tool_result), never in the SSE response, which only carries
    // tool_calls deltas. Scan only the newest turn to avoid re-inserting
    // prior tool_results as new events on every turn (O(N²) growth).
    let tool_results = completion
        .capture
        .parsed_request_body
        .as_ref()
        .map(crate::execution_feedback::tool_results_from_request)
        .filter(|results| !results.is_empty())
        .unwrap_or_else(|| crate::execution_feedback::tool_results_from_sse(&raw));
    if let (Some(session_id), Some(trajectory)) =
        (completion.session_id.as_deref(), completion.trajectory)
    {
        persist_stream_trajectory_response(
            &completion,
            session_id,
            trajectory,
            &raw,
            &assistant_content,
            tool_results,
        )
        .await;
    } else {
        persist_stream_exchange(&completion, &assistant_content, tool_results).await;
    }

    if completion.loop_anomaly.is_none() {
        spawn_typesafe_post_turn_evaluation(&completion, &raw, &assistant_content);
        spawn_tool_result_evaluation(&completion, &assistant_content);
        spawn_scope_drift_persistence(&completion, &assistant_content);
    }
}

/// Mid-stream scope-drift detection, finalized once the stream closes: flags
/// content that references file paths absent from the entire request history.
/// Detection only — the drift signal feeds the next pre-route, never aborts.
fn spawn_scope_drift_persistence(
    completion: &StreamCompletionPersistence,
    assistant_content: &str,
) {
    let is_anthropic = matches!(
        completion.response_format,
        StreamResponseFormat::AnthropicMessages
    );
    let Some(payload) = completion.capture.parsed_request_body.as_ref() else {
        return;
    };
    let mut watchdog = crate::scope_drift::ScopeDriftWatchdog::from_payload(payload, is_anthropic);
    if watchdog.ingest_content(assistant_content).is_none() {
        return;
    }
    let Some(drift) = watchdog.drift() else {
        return;
    };
    let Some(session_id) = completion.session_id.clone() else {
        return;
    };
    let state = completion.state.clone();
    let repo = completion.repo.clone();
    let task = completion.task.clone();
    let trajectory = completion.trajectory;
    let drifted = drift.drifted_paths;
    tokio::spawn(async move {
        let trajectory_id = trajectory.map(|t| t.trajectory_id);
        let req = AppendEventRequest {
            session_id,
            repo,
            actor: Some("orchestrator".to_string()),
            event_type: "scope_drift_detected".to_string(),
            summary: format!(
                "response referenced {} path(s) absent from request history: {}",
                drifted.len(),
                drifted.join(", ")
            ),
            evidence: None,
            metadata: Some(serde_json::json!({
                "drifted_paths": drifted,
                "chars_observed": drift.chars_observed,
            })),
            correlation_id: trajectory_id,
            parent_event_id: None,
            trajectory_id,
            attempt_index: trajectory.map(|t| t.attempt_index),
            // Lineage fields are all-or-nothing (append_event_from_request):
            // a drift event carrying trajectory_id + attempt_index must also
            // carry its event_role, or the insert is rejected. Deploy-and-prove
            // in the isolated sandbox caught this — no scope_drift_detected
            // event ever persisted when trajectory context existed.
            event_role: trajectory.map(|_| "tool_call".to_string()),
            task: Some(task),
            error_type: None,
            error_description: None,
        };
        if let Err(e) = db::append_event_from_request(
            &state.pool,
            state.embedder.as_deref(),
            state.qdrant_url.as_deref(),
            &req,
        )
        .await
        {
            tracing::warn!("failed to persist scope_drift_detected event: {e}");
        }
    });
}

/// Background per-tool-result judgment: runs whenever the finalized turn's
/// history carries tool outputs, judging the newest result and persisting a
/// trajectory signal when it contradicts the assistant's approach.
fn spawn_tool_result_evaluation(
    completion: &StreamCompletionPersistence,
    assistant_content: &str,
) {
    let Some(judge) = completion.state.typesafe_judge.clone() else {
        return;
    };
    if !judge.post_turn_enabled(&completion.repo) {
        return;
    }
    let is_anthropic = matches!(
        completion.response_format,
        StreamResponseFormat::AnthropicMessages
    );
    let tool_outputs = crate::typesafe_judge::extract_recent_tool_outputs(
        completion.capture.parsed_request_body.as_ref(),
        is_anthropic,
    );
    if tool_outputs.is_empty() {
        return;
    }
    let endpoint = if is_anthropic {
        "messages".to_string()
    } else {
        "chat/completions".to_string()
    };
    let state = completion.state.clone();
    let exchange_id = completion.capture.exchange_id;
    let attempt_id = completion.capture.attempt_id;
    let session_id = completion.session_id.clone();
    let trajectory = completion.trajectory;
    let repo = completion.repo.clone();
    let user_content = completion.user_content.clone();
    let assistant_content = assistant_content.to_string();
    let tool_outputs = std::sync::Arc::new(tool_outputs);

    tokio::spawn(async move {
        let trajectory_id = trajectory.map(|t| t.trajectory_id);
        let Ok(decision) = judge
            .evaluate_tool_result(
                state.capture_pool.as_ref(),
                crate::typesafe_judge::ToolResultContext {
                    exchange_id,
                    attempt_id,
                    session_id: session_id.as_deref(),
                    trajectory_id,
                    repo: &repo,
                    endpoint: &endpoint,
                    user_content: &user_content,
                    assistant_content: &assistant_content,
                    tool_outputs: &tool_outputs,
                },
            )
            .await
        else {
            return;
        };
        if decision.decision_taken == "tool_result_suggests_wrong_path" {
            if let Some(sid) = session_id {
                let req = AppendEventRequest {
                    session_id: sid,
                    repo: repo.clone(),
                    actor: Some("orchestrator".to_string()),
                    event_type: "typesafe_tool_result_judgment".to_string(),
                    summary: format!(
                        "tool result contradicts the assistant's approach (p_wrong={:.2}, resolved={:.2})",
                        decision.suggests_wrong_path.unwrap_or(0.0),
                        decision.resolved_intent.unwrap_or(0.0),
                    ),
                    evidence: None,
                    metadata: Some(serde_json::json!({
                        "result_suggests_wrong_path": decision.suggests_wrong_path,
                        "result_resolved_intent": decision.resolved_intent,
                        "result_actionable": decision.actionable,
                    })),
                    correlation_id: trajectory_id,
                    parent_event_id: None,
                    trajectory_id,
                    attempt_index: trajectory.map(|t| t.attempt_index),
                    event_role: trajectory_id.as_ref().map(|_| "judgment".to_string()),
                    task: None,
                    error_type: None,
                    error_description: None,
                };
                if let Err(e) = db::append_event_from_request(
                    &state.pool,
                    state.embedder.as_deref(),
                    state.qdrant_url.as_deref(),
                    &req,
                )
                .await
                {
                    tracing::warn!(
                        repo,
                        "failed to persist typesafe_tool_result_judgment event: {e}"
                    );
                }
            }
        }
    });
}

fn spawn_typesafe_post_turn_evaluation(
    completion: &StreamCompletionPersistence,
    raw: &str,
    assistant_content: &str,
) {
    let Some(judge) = completion.state.typesafe_judge.clone() else {
        return;
    };
    if !judge.post_turn_enabled(&completion.repo) {
        return;
    }
    let is_anthropic = matches!(
        completion.response_format,
        StreamResponseFormat::AnthropicMessages
    );
    let endpoint = if is_anthropic {
        "messages".to_string()
    } else {
        "chat/completions".to_string()
    };
    let tool_outputs = crate::typesafe_judge::extract_recent_tool_outputs(
        completion.capture.parsed_request_body.as_ref(),
        is_anthropic,
    );
    let reasoning_tail =
        crate::typesafe_judge::extract_reasoning_tail_from_sse(raw, is_anthropic, 1200);
    // Reasoning models (glm205/glm53) put the actual output in
    // reasoning_content with empty content; OpenJev judges only
    // `assistant_response` (same as the non-streaming spawn — swarm review).
    let assistant_content_owned: String;
    let assistant_content = if assistant_content.trim().is_empty() && !reasoning_tail.is_empty() {
        assistant_content_owned = reasoning_tail.clone();
        assistant_content_owned.as_str()
    } else {
        assistant_content
    };
    let stop_reason = crate::sse::optional_stop_reason_from_sse(raw);
    let fleet_meta = completion
        .request_metadata
        .as_ref()
        .and_then(|m| m.get("fleet_routing"));
    let backend_id = fleet_meta
        .and_then(|f| f.get("backend_id"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let model = fleet_meta
        .and_then(|f| f.get("model"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(&completion.state.default_model)
        .to_string();
    let escalated = fleet_meta
        .and_then(|f| f.get("escalated"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let state = completion.state.clone();
    let exchange_id = completion.capture.exchange_id;
    let attempt_id = completion.capture.attempt_id;
    let session_id = completion.session_id.clone();
    let trajectory = completion.trajectory;
    let request_event_id = completion.request_event_id;
    let correlation_id = completion.correlation_id;
    let repo = completion.repo.clone();
    let user_content = completion.user_content.clone();
    let assistant_content = assistant_content.to_string();

    tokio::spawn(async move {
        let trajectory_id = trajectory.map(|t| t.trajectory_id);
        let Ok(decision) = judge
            .evaluate_post_turn(
                state.capture_pool.as_ref(),
                crate::typesafe_judge::PostTurnContext {
                    exchange_id,
                    attempt_id,
                    session_id: session_id.as_deref(),
                    trajectory_id,
                    repo: &repo,
                    endpoint: &endpoint,
                    user_content: &user_content,
                    assistant_content: &assistant_content,
                    reasoning_tail: &reasoning_tail,
                    tool_outputs: &tool_outputs,
                    stop_reason: stop_reason.as_deref(),
                    backend_id: &backend_id,
                    model: &model,
                    escalated,
                },
            )
            .await
        else {
            return;
        };

        if let Some(sid) = session_id {
            let summary = if decision.flag_unverified_completion {
                format!(
                    "typesafe post-turn flagged unverified completion claim (p={:.2}, outcome={})",
                    decision.unverified_completion_claim.unwrap_or(0.0),
                    decision.turn_outcome.as_deref().unwrap_or("unknown"),
                )
            } else {
                format!(
                    "typesafe post-turn judgment (outcome={}, accomplished={})",
                    decision.turn_outcome.as_deref().unwrap_or("unknown"),
                    decision.request_accomplished.as_deref().unwrap_or("unjudged"),
                )
            };
            let req = AppendEventRequest {
                session_id: sid,
                repo: repo.clone(),
                actor: Some("orchestrator".to_string()),
                event_type: "typesafe_post_turn_judgment".to_string(),
                summary,
                evidence: None,
                metadata: Some(serde_json::json!({
                    "turn_outcome": decision.turn_outcome,
                    "verification_passed": decision.verification_passed,
                    "unverified_completion_claim": decision.unverified_completion_claim,
                    "flag_unverified_completion": decision.flag_unverified_completion,
                    "request_accomplished": decision.request_accomplished,
                    "request_accomplished_probability": decision.request_accomplished_probability,
                    "escalated": escalated,
                    // Objective items 5b+6: the simple verdict + reason, and
                    // the routing decision this judgment evaluates, so the
                    // judgment links to the request it judged.
                    "verdict": crate::typesafe_judge::openjev_shadow::post_turn_verdict(&decision).0,
                    "verdict_reason": crate::typesafe_judge::openjev_shadow::post_turn_verdict(&decision).1,
                    "judged_backend_id": backend_id,
                    "judged_model": model,
                })),
                    correlation_id: trajectory_id.or(correlation_id),
                    parent_event_id: request_event_id,
                    trajectory_id,
                    attempt_index: trajectory.map(|t| t.attempt_index),
                    event_role: Some("judgment".to_string()),
                    task: None,
                    error_type: None,
                    error_description: None,
                };
                if let Err(e) = db::append_event_from_request(
                &state.pool,
                state.embedder.as_deref(),
                state.qdrant_url.as_deref(),
                &req,
            )
            .await
            {
                tracing::warn!(
                    repo,
                    "failed to persist typesafe_post_turn_judgment event: {e}"
                );
            }
        }
    });
}

async fn persist_stream_trajectory_response(
    completion: &StreamCompletionPersistence,
    session_id: &str,
    trajectory: crate::trajectory::TrajectoryContext,
    raw: &str,
    assistant_content: &str,
    tool_results: Vec<CapturedToolResult>,
) {
    let (input_tokens, output_tokens) = optional_token_usage_from_sse(raw);
    let mut metadata = crate::trajectory::model_response_metadata(
        &completion.state.default_model,
        "litellm",
        input_tokens,
        output_tokens,
        Some(completion.started.elapsed().as_millis() as i64),
        crate::sse::optional_stop_reason_from_sse(raw),
        completion.request_metadata.clone(),
        completion.context_pack_id,
        Some(trajectory),
    );
    if let Some(ref anomaly) = completion.loop_anomaly {
        if let Some(obj) = metadata.as_object_mut() {
            if let Ok(val) = serde_json::to_value(anomaly) {
                obj.insert("stream_loop_anomaly".to_string(), val);
            }
        }
    }
    // Objective item 6: carry the routing decision (backend, role, reason,
    // score, identity) onto the assistant event so one row answers "which
    // model, why, how fast, how many tokens" without a join.
    if let Some(obj) = metadata.as_object_mut() {
        if let Some(fleet) = completion
            .request_metadata
            .as_ref()
            .and_then(|m| m.get("fleet_routing"))
        {
            obj.insert("fleet_routing".to_string(), fleet.clone());
        }
    }
    let assistant_event_id = persist_model_response_event(
        &completion.state,
        session_id,
        &completion.repo,
        assistant_content,
        metadata,
        trajectory,
        completion.request_event_id,
    )
    .await;
    capture_tool_results_background(
        completion.state.clone(),
        session_id.to_string(),
        completion.repo.clone(),
        completion.task.clone(),
        trajectory.trajectory_id,
        assistant_event_id,
        Some(trajectory),
        tool_results,
    );
}

async fn persist_stream_exchange(
    completion: &StreamCompletionPersistence,
    assistant_content: &str,
    tool_results: Vec<CapturedToolResult>,
) {
    match db::find_or_create_session(
        &completion.state.pool,
        &completion.repo,
        &completion.task,
        "agent",
    )
    .await
    {
        Ok(sid) => {
            let request_metadata = match completion.response_format {
                StreamResponseFormat::ChatCompletions => completion.request_metadata.clone(),
                StreamResponseFormat::AnthropicMessages => None,
            };
            let assistant_metadata = completion.loop_anomaly.as_ref().and_then(|anomaly| {
                serde_json::to_value(anomaly)
                    .ok()
                    .map(|val| serde_json::json!({ "stream_loop_anomaly": val }))
            });
            let assistant_event_id = persist_exchange_with_metadata(
                &completion.state,
                &sid,
                &completion.repo,
                &completion.user_content,
                assistant_content,
                completion.correlation_id,
                request_metadata,
                assistant_metadata,
            )
            .await;
            if let Some(correlation_id) = completion.correlation_id {
                capture_tool_results_background(
                    completion.state.clone(),
                    sid,
                    completion.repo.clone(),
                    completion.task.clone(),
                    correlation_id,
                    assistant_event_id,
                    None,
                    tool_results,
                );
            }
        }
        Err(e) => tracing::warn!("stream: find_or_create_session failed: {e}"),
    }
}
/// Post-turn evaluation for NON-STREAMING completions (objective item 5b):
/// the streaming path spawns this in `finalize_openai_stream_completion`,
/// but `persist_openai_trajectory_response` / `persist_anthropic_trajectory_response`
/// never did, so swarm tasks that don't stream got no judgment. Shares the
/// evaluate + verdict-persist logic shape with the streaming spawn; reads
/// routing identity from `request_metadata.fleet_routing`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_nonstreaming_post_turn_evaluation(
    state: &Arc<AppState>,
    session_id: Option<&str>,
    trajectory_id: Option<Uuid>,
    attempt_index: Option<i32>,
    request_event_id: Option<Uuid>,
    correlation_id: Option<Uuid>,
    repo: &str,
    user_content: &str,
    assistant_content: &str,
    val: &serde_json::Value,
    is_anthropic: bool,
    request_metadata: Option<&serde_json::Value>,
    parsed_request_body: Option<&serde_json::Value>,
) {
    let Some(judge) = state.typesafe_judge.clone() else {
        return;
    };
    if !judge.post_turn_enabled(repo) {
        return;
    }
    let endpoint = if is_anthropic {
        "messages"
    } else {
        "chat/completions"
    };
    // Swarm review: real tool outputs (not None) and the response's own
    // reasoning tail — reasoning models keep their text in reasoning_content,
    // so without this the judge evaluated an empty response.
    let tool_outputs = crate::typesafe_judge::extract_recent_tool_outputs(
        parsed_request_body,
        is_anthropic,
    );
    let reasoning_tail = crate::typesafe_judge::extract_reasoning_tail_from_value(
        val,
        is_anthropic,
        1200,
    );
    // Reasoning models (glm205/glm53) put the actual output in
    // reasoning_content with empty content. OpenJev judges only
    // `assistant_response` — reasoning_excerpt alone is scored as
    // "stalled" (verified by direct OpenJev probe), so the reasoning text
    // doubles as the response when content is empty.
    let assistant_content_owned: String;
    let assistant_content = if assistant_content.trim().is_empty() && !reasoning_tail.is_empty() {
        assistant_content_owned = reasoning_tail.clone();
        assistant_content_owned.as_str()
    } else {
        assistant_content
    };
    let stop_reason = crate::trajectory::model_finish_reason(val);
    let fleet_meta = request_metadata.as_ref().and_then(|m| m.get("fleet_routing"));
    let backend_id = fleet_meta
        .and_then(|f| f.get("backend_id"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let model = fleet_meta
        .and_then(|f| f.get("model"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(&state.default_model)
        .to_string();
    let escalated = fleet_meta
        .and_then(|f| f.get("escalated"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let state = state.clone();
    let repo = repo.to_string();
    let user_content = user_content.to_string();
    let assistant_content = assistant_content.to_string();
    let session_id = session_id.map(str::to_string);

    tokio::spawn(async move {
        let exchange_id = Uuid::new_v4();
        let Ok(decision) = judge
            .evaluate_post_turn(
                state.capture_pool.as_ref(),
                crate::typesafe_judge::PostTurnContext {
                    exchange_id,
                    attempt_id: None,
                    session_id: session_id.as_deref(),
                    trajectory_id,
                    repo: &repo,
                    endpoint,
                    user_content: &user_content,
                    assistant_content: &assistant_content,
                    reasoning_tail: &reasoning_tail,
                    tool_outputs: &tool_outputs,
                    stop_reason: stop_reason.as_deref(),
                    backend_id: &backend_id,
                    model: &model,
                    escalated,
                },
            )
            .await
        else {
            return;
        };
        let Some(sid) = session_id else { return };
        let (verdict, verdict_reason) = crate::typesafe_judge::openjev_shadow::post_turn_verdict(&decision);
        let repo_for_log = repo.clone();
        let summary = format!(
            "non-streaming post-turn judgment (verdict={verdict}, outcome={}, accomplished={})",
            decision.turn_outcome.as_deref().unwrap_or("unknown"),
            decision.request_accomplished.as_deref().unwrap_or("unjudged"),
        );
        let req = AppendEventRequest {
            session_id: sid,
            repo,
            actor: Some("orchestrator".to_string()),
            event_type: "typesafe_post_turn_judgment".to_string(),
            summary,
            evidence: None,
            metadata: Some(serde_json::json!({
                "turn_outcome": decision.turn_outcome,
                "verification_passed": decision.verification_passed,
                "request_accomplished": decision.request_accomplished,
                "request_accomplished_probability": decision.request_accomplished_probability,
                "escalated": escalated,
                "verdict": verdict,
                "verdict_reason": verdict_reason,
                "judged_backend_id": backend_id,
                "judged_model": model,
                "judgment_source": "non_streaming",
            })),
            correlation_id: trajectory_id.or(correlation_id),
            parent_event_id: request_event_id,
            trajectory_id,
            attempt_index,
            event_role: Some("judgment".to_string()),
            task: None,
            error_type: None,
            error_description: None,
        };
        if let Err(e) = db::append_event_from_request(
            &state.pool,
            state.embedder.as_deref(),
            state.qdrant_url.as_deref(),
            &req,
        )
        .await
        {
            tracing::warn!("failed to persist non-streaming post-turn judgment for {repo_for_log}: {e}");
        }
    });
}
