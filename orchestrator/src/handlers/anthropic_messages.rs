use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::Value;
use std::sync::Arc;

use crate::anthropic;
use crate::auth::{authenticate, check_rate_limit};
use crate::handlers_anthropic_completion::handle_anthropic_non_streaming;
use crate::handlers_context::pack_context_into_anthropic_req;
use crate::handlers_litellm_attempt::prepare_litellm_attempt;
use crate::handlers_request::HandlerRequestScope;
use crate::handlers_request_preparation::prepare_anthropic_litellm_request;
use crate::handlers_streaming::handle_streaming_anthropic;
use crate::handlers_trajectory::{find_or_create_capture_session, persist_then_check_abort};
use crate::local_reasoning::local_reasoning_selection;
use crate::proxy_support::{baseline_arm_selection, litellm_route, merge_request_metadata};
use crate::request_policy::{
    classify_and_derive_request_policy, maybe_anthropic_live_policy_response,
};
use crate::state::AppState;
use crate::telemetry;

// ── Anthropic /v1/messages ──────────────────────────────────────

#[tracing::instrument(name = "handler.messages", skip(state, headers, body))]
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let raw_client_body = body.to_vec();
    let mut capture =
        crate::client_capture::RawHttpCapture::new("messages", &headers, raw_client_body.clone());
    let payload: Value = match serde_json::from_slice(&raw_client_body) {
        Ok(payload) => payload,
        Err(e) => {
            let body = anthropic::error_value(
                "invalid_request_error",
                format!("invalid JSON request body: {e}"),
            );
            crate::client_capture::record_response_best_effort(
                state.capture_pool.as_ref(),
                capture,
                StatusCode::BAD_REQUEST,
                "application/json",
                crate::client_capture::to_json_bytes(&body),
            )
            .await;
            return anthropic::error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid JSON request body: {e}"),
            );
        }
    };
    capture.parsed_request_body = Some(payload.clone());
    let Some((caller_token, namespace)) = authenticate(&state, &headers) else {
        let body = anthropic::error_value("authentication_error", "invalid or missing API key");
        crate::client_capture::record_response_best_effort(
            state.capture_pool.as_ref(),
            capture,
            StatusCode::UNAUTHORIZED,
            "application/json",
            crate::client_capture::to_json_bytes(&body),
        )
        .await;
        return anthropic::error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid or missing API key",
        );
    };
    if let Some(response) = check_rate_limit(&state, &caller_token) {
        return response;
    }

    let is_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let scope = HandlerRequestScope::from_headers(&headers, namespace, &state.default_task);
    let namespace = scope.namespace.clone();
    let repo = scope.repo.clone();
    let task = scope.task.clone();
    tracing::info!(repo = %repo, task = %task, endpoint = "messages", "routing request");
    scope.apply_to_capture(&mut capture);

    let user_content = anthropic::extract_user_content_from_anthropic(&payload);
    if let Some(response) =
        maybe_anthropic_live_policy_response(&state, &repo, &namespace, &user_content)
    {
        return response;
    }
    let baseline_arm = match baseline_arm_selection(&headers) {
        Ok(arm) => arm,
        Err(e) => {
            let body = anthropic::error_value(
                "invalid_request_error",
                format!("invalid baseline arm: {e}"),
            );
            return (StatusCode::BAD_REQUEST, axum::Json(body)).into_response();
        }
    };
    let reasoning_selection = local_reasoning_selection(&headers, &payload);
    let model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.default_model)
        .to_string();

    let route = litellm_route(&state, &namespace, Some(&model));
    // Stay in Anthropic format — no translation.
    let mut req =
        prepare_anthropic_litellm_request(payload, &route.routed_model, reasoning_selection);
    let session_id = find_or_create_capture_session(&state, &repo, &task).await;
    let (request_classification, mut request_policy) = classify_and_derive_request_policy(
        &repo,
        session_id.as_deref().unwrap_or("unknown"),
        &user_content,
        state.capture_pool.is_some(),
    );
    let classification_routing_metadata = if state.classification_routing_enabled {
        crate::request_classification::classification_model_override(
            request_classification.recommended_route,
            state.route_model_small.as_deref(),
            state.route_model_strong.as_deref(),
        )
        .map(|routed_model| {
            tracing::info!(
                endpoint = "messages",
                route = request_classification.recommended_route.as_str(),
                model = %routed_model,
                "classification routing override"
            );
            req["model"] = serde_json::Value::String(routed_model.clone());
            serde_json::json!({
                "classification_routing": {
                    "recommended_route": request_classification.recommended_route.as_str(),
                    "model": routed_model,
                }
            })
        })
    } else {
        None
    };
    let trajectory_evidence = crate::tool_mediation::trajectory_tool_evidence(&req);
    if crate::tool_mediation::broaden_policy_for_observed_edits(
        &trajectory_evidence,
        &mut request_policy,
    ) {
        tracing::info!(
            endpoint = "messages",
            "policy broadened: trajectory history shows edit tool use"
        );
    }
    let discovery_stage =
        crate::tool_mediation::discovery_gate_stage(&trajectory_evidence, &request_policy);
    if discovery_stage == crate::tool_mediation::DiscoveryGateStage::Restrict
        && crate::tool_mediation::restrict_policy_for_discovery_stall(&mut request_policy)
    {
        tracing::info!(endpoint = "messages", "policy restricted: discovery stall");
    }
    let tool_mediation_metadata = if state.tool_mediation_enabled {
        // Same policy-aware shaping as the OpenAI endpoint, but applied to the
        // Anthropic `tools` shape. The payload stays Anthropic-formatted all the
        // way through this handler.
        let outcome = crate::tool_mediation::shape_anthropic_request_with_policy(
            &mut req,
            &user_content,
            Some(&request_policy),
        );
        telemetry::record_tool_menu_outcome(&state.metrics, &outcome);
        crate::tool_mediation_decision_store::insert_best_effort(
            state.capture_pool.as_ref(),
            "messages",
            capture.exchange_id,
            &request_classification,
            &request_policy,
            &outcome,
        );
        if crate::tool_mediation::policy_requires_implementation_tool_surface(&request_policy) {
            let missing = crate::tool_mediation::missing_implementation_tool_capabilities(&outcome);
            if !missing.is_empty() {
                tracing::warn!(
                    endpoint = "messages",
                    missing_tool_capabilities = ?missing,
                    "implementation tool surface is incomplete after shaping"
                );
            }
        }
        Some(outcome.metadata())
    } else {
        None
    };
    let envelope_guidance = crate::orchestration_policy::envelope_guidance(&request_policy);
    if let Some(envelope) = envelope_guidance.as_deref() {
        crate::system_context::inject_system_context_anthropic(&mut req, envelope);
    }
    let envelope_metadata = Some(serde_json::json!({
        "policy_envelope": {
            "version": crate::orchestration_policy::ENVELOPE_GUIDANCE_VERSION,
            "guidance_injected": envelope_guidance.is_some(),
        }
    }));
    let validation_gate =
        crate::tool_mediation::evaluate_validation_gate(&trajectory_evidence, &request_policy);
    if let Some(nudge) = validation_gate.nudge.as_deref() {
        crate::system_context::inject_system_context_anthropic(&mut req, nudge);
    }
    let validation_gate_metadata = validation_gate.metadata;
    let discovery_gate =
        crate::tool_mediation::evaluate_discovery_gate(&trajectory_evidence, &request_policy);
    if let Some(nudge) = discovery_gate.nudge.as_deref() {
        crate::system_context::inject_system_context_anthropic(&mut req, nudge);
    }
    let discovery_gate_metadata = discovery_gate.metadata;
    let execution_plan =
        crate::request_classification::execution_plan(&user_content, &request_classification);
    let execution_plan_metadata = execution_plan.as_ref().map(|plan| plan.metadata.clone());
    if let Some(plan) = execution_plan {
        crate::system_context::inject_system_context_anthropic(&mut req, &plan.guidance);
    }
    let runtime_prompt_intervention =
        crate::prompt_intervention_runtime::build_runtime_prompt_intervention_from_request(&req);
    if let Some(guidance) = runtime_prompt_intervention.guidance.as_deref() {
        crate::system_context::inject_system_context_anthropic(&mut req, guidance);
    }
    let prompt_intervention_metadata = Some(runtime_prompt_intervention.metadata.clone());
    let baseline_metadata = Some(serde_json::json!({
        "baseline_arm": baseline_arm.as_str(),
    }));
    let request_metadata = merge_request_metadata([
        tool_mediation_metadata,
        envelope_metadata,
        validation_gate_metadata,
        discovery_gate_metadata,
        execution_plan_metadata,
        classification_routing_metadata,
        prompt_intervention_metadata,
        // Compaction metadata is not included here: compaction runs after
        // persist_then_check_abort (see below) so the persisted request_metadata
        // captures the pre-compaction state. Compaction outcome is logged
        // separately when it executes.
        baseline_metadata,
    ]);
    let (trajectory, request_event_id) = match persist_then_check_abort(
        &state,
        session_id.as_deref(),
        &repo,
        &user_content,
        request_metadata.clone(),
        discovery_stage,
        trajectory_evidence.exploration_turns,
    )
    .await
    {
        Ok(result) => result,
        Err(abort) => {
            tracing::warn!(
                endpoint = "messages",
                turns = abort.exploration_turns,
                "discovery stall abort"
            );
            return anthropic::error(
                StatusCode::CONFLICT,
                "discovery_stall_abort",
                format!(
                    "trajectory stalled in discovery after {} turns without an edit; aborted",
                    abort.exploration_turns
                ),
            );
        }
    };
    if state.trajectory_turn_cap > 0 {
        if let Some(trajectory) = trajectory {
            let used = match crate::tool_mediation::turns_used(
                &state.pool,
                trajectory.trajectory_id,
            )
            .await
            {
                Ok(n) => n,
                Err(e) => {
                    tracing::error!(
                        trajectory_id = %trajectory.trajectory_id,
                        error = %e,
                        "failed to query trajectory turns; refusing to proxy"
                    );
                    return anthropic::error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "internal_orchestration_error",
                        "failed to check trajectory budget",
                    );
                }
            };
            let budget =
                crate::tool_mediation::evaluate_trajectory_budget(used, state.trajectory_turn_cap);
            if budget.exhausted {
                tracing::warn!(trajectory_id = %trajectory.trajectory_id, turns = used,
                    "trajectory turn budget exhausted; refusing to proxy");
                return anthropic::error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "trajectory_budget_exhausted",
                    format!(
                        "trajectory used {used} turns; cap is {}",
                        state.trajectory_turn_cap
                    ),
                );
            }
        }
    }
    let trajectory_verdict = trajectory.map(|_| {
        crate::trajectory::verdict::deterministic_verdict(&trajectory_evidence, &request_policy)
    });
    // History compaction runs after evidence scanning, prompt intervention,
    // persistence, and trajectory budget/verdict — immediately before context
    // injection mutates the request. This ensures evidence/intervention see the
    // unmodified history and the persisted metadata reflects pre-compaction state.
    if state.history_compaction_enabled {
        let outcome = crate::history_compaction::compact_anthropic_history(
            &mut req,
            state.history_keep_recent_turns,
            state.history_clamp_bytes,
        );
        if outcome.blocks_clamped > 0 {
            tracing::info!(
                endpoint = "messages",
                blocks_clamped = outcome.blocks_clamped,
                bytes_saved = outcome.bytes_saved,
                "history compaction applied"
            );
        }
    }
    let (context_pack_id, context_pack_hash) = pack_context_into_anthropic_req(
        &state,
        &mut req,
        session_id.as_deref(),
        &repo,
        &task,
        trajectory,
        request_event_id,
        Some(&request_classification),
        Some(&request_policy),
    )
    .await;
    let correlation_id = trajectory
        .map(|trajectory| trajectory.trajectory_id)
        .or_else(|| state.execution_feedback_enabled.then(uuid::Uuid::new_v4));
    let prepared_attempt = prepare_litellm_attempt(
        &state,
        &mut req,
        &mut capture,
        "messages",
        model.clone(),
        namespace.clone(),
        repo.clone(),
        task.clone(),
        request_event_id,
        trajectory,
        context_pack_id,
        &route,
        context_pack_hash.clone(),
        Some(baseline_arm.as_str().to_string()),
        reasoning_selection,
    )
    .await;

    if is_stream {
        return handle_streaming_anthropic(
            &state,
            req,
            user_content,
            repo,
            task,
            model,
            namespace,
            correlation_id,
            request_metadata,
            session_id,
            trajectory,
            request_event_id,
            context_pack_id,
            prepared_attempt.finalizer,
            prepared_attempt.vllm_cache_before,
            capture,
            trajectory_verdict,
        )
        .await;
    }

    handle_anthropic_non_streaming(
        &state,
        req,
        repo,
        task,
        model,
        namespace,
        correlation_id,
        request_metadata,
        session_id,
        trajectory,
        request_event_id,
        context_pack_id,
        user_content,
        prepared_attempt.finalizer,
        prepared_attempt.vllm_cache_before,
        capture,
        route,
        context_pack_hash.clone(),
        Some(baseline_arm.as_str().to_string()),
        trajectory_verdict,
    )
    .await
}
