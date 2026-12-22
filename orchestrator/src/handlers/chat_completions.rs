use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::Value;
use std::sync::Arc;

use crate::auth::{authenticate, check_rate_limit};
use crate::fleet::KvGuardError;
use crate::handlers_context::pack_context_into_req;
use crate::handlers_litellm_attempt::prepare_litellm_attempt;
use crate::handlers_openai_dispatch::handle_openai_non_streaming;
use crate::handlers_request::HandlerRequestScope;
use crate::handlers_request_preparation::prepare_openai_litellm_request;
use crate::handlers_streaming::handle_streaming;
use crate::handlers_trajectory::{
    begin_and_persist_request_with_tool_flag,
    find_or_create_capture_session,
};
use crate::local_reasoning::local_reasoning_selection;
use crate::proxy_support::{
    baseline_arm_selection, extract_user_content_openai, litellm_route, merge_request_metadata,
};
use crate::request_policy::{
    classify_and_derive_request_policy, maybe_openai_live_policy_response,
};
use crate::state::AppState;
use crate::telemetry;

#[tracing::instrument(name = "handler.chat_completions", skip(state, headers, body))]
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let raw_client_body = body.to_vec();
    let mut capture = crate::client_capture::RawHttpCapture::new(
        "chat/completions",
        &headers,
        raw_client_body.clone(),
    );
    let payload: Value = match serde_json::from_slice(&raw_client_body) {
        Ok(payload) => payload,
        Err(e) => {
            let body = serde_json::json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": format!("invalid JSON request body: {e}")
                }
            });
            crate::client_capture::record_response_best_effort(
                state.capture_pool.as_ref(),
                capture,
                StatusCode::BAD_REQUEST,
                "application/json",
                crate::client_capture::to_json_bytes(&body),
            )
            .await;
            return (StatusCode::BAD_REQUEST, axum::Json(body)).into_response();
        }
    };
    capture.parsed_request_body = Some(payload.clone());
    let Some((caller_token, namespace)) = authenticate(&state, &headers) else {
        let body = serde_json::json!({"error": "unauthorized"});
        crate::client_capture::record_response_best_effort(
            state.capture_pool.as_ref(),
            capture,
            StatusCode::UNAUTHORIZED,
            "application/json",
            crate::client_capture::to_json_bytes(&body),
        )
        .await;
        return (StatusCode::UNAUTHORIZED, axum::Json(body)).into_response();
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
    tracing::info!(repo = %repo, task = %task, "routing request");
    scope.apply_to_capture(&mut capture);

    // A client "model" field is only a pin when it names ONE specific
    // backend. The deployment default model, "auto", or an empty value are
    // routing hints, not demands: pinning every default-model request to one
    // backend starves the rest of the fleet (swarm review item 1 — most SDK
    // clients always send a model name).
    let requested_model_raw = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    // Objective item 2: a name is only an explicit demand when it resolves
    // to a backend OTHER than the default backend. The default name, its
    // aliases (glm205, glm53-flash, GLM-5.3-Flash-EXL3-2.05,
    // zai-org/GLM-5.3-Flash), and the backend id all resolve to the default
    // backend and route by role — most swarm clients send one of those.
    let default_backend_id = state.fleet.default_backend_id(&state.default_model);
    let resolves_to_default = state
        .fleet
        .backend_id_for_model(requested_model_raw)
        .map(|bid| bid == default_backend_id)
        .unwrap_or(false);
    let model_explicit = !requested_model_raw.is_empty()
        && requested_model_raw != "auto"
        && !requested_model_raw.eq_ignore_ascii_case(&state.default_model)
        && !resolves_to_default;
    let requested_model = if requested_model_raw.is_empty() {
        state.default_model.clone()
    } else {
        requested_model_raw.to_string()
    };
    let user_content = extract_user_content_openai(&payload);
    if let Some(response) =
        maybe_openai_live_policy_response(&state, &repo, &namespace, &user_content)
    {
        return response;
    }
    let baseline_arm = match baseline_arm_selection(&headers) {
        Ok(arm) => arm,
        Err(e) => {
            let body = serde_json::json!({"error": "invalid_baseline_arm", "detail": e});
            return (StatusCode::BAD_REQUEST, axum::Json(body)).into_response();
        }
    };
    let reasoning_selection = local_reasoning_selection(&headers, &payload);
    let explicit_backend_id = headers
        .get("x-agent-backend")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty());
    let session_id = find_or_create_capture_session(&state, &repo, &task).await;
    let (request_classification, mut request_policy) = classify_and_derive_request_policy(
        &repo,
        session_id.as_deref().unwrap_or("unknown"),
        &user_content,
        state.capture_pool.is_some(),
    );
    let (active_trajectory_id, mut trajectory_signals) =
        crate::db::recent_trajectory_signals(&state.pool, session_id.as_deref(), None)
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(repo = %repo, "failed to load trajectory escalation signals: {e}");
                (None, crate::fleet::TrajectorySignals::default())
            });
    let msg_loop = crate::loop_guard::detect_message_history_loop(&payload, false);
    trajectory_signals.merge_message_loop(&msg_loop);
    // Objective item 5: the OpenJev shadow judge's pre-route classification
    // from an earlier turn of this trajectory steers role selection (below
    // the confidence threshold or stale -> ignored). The judge never runs on
    // the critical path: the hint is a map read; the classification itself
    // ran in the background after the previous turn.
    // Hint is keyed by session, not trajectory: a fresh user turn mints a
    // new trajectory id, so a trajectory key would never survive turn 1
    // (swarm review). The session id is the durable conversation key.
    if let Some(hint) = state
        .typesafe_judge
        .as_ref()
        .and_then(|j| j.role_hint(session_id.as_deref().unwrap_or("")))
    {
        trajectory_signals.merge_judge_signals(
            crate::typesafe_judge::JudgeEscalationSignals {
                suggested_role: Some(hint.role),
                task_kind_probability: Some(hint.probability),
                ..Default::default()
            },
        );
        tracing::debug!(
            session_id = session_id.as_deref().unwrap_or("unknown"),
            role = hint.role.as_str(),
            probability = hint.probability,
            "judge role hint applied to routing"
        );
    }
    if let Some(judge) = state.typesafe_judge.as_ref() {
        if judge.should_run_pre_route(&repo, &payload, false, &trajectory_signals) {
            match judge
                .evaluate_pre_route(
                    state.capture_pool.as_ref(),
                    crate::typesafe_judge::PreRouteContext {
                        exchange_id: capture.exchange_id,
                        session_id: session_id.as_deref(),
                        trajectory_id: active_trajectory_id,
                        repo: &repo,
                        task: &task,
                        endpoint: "chat/completions",
                        payload: &payload,
                        user_content: &user_content,
                        is_anthropic: false,
                    },
                )
                .await
            {
                Ok(decision) if !judge.pre_route_shadow_only() => {
                    trajectory_signals.merge_judge_signals(decision.signals);
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(repo = %repo, "typesafe pre-route failed; continuing with deterministic router: {e}");
                }
            }
        }
    }
    let base_effort = crate::fleet::ReasoningEffort::from_local_policy(reasoning_selection.policy);
    // Swarm review item 9: agent-scoped affinity key — parallel agents with
    // the same opening prompt no longer share one sticky key.
    let sticky_key = crate::proxy_support::agent_scoped_sticky_key(
        scope.agent_id.as_deref(),
        scope.conversation_id,
        &payload,
    )
    .or(active_trajectory_id);
    let in_flight = state.live_status.in_flight_counts();
    // Time-based routing (review items 2+5): snapshot the queued-token
    // ledger, learned rates, and per-backend concurrency so scoring sees
    // real load and divides queued work by max_in_flight (item 3).
    let load_snapshot = state
        .live_status
        .load_snapshot(fleet_concurrency_map(&state.fleet));
    let route_request = crate::fleet::RouteRequest {
        requested_model: Some(&requested_model),
        is_default_model: Some(!model_explicit),
        // Swarm review item 5: honor the client's max_tokens — a
        // 20-token ping should not be scored as a full role-cap
        // generation.
        expected_output_tokens: payload
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        load: load_snapshot,
        explicit_backend_id,
        trajectory_id: sticky_key,
        user_content: &user_content,
        intent: Some(request_classification.intent),
        recommended_route: Some(request_classification.recommended_route),
        base_effort,
        signals: &trajectory_signals,
        payload: &payload,
        is_anthropic_endpoint: false,
    };
    let fleet_target = match state.fleet.resolve_with_load(&route_request, &in_flight) {
        Ok(target) => target,
        Err(KvGuardError::Capacity(cap)) => {
            // External review item 5: bounded admission — every suitable
            // backend is at its concurrency cap. Tell the client when to
            // retry instead of queueing behind a full backend.
            tracing::warn!(
                endpoint = "chat/completions",
                role_backends = ?cap.role_backends,
                retry_after_secs = cap.retry_after_secs,
                "rejecting request: all role backends at capacity"
            );
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("Retry-After", cap.retry_after_secs.to_string())],
                axum::Json(serde_json::json!({
                    "error": {
                        "type": "fleet_capacity_exhausted",
                        "message": cap.to_string(),
                        "role_backends": cap.role_backends,
                        "retry_after_secs": cap.retry_after_secs,
                    }
                })),
            )
                .into_response();
        }
        Err(KvGuardError::Kv {
            backend_id,
            estimated_prompt_tokens,
            max_safe_prompt_tokens,
        }) => {
            tracing::warn!(
                endpoint = "chat/completions",
                backend_id = %backend_id,
                estimated_prompt_tokens,
                max_safe_prompt_tokens,
                "rejecting request: exceeds backend KV safety guard"
            );
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                axum::Json(serde_json::json!({
                    "error": {
                        "type": "kv_guard_exceeded",
                        "message": format!(
                            "prompt (~{} tokens) exceeds safe KV/context guard ({} tokens) on backend '{}'",
                            estimated_prompt_tokens, max_safe_prompt_tokens, backend_id
                        ),
                        "backend_id": backend_id,
                        "estimated_prompt_tokens": estimated_prompt_tokens,
                        "max_safe_prompt_tokens": max_safe_prompt_tokens,
                    }
                })),
            )
                .into_response();
        }
    };

    // Claim a concurrency slot synchronously at resolve time (check-then-act
    // fix): begin_request runs much later, after context packing and other
    // awaits, so without this a simultaneous burst all resolves against the
    // same stale in-flight count and overshoots the per-backend cap. The
    // queued-token ledger is also claimed here (not in begin_request) so
    // concurrent resolves see real load in load_snapshot(). The guard
    // releases the slot and dequeues the tokens on Drop unless begin_request
    // takes it over.
    // Claim a concurrency slot atomically at resolve time (check-then-act
    // fix, swarm review item 6): reserve_slot checks capacity and claims
    // under one lock, so a concurrent burst cannot all pass against the
    // same stale count. On a lost race (another request took the last slot
    // between snapshot and claim), re-resolve once against fresh counts and
    // reserve on the retry target; if that fails too, 429 below.
    let (fleet_target, mut slot_reservation) = match reserve_or_retry(&state, &route_request, fleet_target) {
        crate::handlers::chat_completions::SlotClaim::Claimed(target, res) => (Some(target), Some(res)),
        crate::handlers::chat_completions::SlotClaim::Retried(target, res) => (Some(target), Some(res)),
        crate::handlers::chat_completions::SlotClaim::NoTarget => (None, None),
        crate::handlers::chat_completions::SlotClaim::Capacity(cap) => {
            tracing::warn!(
                endpoint = "chat/completions",
                role_backends = ?cap.role_backends,
                retry_after_secs = cap.retry_after_secs,
                "rejecting request: slot race lost and all role backends at capacity"
            );
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("Retry-After", cap.retry_after_secs.to_string())],
                axum::Json(serde_json::json!({
                    "error": {
                        "type": "fleet_capacity_exhausted",
                        "message": cap.to_string(),
                        "role_backends": cap.role_backends,
                        "retry_after_secs": cap.retry_after_secs,
                    }
                })),
            )
                .into_response();
        }
    };

    // Bounded-unblock bookkeeping: stamp the turn's routing outcome into the
    // signals that get persisted with the request event, so the next turn's
    // parse_routing_state() sees the step-down cooldown, the Heavy streaks,
    // and the served backend id. The router already applied step-down /
    // retry-cap logic to the decision; this records it for the next turn.
    if let Some(target) = fleet_target.as_ref() {
        trajectory_signals.previous_backend_id = Some(target.backend.id.clone());
        trajectory_signals.on_heavy = target.role == crate::fleet::FleetRole::Heavy;
        if trajectory_signals.on_heavy {
            // Streaks advance on the next turn's parse (stall vs clean is
            // judged there from the turn outcome); here we only carry the
            // counters through untouched.
        } else if trajectory_signals.stepdown_cooldown_turns == 0
            && target
                .selection_reason
                .contains("heavy_step_down")
        {
            trajectory_signals.stepdown_cooldown_turns =
                crate::fleet::HEAVY_STEPDOWN_COOLDOWN_TURNS;
        }
        if target.selection_reason.contains("same_tier_peer_switch") {
            trajectory_signals.peer_switch_tried = true;
        }
    }

    let (route, upstream_endpoint, effective_prefix_mode, fleet_metadata) =
        if let Some(target) = fleet_target.as_ref() {
            let route = crate::litellm::RouteSelection {
                routed_model: target.backend.model.clone(),
                selected_route: format!("fleet:{}", target.backend.id),
                selection_reason: target.selection_reason.clone(),
                policy_version: "fleet-routing-v1".to_string(),
            };
            let ep = crate::proxy_support::UpstreamEndpoint::from_backend(&target.backend);
            let meta = Some(serde_json::json!({
                "fleet_routing": {
                    "backend_id": target.backend.id,
                    "model": target.backend.model,
                    "family": target.backend.effective_family().as_str(),
                    "role": target.role.as_str(),
                    "effort": target.effort.as_str(),
                    "prefix_mode": target.prefix_mode.as_str(),
                    "selection_reason": target.selection_reason,
                    "escalated": target.escalation.escalated,
                    "escalation_reason": target.escalation.reason,
                    "matched_risk_profiles": target.escalation.matched_risk_profiles,
                    "estimated_prompt_tokens": target.estimated_prompt_tokens,
                    "signals": trajectory_signals,
                    // External review item 6: identity + time-based score in
                    // the routing ledger, so routing decisions can be audited
                    // per agent/conversation and against measured load.
                    "agent_id": scope.agent_id,
                    "conversation_id": scope.conversation_id,
                    "score_seconds": target.score_seconds,
                }
            }));
            (route, ep, target.prefix_mode, meta)
        } else {
            let route = litellm_route(&state, &namespace, Some(&requested_model));
            let Some(ep) = crate::proxy_support::UpstreamEndpoint::from_litellm(&state) else {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    axum::Json(serde_json::json!({
                        "error": "no_upstream_backend_configured",
                        "detail": "configure FLEET_CONFIG_PATH/FLEET_CONFIG_JSON or LITELLM_URL"
                    })),
                )
                    .into_response();
            };
            let meta = Some(serde_json::json!({
                "prefix_mode": state.prefix_mode.as_str(),
            }));
            (route, ep, state.prefix_mode, meta)
        };

    let mut req = prepare_openai_litellm_request(
        &payload,
        &route.routed_model,
        reasoning_selection,
        effective_prefix_mode,
    );
    // Strip any previously emitted `[agentic-os]` reasoning status lines from
    // echoed assistant messages so they never pollute LLM context or KV cache.
    crate::live_status::strip_agentic_status_from_messages(&mut req);
    if let Some(target) = fleet_target.as_ref() {
        crate::fleet::apply_model_adapter(
            &mut req,
            &target.backend,
            target.effort,
            false,
            target.prefix_mode,
        );
        // When escalated, give the receiving model a compact 1-line handoff note
        // in the latest user turn (strict-prefix-safe; system and tools stay untouched).
        if target.escalation.escalated && target.escalation.break_sticky_affinity {
            let note = crate::live_status::format_escalation_note(
                &target.backend.id,
                target.role.as_str(),
                target.effort.as_str(),
                &target.escalation.reason,
                trajectory_signals.last_failure_signature.as_deref(),
            );
            crate::system_context::append_user_tail_context_openai(&mut req, &note);
        }
    }
    let sampling_audit = crate::sampling::capture_and_maybe_override(
        &payload,
        &mut req,
        state.sampling_config,
        state.sampling_policy.as_ref(),
    );
    let sampling_metadata = sampling_audit.as_ref().map(|audit| {
        audit.metadata(
            "/v1/chat/completions",
            &requested_model,
            &route.routed_model,
        )
    });
    let classification_routing_metadata =
        if fleet_target.is_none() && state.classification_routing_enabled {
            crate::request_classification::classification_model_override(
                request_classification.recommended_route,
                state.route_model_small.as_deref(),
                state.route_model_strong.as_deref(),
            )
            .map(|routed_model| {
                tracing::info!(
                    endpoint = "chat/completions",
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
            endpoint = "chat/completions",
            "policy broadened: trajectory history shows edit tool use"
        );
    }
    let strict_prefix = effective_prefix_mode == crate::fleet::PrefixMode::Strict;
    let tool_mediation_metadata = if state.tool_mediation_enabled && !strict_prefix {
        let outcome = crate::tool_mediation::shape_openai_request_with_policy(
            &mut req,
            &user_content,
            Some(&request_policy),
        );
        telemetry::record_tool_menu_outcome(&state.metrics, &outcome);
        crate::tool_mediation_decision_store::insert_best_effort(
            state.capture_pool.as_ref(),
            "chat/completions",
            capture.exchange_id,
            &request_classification,
            &request_policy,
            &outcome,
        );
        if crate::tool_mediation::policy_requires_implementation_tool_surface(&request_policy) {
            let missing = crate::tool_mediation::missing_implementation_tool_capabilities(&outcome);
            if !missing.is_empty() {
                tracing::warn!(
                    endpoint = "chat/completions",
                    missing_tool_capabilities = ?missing,
                    "implementation tool surface is incomplete after shaping"
                );
            }
        }
        Some(outcome.metadata())
    } else {
        None
    };
    let envelope_guidance = if strict_prefix {
        None
    } else {
        crate::orchestration_policy::envelope_guidance(&request_policy)
    };
    if let Some(envelope) = envelope_guidance.as_deref() {
        crate::system_context::inject_system_context(&mut req, envelope);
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
        if strict_prefix {
            crate::system_context::append_user_tail_context_openai(&mut req, nudge);
        } else {
            crate::system_context::inject_system_context(&mut req, nudge);
        }
    }
    // Closed-loop scope-creep correction: feed the post-turn judge's
    // `flag_scope_creep` and the ScopeDriftWatchdog's `drifted_paths` back
    // to the model as a one-line tail nudge on the CURRENT tier. This is a
    // lightweight correction, never a tier escalation.
    let scope_creep_nudge = if trajectory_signals.scope_creep_flagged
        || !trajectory_signals.drifted_paths.is_empty()
    {
        let paths = trajectory_signals
            .drifted_paths
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        Some(if trajectory_signals.drifted_paths.is_empty() {
            "[agentic-os] Scope check: your previous turn was flagged for scope creep. Stay strictly within the asked files/goal, do not modify or delete unrelated files, and revert any off-scope edits before finishing.".to_string()
        } else {
            format!("[agentic-os] Scope check: your previous turn drifted outside the requested scope (off-scope paths: {paths}). Stay strictly within the asked files/goal, do not modify or delete unrelated files, and revert any off-scope edits before finishing.")
        })
    } else {
        None
    };
    if let Some(nudge) = scope_creep_nudge.as_deref() {
        if strict_prefix {
            crate::system_context::append_user_tail_context_openai(&mut req, nudge);
        } else {
            crate::system_context::inject_system_context(&mut req, nudge);
        }
    }
    let scope_creep_nudge_injected = scope_creep_nudge.is_some();
    let validation_gate_metadata = validation_gate.metadata;
    let execution_plan = if strict_prefix {
        None
    } else {
        crate::request_classification::execution_plan(&user_content, &request_classification)
    };
    let execution_plan_metadata = execution_plan.as_ref().map(|plan| plan.metadata.clone());
    if let Some(plan) = execution_plan {
        crate::system_context::inject_system_context(&mut req, &plan.guidance);
    }
    let prompt_intervention_metadata = if strict_prefix {
        None
    } else {
        let runtime_prompt_intervention =
            crate::prompt_intervention_runtime::build_runtime_prompt_intervention_from_request(
                &req,
            );
        if let Some(guidance) = runtime_prompt_intervention.guidance.as_deref() {
            crate::system_context::inject_system_context(&mut req, guidance);
        }
        Some(runtime_prompt_intervention.metadata.clone())
    };
    let baseline_metadata = Some(serde_json::json!({
        "baseline_arm": baseline_arm.as_str(),
    }));
    let scope_creep_metadata = if scope_creep_nudge_injected {
        Some(serde_json::json!({
            "scope_creep_nudge_injected": true,
        }))
    } else {
        None
    };
    let request_metadata = merge_request_metadata([
        fleet_metadata,
        sampling_metadata,
        tool_mediation_metadata,
        envelope_metadata,
        validation_gate_metadata,
        execution_plan_metadata,
        classification_routing_metadata,
        prompt_intervention_metadata,
        baseline_metadata,
        scope_creep_metadata,
    ]);
    let (trajectory, request_event_id) =
        begin_and_persist_request_with_tool_flag(
            &state,
            session_id.as_deref(),
            &repo,
            &user_content,
            request_metadata.clone(),
            crate::proxy_support::payload_has_tool_results(&payload),
        )
        .await;
    // Sticky affinity is already written by resolve_with_load under the
    // lookup key (conversation hash or previous trajectory id); the old
    // pin_sticky here wrote a fresh per-request trajectory id that lookups
    // never read, polluting the LRU. Removed (swarm review finding).
    // Clamp old tool results before context packing so evidence and
    // intervention metadata reflect pre-compaction state (archive-fork wiring).
    if state.history_compaction_enabled {
        let outcome = crate::history_compaction::compact_openai_history(
            &mut req,
            state.history_keep_recent_turns,
            state.history_clamp_bytes,
        );
        if outcome.blocks_clamped > 0 {
            tracing::info!(
                endpoint = "chat/completions",
                blocks_clamped = outcome.blocks_clamped,
                bytes_saved = outcome.bytes_saved,
                "history compaction applied"
            );
        }
    }
    let (context_pack_id, context_pack_hash) = if strict_prefix {
        (None, None)
    } else {
        pack_context_into_req(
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
        .await
    };
    let correlation_id = trajectory
        .map(|trajectory| trajectory.trajectory_id)
        .or_else(|| state.execution_feedback_enabled.then(uuid::Uuid::new_v4));
    let prepared_attempt = prepare_litellm_attempt(
        &state,
        &mut req,
        &mut capture,
        "chat_completions",
        requested_model.clone(),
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
        upstream_endpoint.vllm_metrics_url.as_deref(),
    )
    .await;

    let emit_reasoning_status = crate::live_status::should_emit_reasoning_status(
        &headers,
        state.stream_status_in_reasoning,
    );
    let feedback_meta = if let Some(target) = fleet_target.as_ref() {
        crate::live_status::StreamFeedbackMeta {
            backend_id: target.backend.id.clone(),
            model: target.backend.model.clone(),
            role: target.role.as_str().to_string(),
            effort: target.effort.as_str().to_string(),
            prefix_mode: target.prefix_mode.as_str().to_string(),
            escalated: target.escalation.escalated,
            escalation_reason: target
                .escalation
                .escalated
                .then(|| target.escalation.reason.clone()),
            estimated_prompt_tokens: Some(target.estimated_prompt_tokens),
            emit_reasoning_status,
        }
    } else {
        crate::live_status::StreamFeedbackMeta {
            backend_id: "litellm".to_string(),
            model: route.routed_model.clone(),
            role: route.selected_route.clone(),
            effort: crate::fleet::ReasoningEffort::from_local_policy(reasoning_selection.policy)
                .as_str()
                .to_string(),
            prefix_mode: effective_prefix_mode.as_str().to_string(),
            escalated: false,
            escalation_reason: None,
            estimated_prompt_tokens: Some(crate::fleet::estimate_prompt_tokens(&req)),
            emit_reasoning_status,
        }
    };
    if let Some(target) = fleet_target.as_ref() {
        if let Some(rate) = target.backend.prefill_tokens_per_sec {
            state
                .live_status
                .seed_prefill_rate(&target.backend.id, rate);
        }
    }
    // The queued tokens were already ledgered at resolve time by
    // reserve_slot; pass them through so begin_request stores them on the
    // active entry for dequeue bookkeeping at finish (no re-queue).
    let reserved_queued = slot_reservation
        .as_ref()
        .map(|r| r.queued())
        .unwrap_or((0.0, 0.0));
    let live_guard = state.live_status.begin_request(
        &repo,
        &task,
        "chat_completions",
        Some(feedback_meta.backend_id.clone()),
        Some(feedback_meta.model.clone()),
        Some(feedback_meta.role.clone()),
        Some(feedback_meta.effort.clone()),
        feedback_meta.escalated,
        feedback_meta.estimated_prompt_tokens,
        Some(route.selection_reason.clone()),
        reserved_queued,
        slot_reservation.as_mut(),
    );

    // Objective item 3: non-streaming requests drain prefill on a schedule
    // (no mid-flight signal); streaming drains at first token.
    if !is_stream {
        if let Some(tokens) = feedback_meta.estimated_prompt_tokens {
            state
                .live_status
                .schedule_prefill_drain(live_guard.request_id(), tokens);
        }
    }

    if is_stream {
        return handle_streaming(
            &state,
            &upstream_endpoint,
            req,
            repo,
            task,
            requested_model,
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
            feedback_meta,
            live_guard,
        )
        .await;
    }

    let mut response = handle_openai_non_streaming(
        &state,
        &upstream_endpoint,
        req,
        repo,
        task,
        requested_model,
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
    )
    .await;
    feedback_meta.apply_headers(response.headers_mut());
    if response.status().is_success() {
        live_guard.complete(Some("ok".to_string()));
    } else {
        live_guard.fail(Some(format!("http_{}", response.status().as_u16())));
    }
    response
}

/// Per-backend effective concurrency (max_in_flight or default) for the
/// load snapshot, so wait estimates divide queued work by it (swarm review
/// item 3).
pub(crate) fn fleet_concurrency_map(
    fleet: &crate::fleet::FleetRouter,
) -> std::collections::HashMap<String, usize> {
    fleet
        .enabled_backends()
        .into_iter()
        .map(|b| (b.id.clone(), b.effective_max_in_flight()))
        .collect()
}

/// Outcome of claiming a slot for the resolved target (swarm review item 6).
pub(crate) enum SlotClaim {
    /// Slot claimed for this target (unchanged).
    Claimed(
        crate::fleet::ResolvedTarget,
        crate::live_status::SlotReservation,
    ),
    /// Lost the race, re-resolved, and claimed the retry target instead.
    Retried(
        crate::fleet::ResolvedTarget,
        crate::live_status::SlotReservation,
    ),
    /// No fleet target to begin with (no fleet configured / unhealthy).
    NoTarget,
    /// Everything suitable is at capacity — caller should 429 with this.
    Capacity(crate::fleet::CapacityExhausted),
}

/// Atomically claim a concurrency slot for the resolved target. On a lost
/// race (another request took the last slot between the load snapshot and
/// the claim), re-resolve once against fresh in-flight counts and claim the
/// retry target. Item 2: only the UNCACHED prompt tokens are ledgered.
pub(crate) fn reserve_or_retry(
    state: &std::sync::Arc<crate::state::AppState>,
    route_request: &crate::fleet::RouteRequest<'_>,
    fleet_target: Option<crate::fleet::ResolvedTarget>,
) -> SlotClaim {
    let Some(target) = fleet_target else {
        return SlotClaim::NoTarget;
    };
    let queued_for = |t: &crate::fleet::ResolvedTarget| {
        (
            t.estimated_prompt_tokens
                .saturating_sub(t.cached_prefix_tokens) as f64,
            t.expected_output_tokens as f64,
        )
    };
    let queued = queued_for(&target);
    let cap = target.backend.effective_max_in_flight();
    if let Some(res) =
        state
            .live_status
            .reserve_slot(&target.backend.id, queued, cap)
    {
        return SlotClaim::Claimed(target, res);
    }
    // Lost the race: re-resolve against fresh counts AND fresh load (the
    // original snapshot predates the burst that filled this backend;
    // reservations count as in-flight so the filled backend is excluded and
    // its queued tokens are visible to the score).
    let fresh_counts = state.live_status.in_flight_counts();
    let fresh_load = state
        .live_status
        .load_snapshot(fleet_concurrency_map(&state.fleet));
    let fresh_request = crate::fleet::RouteRequest {
        load: fresh_load,
        ..route_request.clone()
    };
    match state
        .fleet
        .resolve_with_load(&fresh_request, &fresh_counts)
    {
        Ok(Some(retry_target)) => {
            let retry_queued = queued_for(&retry_target);
            let retry_cap = retry_target.backend.effective_max_in_flight();
            if let Some(res) = state.live_status.reserve_slot(
                &retry_target.backend.id,
                retry_queued,
                retry_cap,
            ) {
                return SlotClaim::Retried(retry_target, res);
            }
            // Retry target also filled (another burst request won it).
            SlotClaim::Capacity(crate::fleet::CapacityExhausted {
                role_backends: vec![retry_target.backend.id],
                retry_after_secs: 1,
            })
        }
        Ok(None) => SlotClaim::NoTarget,
        Err(crate::fleet::KvGuardError::Capacity(cap_err)) => SlotClaim::Capacity(cap_err),
        Err(crate::fleet::KvGuardError::Kv { .. }) => SlotClaim::NoTarget,
    }
}
