use axum::response::{IntoResponse, Response};
use serde_json::Value;
use std::sync::Arc;
use uuid::Uuid;

use crate::client_capture::RawHttpCapture;
use crate::handlers_capture::record_json_success_capture;
use crate::handlers_openai_persistence::{
    persist_openai_exchange, persist_openai_trajectory_response,
};
use crate::handlers_usage::record_success_usage;
use crate::proxy_support::{dispatch_non_streaming_raw, UpstreamEndpoint};
use crate::state::{AppState, TokenUsage};
use crate::trajectory::TrajectoryContext;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_openai_non_streaming(
    state: &Arc<AppState>,
    endpoint: &UpstreamEndpoint,
    req: Value,
    repo: String,
    task: String,
    requested_model: String,
    namespace: String,
    correlation_id: Option<Uuid>,
    request_metadata: Option<Value>,
    session_id: Option<String>,
    trajectory: Option<TrajectoryContext>,
    request_event_id: Option<Uuid>,
    context_pack_id: Option<Uuid>,
    user_content: String,
    finalizer: crate::litellm::LiteLlmCallFinalizer,
    vllm_cache_before: Option<(String, crate::vllm_metrics::VllmCacheSnapshot)>,
    capture: RawHttpCapture,
) -> Response {
    match dispatch_non_streaming_raw(state, endpoint, &req, &finalizer).await {
        Ok((val, latency_ms)) => {
            record_json_success_capture(state, capture, &val).await;
            let usage = TokenUsage::from_openai_value(&val);
            // Objective item 3: learn decode rate from GENERATION time only,
            // excluding prefill. Non-streaming latency includes prefill, so
            // subtract the estimated prefill time (prompt tokens / learned or
            // seeded prefill rate) before computing tok/s.
            if let Some(route) = finalizer.attempt().selected_route.as_deref() {
                if let Some(backend_id) = route.strip_prefix("fleet:") {
                    let prompt_tokens = usage.processed_tokens as usize;
                    let prefill_rate = state
                        .live_status
                        .prefill_rate(backend_id)
                        .unwrap_or(crate::fleet::DEFAULT_PREFILL_RATE);
                    let prefill_ms = (prompt_tokens as f64 / prefill_rate.max(1.0)) * 1000.0;
                    let gen_ms = (latency_ms.max(0) as f64 - prefill_ms).max(0.0) as u64;
                    state.live_status.learn_decode_rate(
                        backend_id,
                        usage.generated_tokens as usize,
                        gen_ms,
                    );
                }
            }
            let provider_cache = crate::litellm::ProviderCacheCounters::from_value(&val);
            crate::vllm_metrics::record_cache_observation(
                state,
                vllm_cache_before,
                session_id.as_deref(),
                &namespace,
                &repo,
                &task,
                finalizer.attempt(),
                &usage,
                provider_cache,
            )
            .await;
            record_success_usage(state, &usage, &requested_model, &namespace, &repo);

            let assistant_content: &str = val["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            // No .take(500): build_post_turn_state caps text itself; the
            // judge needs the full response (swarm review).
            // Tool results live in the incoming request's messages (role=tool),
            // never in the upstream response, which only carries tool_calls.
            // Scan only the newest turn to avoid re-inserting prior tool_results
            // as new events on every turn (O(N²) growth).
            let tool_results = crate::execution_feedback::tool_results_from_request(&req);

            if let (Some(session_id), Some(trajectory)) = (session_id.as_deref(), trajectory) {
                persist_openai_trajectory_response(
                    state,
                    session_id,
                    &repo,
                    &task,
                    &user_content,
                    &assistant_content,
                    &val,
                    latency_ms,
                    request_metadata.clone(),
                    context_pack_id,
                    trajectory,
                    request_event_id,
                    tool_results,
                    Some(&req),
                )
                .await;
            } else {
                persist_openai_exchange(
                    state,
                    &repo,
                    &task,
                    &user_content,
                    &assistant_content,
                    &val,
                    correlation_id,
                    request_metadata.clone(),
                    tool_results,
                    Some(&req),
                )
                .await;
            }
            axum::Json(val).into_response()
        }
        Err(resp) => resp,
    }
}
