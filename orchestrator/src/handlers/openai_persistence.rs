use serde_json::Value;
use std::sync::Arc;
use uuid::Uuid;

use crate::event_capture::{
    capture_tool_results_background, persist_exchange_with_correlation,
    persist_model_response_event,
};
use crate::state::AppState;
use crate::trajectory::TrajectoryContext;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn persist_openai_trajectory_response(
    state: &Arc<AppState>,
    session_id: &str,
    repo: &str,
    task: &str,
    user_content: &str,
    assistant_content: &str,
    val: &Value,
    latency_ms: u64,
    request_metadata: Option<Value>,
    context_pack_id: Option<Uuid>,
    trajectory: TrajectoryContext,
    request_event_id: Option<Uuid>,
    tool_results: Vec<crate::execution_feedback::CapturedToolResult>,
    parsed_request_body: Option<&Value>,
) {
    let (input_tokens, output_tokens) = crate::trajectory::optional_token_counts_from_value(val);
    let metadata = crate::trajectory::model_response_metadata(
        &state.default_model,
        "litellm",
        input_tokens,
        output_tokens,
        Some(latency_ms as i64),
        crate::trajectory::model_finish_reason(val),
        request_metadata.clone(),
        context_pack_id,
        Some(trajectory),
    );
    let assistant_event_id = persist_model_response_event(
        state,
        session_id,
        repo,
        assistant_content,
        metadata,
        trajectory,
        request_event_id,
    )
    .await;
    // Objective item 5b: non-streaming completions get a post-turn judgment
    // too — the streaming path had it, these paths never did.
    crate::handlers::stream_persistence::spawn_nonstreaming_post_turn_evaluation(
        state,
        Some(session_id),
        Some(trajectory.trajectory_id),
        Some(trajectory.attempt_index),
        request_event_id,
        Some(trajectory.trajectory_id),
        repo,
        user_content,
        assistant_content,
        val,
        false,
        request_metadata.as_ref(),
        parsed_request_body,
    );
    capture_tool_results_background(
        state.as_ref().clone(),
        session_id.to_string(),
        repo.to_string(),
        task.to_string(),
        trajectory.trajectory_id,
        assistant_event_id,
        Some(trajectory),
        tool_results,
    );
}

pub(crate) async fn persist_openai_exchange(
    state: &Arc<AppState>,
    repo: &str,
    task: &str,
    user_content: &str,
    assistant_content: &str,
    val: &Value,
    correlation_id: Option<Uuid>,
    request_metadata: Option<Value>,
    tool_results: Vec<crate::execution_feedback::CapturedToolResult>,
    parsed_request_body: Option<&Value>,
) {
    match crate::db::find_or_create_session(&state.pool, repo, task, "agent").await {
        Ok(session_id) => {
            let assistant_event_id = persist_exchange_with_correlation(
                state,
                &session_id,
                repo,
                user_content,
                assistant_content,
                correlation_id,
                request_metadata.clone(),
            )
            .await;
            // Objective item 5b: judge no-session (exchange) completions too.
            crate::handlers::stream_persistence::spawn_nonstreaming_post_turn_evaluation(
                state,
                None,
                None,
                None,
                None,
                correlation_id,
                repo,
                user_content,
                assistant_content,
                val,
                false,
                request_metadata.as_ref(),
                parsed_request_body,
            );
            if let Some(correlation_id) = correlation_id {
                capture_tool_results_background(
                    state.as_ref().clone(),
                    session_id,
                    repo.to_string(),
                    task.to_string(),
                    correlation_id,
                    assistant_event_id,
                    None,
                    tool_results,
                );
            }
        }
        Err(e) => tracing::warn!("find_or_create_session failed: {e}"),
    }
}
