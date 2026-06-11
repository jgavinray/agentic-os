use crate::db::AgentEvent;
use crate::trajectory::types::{
    EventRole, TrajectoryContext, EVENT_TYPE_CONTEXT_PACK, EVENT_TYPE_TRAJECTORY_RESULT,
};
use crate::trajectory::verdict::{VerdictOutcome, TRAJECTORY_VERDICT_VERSION};
use serde_json::{json, Value};
use uuid::Uuid;

pub fn make_request_metadata(mut metadata: Option<Value>, trajectory: TrajectoryContext) -> Value {
    let mut out = metadata.take().unwrap_or_else(|| json!({}));
    out["event_type"] = json!("user_message");
    out["event_role"] = json!(EventRole::Request.as_str());
    out["trajectory_id"] = json!(trajectory.trajectory_id);
    out["attempt_index"] = json!(trajectory.attempt_index);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn context_pack_event(
    session_id: &str,
    repo: &str,
    task: &str,
    trajectory: TrajectoryContext,
    parent_event_id: Option<Uuid>,
    stats: &crate::state::ContextPackStats,
    token_budget: usize,
) -> AgentEvent {
    let event_id = Uuid::new_v4();
    let truncated = stats.truncated;
    let payload = json!({
        "context_pack_id": event_id,
        "trajectory_id": trajectory.trajectory_id,
        "attempt_index": trajectory.attempt_index,
        "total_context_tokens": stats.context_tokens_estimate,
        "stable_prefix_hash": stats.stable_prefix_hash,
        "dynamic_tail_hash": stats.dynamic_tail_hash,
        "retrieved_event_ids": stats.retrieved_event_ids,
        "retrieval_strategy": "layered_rrf_decay",
        "semantic_hits": stats.retrieval_semantic_hits,
        "keyword_hits": stats.retrieval_fts_hits,
        "reranked_hits": stats.retrieval_deduped_hits,
        "memory_levels_used": stats.memory_levels_used,
        "injected_failure_signatures": stats.injected_failure_signatures,
        "token_budget": token_budget,
        "truncated": truncated,
    });
    AgentEvent {
        id: event_id.to_string(),
        session_id: session_id.to_string(),
        repo: repo.to_string(),
        actor: "context_builder".to_string(),
        event_type: EVENT_TYPE_CONTEXT_PACK.to_string(),
        summary: format!(
            "context pack tokens={} retrieved={} truncated={}",
            stats.context_tokens_estimate,
            stats.retrieved_event_ids.len(),
            truncated
        ),
        evidence: None,
        metadata: json!({
            "event_type": EVENT_TYPE_CONTEXT_PACK,
            "event_role": EventRole::ContextPack.as_str(),
            "trajectory_id": trajectory.trajectory_id,
            "attempt_index": trajectory.attempt_index,
            "repo": repo,
            "task": task,
            "payload": payload,
        }),
        correlation_id: Some(trajectory.trajectory_id),
        parent_event_id,
        trajectory_id: Some(trajectory.trajectory_id),
        attempt_index: Some(trajectory.attempt_index),
        event_role: Some(EventRole::ContextPack.as_str().to_string()),
        created_at: chrono::Utc::now(),
        summary_level: 0,
    }
}

pub fn trajectory_result_event(
    session_id: &str,
    repo: &str,
    summary: crate::trajectory::summary::TrajectoryResultSummary,
) -> AgentEvent {
    let payload = summary.payload();
    AgentEvent {
        id: Uuid::new_v4().to_string(),
        session_id: session_id.to_string(),
        repo: repo.to_string(),
        actor: "trajectory".to_string(),
        event_type: EVENT_TYPE_TRAJECTORY_RESULT.to_string(),
        summary: format!(
            "trajectory {} status={} attempts={}",
            summary.trajectory_id,
            summary.final_status.as_str(),
            summary.final_attempt_index
        ),
        evidence: None,
        metadata: json!({
            "event_type": EVENT_TYPE_TRAJECTORY_RESULT,
            "event_role": EventRole::TrajectoryResult.as_str(),
            "trajectory_id": summary.trajectory_id,
            "attempt_index": summary.final_attempt_index,
            "payload": payload,
        }),
        correlation_id: Some(summary.trajectory_id),
        parent_event_id: None,
        trajectory_id: Some(summary.trajectory_id),
        attempt_index: Some(summary.final_attempt_index),
        event_role: Some(EventRole::TrajectoryResult.as_str().to_string()),
        created_at: chrono::Utc::now(),
        summary_level: 0,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn model_response_metadata(
    model_name: &str,
    provider: &str,
    input_tokens: Option<i64>,
    output_tokens: Option<i64>,
    latency_ms: Option<i64>,
    finish_reason: Option<String>,
    sampling_metadata: Option<Value>,
    context_pack_id: Option<Uuid>,
    trajectory: Option<TrajectoryContext>,
) -> Value {
    let mut metadata = json!({
        "model_name": model_name,
        "provider": provider,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "finish_reason": finish_reason,
        "sampling_params": Value::Null,
        "forwarded_sampling_params": Value::Null,
        "context_pack_id": context_pack_id,
    });
    if let Some(sampling) = sampling_metadata {
        metadata["sampling_params"] = sampling["sampling_params"].clone();
        metadata["forwarded_sampling_params"] = sampling["forwarded_sampling_params"].clone();
        // The validation-gate state must ride on the response event so harness
        // feedback can flag completions that left the gap open.
        if let Some(gate) = sampling.get("validation_gate") {
            metadata["validation_gate"] = gate.clone();
        }
    }
    if let Some(trajectory) = trajectory {
        metadata["event_type"] = json!("assistant_message");
        metadata["event_role"] = json!(EventRole::ModelResponse.as_str());
        metadata["trajectory_id"] = json!(trajectory.trajectory_id);
        metadata["attempt_index"] = json!(trajectory.attempt_index);
    }
    metadata
}

/// Returns true when the finish reason indicates a terminal (non-tool) completion.
pub fn is_terminal_finish_reason(reason: Option<&str>) -> bool {
    matches!(reason, Some("end_turn") | Some("stop"))
}

/// Returns true when the response JSON indicates the model emitted tool calls.
///
/// Detects both Anthropic-style `content` arrays with `"type": "tool_use"` and
/// OpenAI-style `choices[*].message.tool_calls` arrays that are non-empty.
pub fn response_has_tool_calls(value: &Value) -> bool {
    // Anthropic: content array with any object whose type == "tool_use"
    if let Some(content) = value.get("content").and_then(|c| c.as_array()) {
        for item in content {
            if item.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                return true;
            }
        }
    }
    // OpenAI: choices[*].message.tool_calls is a non-empty array
    if let Some(choices) = value.get("choices").and_then(|c| c.as_array()) {
        for choice in choices {
            if let Some(tool_calls) = choice
                .get("message")
                .and_then(|m| m.get("tool_calls"))
                .and_then(|t| t.as_array())
            {
                if !tool_calls.is_empty() {
                    return true;
                }
            }
        }
    }
    false
}

/// Writes trajectory verdict metadata into the provided JSON value.
///
/// The `recommended_followup` key is included only when `outcome.recommended_followup`
/// is `Some`.
pub fn append_trajectory_verdict_metadata(metadata: &mut Value, outcome: &VerdictOutcome) {
    let mut verdict_obj = json!({
        "verdict": outcome.verdict.as_str(),
        "reasons": outcome.reasons,
        "version": TRAJECTORY_VERDICT_VERSION,
    });
    if let Some(followup) = outcome.recommended_followup {
        verdict_obj["recommended_followup"] = json!(followup);
    }
    metadata["trajectory_verdict"] = verdict_obj;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::verdict::TrajectoryVerdict;

    #[test]
    fn terminal_finish_reason_end_turn_and_stop_are_true() {
        assert!(is_terminal_finish_reason(Some("end_turn")));
        assert!(is_terminal_finish_reason(Some("stop")));
    }

    #[test]
    fn terminal_finish_reason_tool_use_and_none_are_false() {
        assert!(!is_terminal_finish_reason(Some("tool_use")));
        assert!(!is_terminal_finish_reason(None));
    }

    #[test]
    fn response_has_tool_calls_detects_anthropic_tool_use() {
        let resp = json!({
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "tool_use", "id": "tool1", "name": "Bash", "input": {"command": "ls"}}
            ]
        });
        assert!(response_has_tool_calls(&resp));
    }

    #[test]
    fn response_has_tool_calls_detects_openai_tool_calls() {
        let resp = json!({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {"id": "call1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}
                        ]
                    }
                }
            ]
        });
        assert!(response_has_tool_calls(&resp));
    }

    #[test]
    fn response_has_tool_calls_no_tool_use_returns_false() {
        let resp = json!({
            "content": [
                {"type": "text", "text": "no tools here"}
            ]
        });
        assert!(!response_has_tool_calls(&resp));
    }

    #[test]
    fn response_has_tool_calls_openai_empty_tool_calls_returns_false() {
        let resp = json!({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "hello",
                        "tool_calls": []
                    }
                }
            ]
        });
        assert!(!response_has_tool_calls(&resp));
    }

    #[test]
    fn append_verdict_metadata_omits_followup_when_none() {
        let mut metadata = json!({});
        let outcome = VerdictOutcome {
            verdict: TrajectoryVerdict::Succeeded,
            reasons: vec!["edited_and_validated"],
            recommended_followup: None,
        };
        append_trajectory_verdict_metadata(&mut metadata, &outcome);

        let v = &metadata["trajectory_verdict"];
        assert_eq!(v["verdict"], "succeeded");
        assert_eq!(v["reasons"], json!(["edited_and_validated"]));
        assert_eq!(v["version"], TRAJECTORY_VERDICT_VERSION);
        assert!(!v
            .get("recommended_followup")
            .map(|f| f.is_string())
            .unwrap_or(false));
    }

    #[test]
    fn append_verdict_metadata_includes_followup_when_some() {
        let mut metadata = json!({});
        let outcome = VerdictOutcome {
            verdict: TrajectoryVerdict::Failed,
            reasons: vec!["no_edits"],
            recommended_followup: Some("escalate_strong"),
        };
        append_trajectory_verdict_metadata(&mut metadata, &outcome);

        let v = &metadata["trajectory_verdict"];
        assert_eq!(v["verdict"], "failed");
        assert_eq!(v["reasons"], json!(["no_edits"]));
        assert_eq!(v["version"], TRAJECTORY_VERDICT_VERSION);
        assert_eq!(v["recommended_followup"], "escalate_strong");
    }
}
