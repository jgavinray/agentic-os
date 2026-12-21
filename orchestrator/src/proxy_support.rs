use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::state::AppState;
use crate::telemetry;

pub(crate) fn merge_request_metadata(
    parts: impl IntoIterator<Item = Option<Value>>,
) -> Option<Value> {
    let mut merged = serde_json::Map::new();
    for part in parts.into_iter().flatten() {
        if let Some(object) = part.as_object() {
            for (key, value) in object {
                merged.insert(key.clone(), value.clone());
            }
        }
    }
    if merged.is_empty() {
        None
    } else {
        Some(Value::Object(merged))
    }
}

pub(crate) fn baseline_arm_selection(
    headers: &HeaderMap,
) -> Result<crate::adversarial_harness::BaselineArm, String> {
    crate::adversarial_harness::baseline_arm_from_header(
        headers
            .get(crate::adversarial_harness::BASELINE_ARM_HEADER)
            .and_then(|value| value.to_str().ok()),
    )
}

pub(crate) fn litellm_route(
    state: &AppState,
    namespace: &str,
    requested_model: Option<&str>,
) -> crate::litellm::RouteSelection {
    crate::litellm::route_for_request(
        &state.default_model,
        requested_model,
        namespace,
        state.prefix_cache_canary_enabled,
        &state.prefix_cache_canary_namespace_allowlist,
    )
}

pub(crate) fn extract_user_content_openai(payload: &Value) -> String {
    crate::anthropic_user_content::extract_user_content_from_messages(payload)
}

/// Derive a deterministic per-conversation sticky key from the conversation root
/// (system prompt + first real user message). This keeps multi-turn tool loops
/// sticky on one warm KV-cached backend while letting brand-new conversations
/// under the same API key / namespace route fresh across the fleet.
///
/// True when the NEWEST turn of the request carries tool results — i.e. this
/// request is a tool-loop follow-up, not a fresh user turn. Scans only the
/// last message: any conversation that ever had a tool call would otherwise
/// return true forever and never fire the NewUserMessage boundary.
/// OpenAI: last message `role:"tool"`. Anthropic: last message is a user
/// message whose content array contains a `tool_result` block.
pub(crate) fn payload_has_tool_results(payload: &Value) -> bool {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return false;
    };
    let Some(last) = messages.last() else {
        return false;
    };
    if last.get("role").and_then(Value::as_str) == Some("tool") {
        return true;
    }
    last.get("content")
        .and_then(Value::as_array)
        .is_some_and(|blocks| {
            blocks
                .iter()
                .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
        })
}

/// Deterministic UUID from arbitrary byte parts (sha256, first 16 bytes).
/// Used to derive stable affinity keys from non-UUID strings.
pub(crate) fn seeded_uuid(parts: &[&[u8]]) -> uuid::Uuid {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
        hasher.update(b"\x1e");
    }
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    uuid::Uuid::from_bytes(bytes)
}

/// Swarm review item 9: the sticky affinity key combines the agent id with
/// the conversation key. Two parallel subagents sending the same opening
/// prompt (same system + first user message) previously hashed to the same
/// key and shared affinity; scoping by agent id keeps their trajectories
/// independent. `agent_id` absent keeps the raw key (single-agent flows).
pub(crate) fn agent_scoped_sticky_key(
    agent_id: Option<&str>,
    conversation_id: Option<uuid::Uuid>,
    payload: &Value,
) -> Option<uuid::Uuid> {
    let base = conversation_id.or_else(|| conversation_sticky_key(payload))?;
    match agent_id {
        Some(agent) => Some(seeded_uuid(&[agent.as_bytes(), base.as_bytes()])),
        None => Some(base),
    }
}

pub(crate) fn conversation_sticky_key(payload: &Value) -> Option<uuid::Uuid> {
    use sha2::{Digest, Sha256};

    let first_user = crate::anthropic_user_content::extract_first_real_user_text(payload);
    if first_user.trim().is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    if let Some(sys) = payload.get("system") {
        hasher.update(sys.to_string().as_bytes());
    } else if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
        if let Some(sys_msg) = msgs.iter().find(|m| {
            matches!(
                m.get("role").and_then(Value::as_str),
                Some("system" | "developer")
            )
        }) {
            hasher.update(sys_msg.to_string().as_bytes());
        }
    }
    hasher.update(b"\x1e");
    hasher.update(first_user.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    Some(uuid::Uuid::from_bytes(bytes))
}

#[derive(Clone, Debug)]
pub(crate) struct UpstreamEndpoint {
    pub(crate) backend_id: Option<String>,
    pub(crate) base_url: String,
    pub(crate) api_key: String,
    pub(crate) vllm_metrics_url: Option<String>,
}

impl UpstreamEndpoint {
    pub(crate) fn from_backend(backend: &crate::fleet::BackendConfig) -> Self {
        Self {
            backend_id: Some(backend.id.clone()),
            base_url: backend.trimmed_base_url(),
            api_key: backend.api_key.clone(),
            vllm_metrics_url: backend.vllm_metrics_url.clone(),
        }
    }

    pub(crate) fn from_litellm(state: &AppState) -> Option<Self> {
        let base_url = state.litellm_url.as_deref()?.to_string();
        Some(Self {
            backend_id: None,
            base_url,
            api_key: state.litellm_key.clone(),
            vllm_metrics_url: state.vllm_metrics_url.clone(),
        })
    }
}

pub(crate) async fn dispatch_non_streaming_raw(
    state: &AppState,
    endpoint: &UpstreamEndpoint,
    openai_req: &Value,
    finalizer: &crate::litellm::LiteLlmCallFinalizer,
) -> Result<(Value, u64), Response> {
    let url = format!("{}/chat/completions", endpoint.base_url);
    let started = std::time::Instant::now();
    let mut req_builder = state.http.post(&url).json(openai_req);
    if !endpoint.api_key.is_empty() {
        req_builder = req_builder.bearer_auth(&endpoint.api_key);
    }
    let response = match req_builder.send().await {
        Ok(r) => Ok(r),
        Err(e) => {
            if let Some(id) = endpoint.backend_id.as_deref() {
                state.fleet.record_failure(id);
            }
            telemetry::record_upstream_litellm("chat_completions", started.elapsed(), "error");
            telemetry::record_upstream_litellm_error(
                "chat_completions",
                telemetry::reqwest_error_kind(&e),
            );
            finalizer
                .finalize(
                    crate::litellm::TerminalStatus::NetworkError,
                    Some(telemetry::reqwest_error_kind(&e)),
                    Some(&e.to_string()),
                    crate::litellm::ProviderCacheCounters::default(),
                )
                .await;
            Err((
                StatusCode::BAD_GATEWAY,
                axum::Json(
                    serde_json::json!({"error": "upstream_unreachable", "detail": e.to_string()}),
                ),
            )
                .into_response())
        }
    }?;

    let status = response.status();
    telemetry::record_upstream_litellm(
        "chat_completions",
        started.elapsed(),
        &status.as_u16().to_string(),
    );
    if !status.is_success() {
        if status.is_server_error() {
            if let Some(id) = endpoint.backend_id.as_deref() {
                state.fleet.record_failure(id);
            }
        }
        telemetry::record_upstream_litellm_error(
            "chat_completions",
            telemetry::upstream_error_kind(status),
        );
    }
    let latency_ms = started.elapsed().as_millis() as u64;
    let value = match response.json::<Value>().await {
        Ok(value) => value,
        Err(e) => {
            telemetry::record_upstream_litellm_error("chat_completions", "parse");
            finalizer
                .finalize(
                    crate::litellm::TerminalStatus::ParseError,
                    Some("parse"),
                    Some(&e.to_string()),
                    crate::litellm::ProviderCacheCounters::default(),
                )
                .await;
            return Err((
                StatusCode::BAD_GATEWAY,
                axum::Json(serde_json::json!({"error": "upstream_parse_error"})),
            )
                .into_response());
        }
    };
    if !status.is_success() {
        finalizer
            .finalize(
                crate::litellm::TerminalStatus::HttpError,
                Some(telemetry::upstream_error_kind(status)),
                Some("upstream returned non-success status"),
                crate::litellm::ProviderCacheCounters::from_value(&value),
            )
            .await;
        return Err((status, axum::Json(value)).into_response());
    }
    if let Some(id) = endpoint.backend_id.as_deref() {
        state.fleet.record_success(id);
    }
    finalizer
        .finalize(
            crate::litellm::TerminalStatus::Success,
            None,
            None,
            crate::litellm::ProviderCacheCounters::from_value(&value),
        )
        .await;
    Ok((value, latency_ms))
}

#[cfg(test)]
mod tests {
    use super::{
        agent_scoped_sticky_key, conversation_sticky_key, payload_has_tool_results, seeded_uuid,
    };
    use serde_json::json;

    #[test]
    fn agent_scoped_sticky_key_separates_parallel_agents_with_same_prompt() {
        // Swarm review item 9: two parallel subagents sending the identical
        // opening prompt previously hashed to the same sticky key and shared
        // affinity. Scoping by agent id keeps them independent.
        let payload = json!({
            "messages": [
                {"role": "user", "content": "Review this code"}
            ]
        });
        let a = agent_scoped_sticky_key(Some("agent-alpha"), None, &payload).unwrap();
        let b = agent_scoped_sticky_key(Some("agent-beta"), None, &payload).unwrap();
        assert_ne!(a, b);
        // Same agent, same prompt → stable key across turns.
        let a2 = agent_scoped_sticky_key(Some("agent-alpha"), None, &payload).unwrap();
        assert_eq!(a, a2);
        // Explicit conversation id beats the prompt hash; agent scoping
        // still applies on top.
        let conv = uuid::Uuid::new_v4();
        let c1 = agent_scoped_sticky_key(Some("agent-alpha"), Some(conv), &payload).unwrap();
        let c2 = agent_scoped_sticky_key(Some("agent-beta"), Some(conv), &payload).unwrap();
        assert_ne!(c1, c2);
        // No agent id → raw conversation key (single-agent flows unchanged).
        let raw = agent_scoped_sticky_key(None, Some(conv), &payload).unwrap();
        assert_eq!(raw, conv);
    }

    #[test]
    fn seeded_uuid_is_deterministic_and_part_sensitive() {
        let a = seeded_uuid(&[b"alpha", b"conv"]);
        let a2 = seeded_uuid(&[b"alpha", b"conv"]);
        let b = seeded_uuid(&[b"beta", b"conv"]);
        assert_eq!(a, a2);
        assert_ne!(a, b);
    }

    #[test]
    fn conversation_sticky_key_is_stable_across_turns_and_isolates_new_conversations() {
        let conv_a_turn1 = json!({
            "messages": [
                {"role": "system", "content": "You are omp."},
                {"role": "user", "content": "Implement parser in src/parser.rs"}
            ]
        });
        let conv_a_turn2 = json!({
            "messages": [
                {"role": "system", "content": "You are omp."},
                {"role": "user", "content": "Implement parser in src/parser.rs"},
                {"role": "assistant", "content": "Working on it."},
                {"role": "user", "content": "Please continue"}
            ]
        });
        let conv_b = json!({
            "messages": [
                {"role": "system", "content": "You are omp."},
                {"role": "user", "content": "Explain how TCP congestion control works."}
            ]
        });

        let k1 = conversation_sticky_key(&conv_a_turn1).expect("turn 1 key");
        let k2 = conversation_sticky_key(&conv_a_turn2).expect("turn 2 key");
        let k_other = conversation_sticky_key(&conv_b).expect("other conv key");
        assert_eq!(k1, k2);
        assert_ne!(k1, k_other);
    }

    #[test]
    fn payload_tool_result_detection() {
        // OpenAI: newest message is a tool result -> follow-up
        let openai_tool = json!({"messages": [
            {"role": "user", "content": "edit it"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"}
        ]});
        assert!(payload_has_tool_results(&openai_tool));

        // Anthropic: newest message is a user turn carrying a tool_result block
        let anthropic_tool = json!({"messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}
        ]});
        assert!(payload_has_tool_results(&anthropic_tool));

        // Fresh user turn -> not a follow-up
        let fresh = json!({"messages": [
            {"role": "user", "content": "hello"}
        ]});
        assert!(!payload_has_tool_results(&fresh));

        // Regression: a conversation that had tool calls EARLIER but whose
        // newest turn is a fresh user message must NOT count as a follow-up
        // (else the NewUserMessage boundary never fires).
        let stale_tools = json!({"messages": [
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
            {"role": "assistant", "content": "All done."},
            {"role": "user", "content": "new question entirely"}
        ]});
        assert!(!payload_has_tool_results(&stale_tools));

        let no_messages = json!({"prompt": "hi"});
        assert!(!payload_has_tool_results(&no_messages));
    }
}
