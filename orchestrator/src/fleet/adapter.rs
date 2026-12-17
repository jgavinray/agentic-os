use serde_json::{json, Value};

use crate::fleet::config::{BackendConfig, BackendKind, ModelFamily, PrefixMode, ReasoningEffort};

/// Apply model-family-specific native reasoning parameters, temperature safety
/// bounds, and protocol normalization directly onto an outgoing JSON request.
///
/// In `PrefixMode::Strict`, this function never modifies `system` or `tools`.
pub fn apply_model_adapter(
    req: &mut Value,
    backend: &BackendConfig,
    effort: ReasoningEffort,
    is_anthropic_endpoint: bool,
    prefix_mode: PrefixMode,
) {
    req["model"] = Value::String(backend.model.clone());
    let family = backend.effective_family();

    // Temperature handling: never force 0.1/0.2 onto reasoning models.
    // Respect client temperature, apply optional backend default, and clamp
    // against `min_temperature` (e.g. >= 0.6 to avoid temperature=0 TP deadlocks).
    if req.get("temperature").is_none() {
        if let Some(default_temp) = backend.default_temperature {
            req["temperature"] = json!(default_temp);
        }
    }
    if let (Some(min_temp), Some(current)) = (
        backend.min_temperature,
        req.get("temperature").and_then(Value::as_f64),
    ) {
        if current < min_temp {
            tracing::debug!(
                backend_id = %backend.id,
                requested_temperature = current,
                clamped_temperature = min_temp,
                "clamping temperature up to backend min_temperature"
            );
            req["temperature"] = json!(min_temp);
        }
    }

    // TensorFold's native sampler requires `top_k` in 1..=56 whenever sampling
    // with temperature > 0 (missing `top_k` is treated as off on both OpenAI
    // chat/completions for dsv41 and Anthropic /v1/messages).
    let apply_top_k = backend.default_top_k.is_some()
        || backend.max_top_k.is_some()
        || (is_anthropic_endpoint && backend.kind == BackendKind::TensorFold);
    if apply_top_k {
        let effective_temp = req
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        if effective_temp > 0.0 {
            let max_k = backend
                .max_top_k
                .or_else(|| (backend.kind == BackendKind::TensorFold).then_some(56));
            let default_k = backend
                .default_top_k
                .or_else(|| (backend.kind == BackendKind::TensorFold).then_some(40));
            match req.get("top_k").and_then(Value::as_u64) {
                None | Some(0) => {
                    if let Some(k) = default_k {
                        let bounded = max_k.map_or(k, |limit| k.min(limit)).max(1);
                        req["top_k"] = json!(bounded);
                    }
                }
                Some(existing) => {
                    if let Some(limit) = max_k {
                        if existing > u64::from(limit) {
                            req["top_k"] = json!(limit.max(1));
                        }
                    }
                }
            }
        }
    }

    if !is_anthropic_endpoint {
        let effective_temp = req
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        if effective_temp > 0.0 {
            if req.get("top_p").is_none() {
                if let Some(top_p) = backend.default_top_p {
                    req["top_p"] = json!(top_p);
                }
            }
            if req.get("presence_penalty").is_none() {
                if let Some(penalty) = backend.default_presence_penalty {
                    req["presence_penalty"] = json!(penalty);
                }
            }
        }
    }

    if let Some(cap) = backend.max_output_tokens {
        if req
            .get("max_tokens")
            .and_then(Value::as_u64)
            .is_some_and(|v| v > cap)
        {
            req["max_tokens"] = json!(cap);
        }
        if !is_anthropic_endpoint
            && req
                .get("max_completion_tokens")
                .and_then(Value::as_u64)
                .is_some_and(|v| v > cap)
        {
            req["max_completion_tokens"] = json!(cap);
        }
    }

    // Only strip Anthropic extended-thinking fields when forwarding through LiteLLM
    // (which translates them into invalid OpenAI Responses fields). Direct vLLM
    // backends accept native reasoning kwargs cleanly.
    if is_anthropic_endpoint && backend.kind == BackendKind::LiteLlm {
        crate::anthropic::sanitize_litellm_request(req);
        return;
    }

    let has_tools = req
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);

    match family {
        ModelFamily::Glm53 => {
            // GLM-5.3 has mandatory reasoning (`low` | `high` | `max`).
            if !is_anthropic_endpoint {
                let glm_effort = match effort {
                    ReasoningEffort::Off | ReasoningEffort::Low => "low",
                    ReasoningEffort::Medium | ReasoningEffort::High => "high",
                    ReasoningEffort::Max => "max",
                };
                req["reasoning_effort"] = Value::String(glm_effort.to_string());
            }
        }
        ModelFamily::Glm53Flash => {
            if !is_anthropic_endpoint {
                let glm_effort = match effort {
                    ReasoningEffort::Off | ReasoningEffort::Low => "low",
                    ReasoningEffort::Medium | ReasoningEffort::High => "high",
                    ReasoningEffort::Max => "max",
                };
                req["reasoning_effort"] = Value::String(glm_effort.to_string());
                if has_tools {
                    ensure_chat_template_kwargs(req)
                        .insert("clear_thinking".to_string(), Value::Bool(false));
                    if is_stream && req.get("tool_stream").is_none() {
                        req["tool_stream"] = Value::Bool(true);
                    }
                }
            }
        }
        ModelFamily::DeepSeekV41Flash => {
            // Keep native Anthropic /v1/messages requests strictly Anthropic-shaped.
            if !is_anthropic_endpoint {
                if backend.kind == BackendKind::TensorFold {
                    // TensorFold's OpenAI endpoint expects string `reasoning_effort`
                    // (`none` | `minimal` | `low` | `medium` | `high` | `xhigh` | `max`).
                    let tf_effort = match effort {
                        ReasoningEffort::Off => "none",
                        ReasoningEffort::Low => "low",
                        ReasoningEffort::Medium => "medium",
                        ReasoningEffort::High => "high",
                        ReasoningEffort::Max => "max",
                    };
                    req["reasoning_effort"] = Value::String(tf_effort.to_string());
                } else {
                    // vLLM DeepSeek-V4.1 takes `enable_thinking` + numeric `reasoning_effort` (1..100)
                    // in `chat_template_kwargs`.
                    let (enable_thinking, numeric_effort) = match effort {
                        ReasoningEffort::Off => (false, None),
                        ReasoningEffort::Low => (true, Some(25)),
                        ReasoningEffort::Medium => (true, Some(50)),
                        ReasoningEffort::High => (true, Some(80)),
                        ReasoningEffort::Max => (true, Some(100)),
                    };
                    let kwargs = ensure_chat_template_kwargs(req);
                    kwargs.insert("enable_thinking".to_string(), Value::Bool(enable_thinking));
                    if let Some(level) = numeric_effort {
                        kwargs.insert("reasoning_effort".to_string(), json!(level));
                    }
                    // Remove top-level string `reasoning_effort` if present so vLLM's DeepSeek
                    // handler reads the numeric value cleanly from `chat_template_kwargs`.
                    if let Some(obj) = req.as_object_mut() {
                        if obj
                            .get("reasoning_effort")
                            .and_then(Value::as_str)
                            .is_some()
                        {
                            obj.remove("reasoning_effort");
                        }
                    }
                }
            }
        }
        ModelFamily::Qwen38Flash | ModelFamily::Qwen4 => {
            if !is_anthropic_endpoint {
                let budget = match effort {
                    ReasoningEffort::Off => None,
                    ReasoningEffort::Low => Some(2048),
                    ReasoningEffort::Medium => Some(8192),
                    ReasoningEffort::High => Some(16384),
                    ReasoningEffort::Max => Some(32768),
                };
                ensure_chat_template_kwargs(req)
                    .insert("enable_thinking".to_string(), Value::Bool(budget.is_some()));
                if let Some(tokens) = budget {
                    if req.get("thinking_token_budget").is_none() {
                        req["thinking_token_budget"] = json!(tokens);
                    }
                }
            }
        }
        ModelFamily::Generic => {
            if prefix_mode == PrefixMode::Legacy && !is_anthropic_endpoint {
                // Keep caller parameters untouched for generic backends.
            }
        }
    }
}

fn ensure_chat_template_kwargs(req: &mut Value) -> &mut serde_json::Map<String, Value> {
    if !req
        .get("chat_template_kwargs")
        .is_some_and(Value::is_object)
    {
        req["chat_template_kwargs"] = json!({});
    }
    req["chat_template_kwargs"]
        .as_object_mut()
        .expect("chat_template_kwargs initialized as object")
}

/// Fast, conservative heuristic token estimate (~3.5 chars/token) across system,
/// tools, and messages to feed the KV / prompt-size safety guard before dispatch.
pub fn estimate_prompt_tokens(req: &Value) -> usize {
    let mut chars: usize = 0;
    if let Some(sys) = req.get("system") {
        chars += json_text_len(sys);
    }
    if let Some(tools) = req.get("tools") {
        chars += tools.to_string().len();
    }
    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            chars += json_text_len(msg);
        }
    }
    // Divide by 3.5 (chars * 2 / 7) to err slightly conservative for code/JSON.
    (chars.saturating_mul(2) / 7).max(1)
}

fn json_text_len(val: &Value) -> usize {
    match val {
        Value::String(s) => s.len(),
        Value::Array(items) => items.iter().map(json_text_len).sum(),
        Value::Object(map) => map.values().map(json_text_len).sum(),
        _ => 0,
    }
}
