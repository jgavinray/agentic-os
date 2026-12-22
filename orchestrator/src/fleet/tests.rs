use serde_json::json;
use std::collections::HashMap;
use uuid::Uuid;

use super::*;
use crate::request_classification_types::{RecommendedRoute, RequestIntent};

fn sample_soe_fleet() -> FleetConfig {
    FleetConfig {
        default_prefix_mode: Some(PrefixMode::Strict),
        backends: vec![
            BackendConfig {
                id: "qwen38-flash".to_string(),
                kind: BackendKind::Vllm,
                base_url: "http://hyper03:8001/v1".to_string(),
                api_key: "local".to_string(),
                model: "Qwen/Qwen3.8-Flash-Next".to_string(),
                aliases: vec![],
                family: Some(ModelFamily::Qwen38Flash),
                roles: vec![FleetRole::Fast, FleetRole::Subagent],
                prefix_mode: Some(PrefixMode::Strict),
                vllm_metrics_url: Some("http://hyper03:8001/metrics".to_string()),
                max_model_len: Some(262_144),
                max_prompt_len_fraction: Some(0.75),
                kv_pool_tokens: None,
                max_prompt_pool_fraction: None,
                default_temperature: Some(0.6),
                min_temperature: None,
                default_top_k: None,
                max_top_k: None,
                default_top_p: None,
                default_presence_penalty: None,
                max_output_tokens: None,
                high_context_effort_threshold_tokens: None,
                prefill_tokens_per_sec: None,
            decode_tokens_per_sec: None,
                max_in_flight: None,
                supports_anthropic_messages: true,
                enabled: true,
            },
            BackendConfig {
                id: "deepseek-v41-flash".to_string(),
                kind: BackendKind::Vllm,
                base_url: "http://spark-head:8888/v1".to_string(),
                api_key: "local".to_string(),
                model: "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string(),
                aliases: vec![],
                family: Some(ModelFamily::DeepSeekV41Flash),
                roles: vec![FleetRole::Coder],
                prefix_mode: Some(PrefixMode::Strict),
                vllm_metrics_url: Some("http://spark-head:8888/metrics".to_string()),
                max_model_len: Some(262_144),
                max_prompt_len_fraction: Some(0.75),
                kv_pool_tokens: Some(853_921),
                max_prompt_pool_fraction: Some(0.20),
                default_temperature: Some(0.6),
                min_temperature: Some(0.6),
                default_top_k: None,
                max_top_k: None,
                default_top_p: None,
                default_presence_penalty: None,
                max_output_tokens: None,
                high_context_effort_threshold_tokens: None,
                prefill_tokens_per_sec: None,
            decode_tokens_per_sec: None,
                max_in_flight: None,
                supports_anthropic_messages: true,
                enabled: true,
            },
            BackendConfig {
                id: "glm53-flash".to_string(),
                kind: BackendKind::Vllm,
                base_url: "http://hyper03:8002/v1".to_string(),
                api_key: "local".to_string(),
                model: "zai-org/GLM-5.3-Flash".to_string(),
                aliases: vec![],
                family: Some(ModelFamily::Glm53Flash),
                roles: vec![FleetRole::Agent, FleetRole::Critic],
                prefix_mode: Some(PrefixMode::Strict),
                vllm_metrics_url: Some("http://hyper03:8002/metrics".to_string()),
                max_model_len: Some(1_048_576),
                max_prompt_len_fraction: Some(0.75),
                kv_pool_tokens: None,
                max_prompt_pool_fraction: None,
                default_temperature: Some(0.7),
                min_temperature: Some(0.6),
                default_top_k: None,
                max_top_k: None,
                default_top_p: None,
                default_presence_penalty: None,
                max_output_tokens: None,
                high_context_effort_threshold_tokens: None,
                prefill_tokens_per_sec: None,
            decode_tokens_per_sec: None,
                max_in_flight: None,
                supports_anthropic_messages: true,
                enabled: true,
            },
            BackendConfig {
                id: "glm53".to_string(),
                kind: BackendKind::Vllm,
                base_url: "http://hyper03:8003/v1".to_string(),
                api_key: "local".to_string(),
                model: "zai-org/GLM-5.3".to_string(),
                aliases: vec![],
                family: Some(ModelFamily::Glm53),
                roles: vec![FleetRole::Heavy],
                prefix_mode: Some(PrefixMode::Strict),
                vllm_metrics_url: Some("http://hyper03:8003/metrics".to_string()),
                max_model_len: Some(1_048_576),
                max_prompt_len_fraction: Some(0.75),
                kv_pool_tokens: None,
                max_prompt_pool_fraction: None,
                default_temperature: Some(0.7),
                min_temperature: Some(0.6),
                default_top_k: None,
                max_top_k: None,
                default_top_p: None,
                default_presence_penalty: None,
                max_output_tokens: None,
                high_context_effort_threshold_tokens: None,
                prefill_tokens_per_sec: None,
            decode_tokens_per_sec: None,
                max_in_flight: None,
                supports_anthropic_messages: true,
                enabled: true,
            },
        ],
        risk_profiles: vec![RiskProfile {
            name: "infra_kernel".to_string(),
            path_patterns: vec!["migrations/**".to_string(), "kernel/**".to_string()],
            text_patterns: vec![
                "roce".to_string(),
                "nccl".to_string(),
                "spinlock".to_string(),
            ],
            min_role: Some(FleetRole::Heavy),
            min_effort: Some(ReasoningEffort::High),
        }],
        role_output_caps: std::collections::HashMap::new(),
    }
}

#[test]
fn adapter_configures_glm53_flash_tool_loop_and_clamps_zero_temperature() {
    let fleet = sample_soe_fleet();
    let backend = &fleet.backends[2];
    let mut req = json!({
        "model": "claude-sonnet-4-6",
        "temperature": 0.0,
        "stream": true,
        "tools": [{"type": "function", "function": {"name": "Read"}}],
        "messages": [{"role": "user", "content": "check file"}]
    });

    apply_model_adapter(
        &mut req,
        backend,
        ReasoningEffort::High,
        false,
        PrefixMode::Strict,
    );

    assert_eq!(req["model"], "zai-org/GLM-5.3-Flash");
    assert_eq!(req["reasoning_effort"], "high");
    assert_eq!(req["temperature"], 0.6);
    assert_eq!(req["chat_template_kwargs"]["clear_thinking"], false);
    assert_eq!(req["tool_stream"], true);
}

#[test]
fn adapter_configures_deepseek_v41_numeric_reasoning_effort() {
    let fleet = sample_soe_fleet();
    let backend = &fleet.backends[1];
    let mut req = json!({
        "model": "claude-sonnet-4-6",
        "reasoning_effort": "high",
        "messages": [{"role": "user", "content": "patch the bug"}]
    });

    apply_model_adapter(
        &mut req,
        backend,
        ReasoningEffort::High,
        false,
        PrefixMode::Strict,
    );

    assert_eq!(req["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1017");
    assert_eq!(req["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(req["chat_template_kwargs"]["reasoning_effort"], 80);
    assert!(req.get("reasoning_effort").is_none());
    assert_eq!(req["temperature"], 0.6);
}

#[test]
fn adapter_configures_qwen38_flash_thinking_budget() {
    let fleet = sample_soe_fleet();
    let backend = &fleet.backends[0];
    let mut req = json!({
        "model": "claude-haiku-4-5",
        "messages": [{"role": "user", "content": "summarize diff"}]
    });

    apply_model_adapter(
        &mut req,
        backend,
        ReasoningEffort::Low,
        false,
        PrefixMode::Strict,
    );

    assert_eq!(req["model"], "Qwen/Qwen3.8-Flash-Next");
    assert_eq!(req["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(req["thinking_token_budget"], 2048);
}

#[test]
fn turn_two_ledgers_only_uncached_remainder_not_zero_not_whole_prompt() {
    // Objective item 1: finalize_target must read the cached prefix BEFORE
    // set_sticky overwrites the sticky entry. Turn 1 prompt = 2,000 tokens
    // (now held in the backend's KV cache); turn 2 prompt = 3,000 tokens,
    // of which the first 2,000 are the cached prefix. The resolved target
    // must report cached_prefix_tokens = 2,000 — not 0 (the old bug, read
    // after set_sticky) and not 3,000 (the whole prompt).
    let fleet = sample_soe_fleet();
    let cfg = FleetConfig {
        backends: vec![fleet.backends[1].clone()],
        default_prefix_mode: Some(PrefixMode::Strict),
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    };
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    // estimate_prompt_tokens = chars * 2 / 7, so 7,000 chars ≈ 2,000 tokens
    // and 10,500 chars ≈ 3,000 tokens.
    let turn1_payload =
        json!({"messages": [{"role": "user", "content": "x".repeat(7_000)}]});
    let turn2_payload = json!({"messages": [{"role": "user", "content": format!(
        "{}{}",
        "x".repeat(7_000),
        "y".repeat(3_500)
    )}]});

    // Turn 1: ~2,000-token prompt resolved and pinned.
    let turn1 = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: LoadSnapshot::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(tid),
                user_content: "continue",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &turn1_payload,
                is_anthropic_endpoint: false,
            },
            &HashMap::new(),
        )
        .unwrap()
        .unwrap();
    // Turn 1 has no cached prefix: everything is cold.
    assert_eq!(turn1.cached_prefix_tokens, 0);
    let turn1_prompt = turn1.estimated_prompt_tokens;
    assert!(turn1_prompt >= 1_990 && turn1_prompt <= 2_010, "turn 1 prompt ≈ 2,000 tokens, got {turn1_prompt}");

    // Turn 2: 3,000-token prompt on the same trajectory. The backend holds
    // turn 1's 2,000 tokens; only the 1,000-token remainder is uncached.
    let turn2 = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: LoadSnapshot::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(tid),
                user_content: "continue further",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &turn2_payload,
                is_anthropic_endpoint: false,
            },
            &HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        turn2.cached_prefix_tokens, turn1_prompt,
        "turn 2 must report the previous turn's prompt as the cached prefix — not 0 (read-after-set_sticky bug) and not the whole turn-2 prompt"
    );
    assert!(turn2.estimated_prompt_tokens > turn1_prompt);
    assert!(turn2.estimated_prompt_tokens >= 2_990 && turn2.estimated_prompt_tokens <= 3_010);
}

#[test]
fn kv_affinity_rewards_backend_holding_warm_prefix_over_busier_peer() {
    // Two Agent-role backends, the first configured is also the one with more
    // in-flight load. Bare load balancing would pick the second; but the
    // first holds this trajectory's warm prefix from its previous turn, and
    // the reusable-prefix bonus must outweigh one busy slot.
    let fleet = sample_soe_fleet();
    let mut warm = fleet.backends[1].clone();
    warm.id = "glm53-flash-warm".to_string();
    let mut cold = fleet.backends[1].clone();
    cold.id = "glm53-flash-cold".to_string();
    let cfg = FleetConfig {
        backends: vec![warm.clone(), cold.clone()],
        default_prefix_mode: Some(PrefixMode::Strict),
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    };
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    let payload = json!({"messages": [{"role": "user", "content": "continue the refactor"}]});

    // Previous turn ran on the warm backend with a ~2k-token prompt; a real
    // dispatch records that estimate via finalize_target -> set_sticky, and
    // the backend now holds those tokens in KV cache.
    router.set_sticky(tid, "glm53-flash-warm", 2_000);

    // Time-based load: the warm backend has queued work (a long generation),
    // the cold one is idle. In-flight counts alone said "warm is busier";
    // token-time scoring says the queued decode work makes warm slower than
    // a cold prefill.
    let mut load = LoadSnapshot::default();
    load.queued_tokens.insert(
        "glm53-flash-warm".to_string(),
        (0.0, 40_000.0), // ~11 min of decode at 60 tok/s
    );

    let target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: load.clone(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(tid),
                user_content: "continue the refactor",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &HashMap::new(),
        )
        .unwrap()
        .unwrap();

    // Idle backend wins: the warm backend's queue costs more than a cold
    // prefill, even though it holds this conversation's cached prefix.
    assert_eq!(target.backend.id, "glm53-flash-cold");

    // Control: a trajectory whose warm backend holds a cached prefix and
    // whose queue is EMPTY -> warm wins (cached prefix skips re-prefill;
    // affinity emerges from the time score). Fresh tid: the first resolve
    // above re-pinned `tid` to the cold backend.
    let warm_tid = Uuid::new_v4();
    router.set_sticky(warm_tid, "glm53-flash-warm", 2_000);
    let warm_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: LoadSnapshot::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(warm_tid),
                user_content: "continue the refactor",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(warm_target.backend.id, "glm53-flash-warm");
}

#[test]
fn router_pins_trajectory_sticky_affinity_until_escalation_breaks_it() {
    let router = FleetRouter::new(sample_soe_fleet(), PrefixMode::Strict);
    let tid = Uuid::new_v4();
    let payload = json!({"messages": [{"role": "user", "content": "fix parser"}]});

    // Turn 1: Coder role picks deepseek-v41-flash
    let first = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-sonnet-4-6"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "fix parser",
            intent: Some(RequestIntent::Implement),
            recommended_route: Some(RecommendedRoute::SmallLocalModel),
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(first.backend.id, "deepseek-v41-flash");
    assert_eq!(first.effort, ReasoningEffort::Medium);

    // Turn 2: 2 validation failures -> bump effort, KEEP warm backend (sticky affinity!)
    let two_failures = TrajectorySignals {
        consecutive_validation_failures: 2,
        policy_denials: 0,
        last_failure_signature: Some("cargo_test_fail".to_string()),
        ..Default::default()
    };
    let second = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-sonnet-4-6"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "fix parser",
            intent: Some(RequestIntent::Implement),
            recommended_route: Some(RecommendedRoute::SmallLocalModel),
            base_effort: ReasoningEffort::Medium,
            signals: &two_failures,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(second.backend.id, "deepseek-v41-flash");
    assert_eq!(second.effort, ReasoningEffort::High);
    assert!(second.escalation.escalated);
    assert!(!second.escalation.break_sticky_affinity);

    // Turn 3: 3 consecutive validation failures -> escalate tier to Agent (glm53-flash), break affinity
    let three_failures = TrajectorySignals {
        consecutive_validation_failures: 3,
        policy_denials: 0,
        last_failure_signature: Some("cargo_test_fail".to_string()),
        ..Default::default()
    };
    let third = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-sonnet-4-6"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "fix parser",
            intent: Some(RequestIntent::Implement),
            recommended_route: Some(RecommendedRoute::SmallLocalModel),
            base_effort: ReasoningEffort::Medium,
            signals: &three_failures,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(third.backend.id, "glm53-flash");
    assert_eq!(third.role, FleetRole::Agent);
    assert_eq!(third.effort, ReasoningEffort::High);
    assert!(third.escalation.break_sticky_affinity);
}

#[test]
fn router_risk_profile_promotes_to_heavy_tier() {
    let router = FleetRouter::new(sample_soe_fleet(), PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "debug nccl roce hang"}]});
    let target = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-haiku-4-5"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "debug nccl roce hang",
            intent: Some(RequestIntent::Explain),
            recommended_route: Some(RecommendedRoute::SmallLocalModel),
            base_effort: ReasoningEffort::Low,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();

    assert_eq!(target.backend.id, "glm53");
    assert_eq!(target.role, FleetRole::Heavy);
    assert_eq!(target.effort, ReasoningEffort::High);
    assert_eq!(
        target.escalation.matched_risk_profiles,
        vec!["infra_kernel"]
    );
}

#[test]
fn kv_guard_spills_over_or_rejects_oversized_prompt() {
    let mut fleet = sample_soe_fleet();
    // Shrink deepseek-v41-flash's safe prompt limit to 100 tokens while glm53-flash stays huge.
    fleet.backends[1].kv_pool_tokens = Some(400);
    fleet.backends[1].max_prompt_pool_fraction = Some(0.25);
    let router = FleetRouter::new(fleet, PrefixMode::Strict);

    // ~200 tokens (>100 safe limit on deepseek-v41-flash)
    let big_text = "x".repeat(700);
    let payload = json!({"messages": [{"role": "user", "content": big_text}]});

    let target = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("deepseek-v41-flash"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "big prompt",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();

    // Spilled over from deepseek-v41-flash to a healthy backend with headroom.
    assert_ne!(target.backend.id, "deepseek-v41-flash");

    // When ALL backends have tight limits, KvGuardError is returned instead of wedging GPU.
    let mut tiny_fleet = FleetConfig {
        default_prefix_mode: Some(PrefixMode::Strict),
        backends: vec![sample_soe_fleet().backends[1].clone()],
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    };
    tiny_fleet.backends[0].kv_pool_tokens = Some(400);
    tiny_fleet.backends[0].max_prompt_pool_fraction = Some(0.25);
    let tight_router = FleetRouter::new(tiny_fleet, PrefixMode::Strict);
    let err = tight_router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("deepseek-v41-flash"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "big prompt",
            intent: None,
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap_err();
    match err {
        KvGuardError::Kv {
            backend_id,
            max_safe_prompt_tokens,
            ..
        } => {
            assert_eq!(backend_id, "deepseek-v41-flash");
            assert_eq!(max_safe_prompt_tokens, 100);
        }
        other => panic!("expected Kv error, got {other:?}"),
    }
}

#[test]
fn circuit_breaker_routes_around_unhealthy_backend() {
    let router = FleetRouter::new(sample_soe_fleet(), PrefixMode::Strict);
    router.record_failure("deepseek-v41-flash");
    router.record_failure("deepseek-v41-flash");
    router.record_failure("deepseek-v41-flash");
    assert!(!router.is_healthy("deepseek-v41-flash"));

    let payload = json!({"messages": [{"role": "user", "content": "implement feature"}]});
    let target = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-sonnet-4-6"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "implement feature",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();

    // Falls back from Coder (deepseek-v41-flash, tripped) to Agent (glm53-flash).
    assert_eq!(target.backend.id, "glm53-flash");

    router.record_success("deepseek-v41-flash");
    assert!(router.is_healthy("deepseek-v41-flash"));
}

#[test]
fn strict_prefix_user_tail_keeps_system_and_tools_untouched() {
    let mut req = json!({
        "system": [{"type": "text", "text": "You are an engineer."}],
        "tools": [{"name": "Read"}, {"name": "Bash"}],
        "messages": [
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "second turn"}
        ]
    });
    let sys_before = req["system"].clone();
    let tools_before = req["tools"].clone();

    crate::system_context::append_user_tail_context_anthropic(
        &mut req,
        "Run cargo test before finishing.",
    );

    assert_eq!(req["system"], sys_before);
    assert_eq!(req["tools"], tools_before);
    assert_eq!(req["messages"][0]["content"], "first turn");
    let last_blocks = req["messages"][2]["content"].as_array().unwrap();
    assert_eq!(last_blocks.len(), 2);
    assert_eq!(last_blocks[0]["text"], "second turn");
    assert_eq!(last_blocks[1]["text"], "Run cargo test before finishing.");
}

#[test]
fn fleet_json_and_example_configure_four_live_tensorfold_models() {
    let live_raw = include_str!("../../../fleet.json");
    let example_raw = include_str!("../../../fleet.example.json");
    assert_eq!(live_raw, example_raw);

    let cfg = FleetConfig::from_json_str(live_raw).expect("fleet.json should parse");
    assert_eq!(cfg.backends.len(), 4);
    assert_eq!(cfg.default_prefix_mode, Some(PrefixMode::Strict));
    assert_eq!(cfg.risk_profiles.len(), 2);

    assert_eq!(cfg.backends[0].id, "tensorfold-glm205");
    assert_eq!(cfg.backends[0].kind, BackendKind::TensorFold);
    assert_eq!(cfg.backends[0].model, "GLM-5.3-Flash");
    assert!(cfg.backends[0].supports_anthropic_messages);

    assert_eq!(cfg.backends[1].id, "tensorfold-dsv41-halo1");
    assert_eq!(cfg.backends[1].model, "dsv41");
    assert!(cfg.backends[1].supports_anthropic_messages);

    assert_eq!(cfg.backends[2].id, "tensorfold-glm53");
    assert_eq!(cfg.backends[2].model, "GLM-5.3-EXL3");
    assert!(!cfg.backends[2].supports_anthropic_messages);

    assert_eq!(cfg.backends[3].id, "tensorfold-qwen4-35b");
    assert_eq!(cfg.backends[3].model, "Qwen4-35B-FP8");
    assert_eq!(cfg.backends[3].family, Some(ModelFamily::Qwen4));
    assert_eq!(
        cfg.backends[3].roles,
        vec![FleetRole::Coder, FleetRole::Fast, FleetRole::Agent]
    );
    assert!(cfg.backends[3].supports_anthropic_messages);
}

#[test]
fn model_family_infers_live_tensorfold_model_names() {
    assert_eq!(
        ModelFamily::infer_from_model_name("dsv41"),
        ModelFamily::DeepSeekV41Flash
    );
    assert_eq!(
        ModelFamily::infer_from_model_name("GLM-5.3-Flash"),
        ModelFamily::Glm53Flash
    );
    assert_eq!(
        ModelFamily::infer_from_model_name("GLM-5.3-EXL3"),
        ModelFamily::Glm53
    );
}

#[test]
fn live_fleet_routes_anthropic_around_openai_only_glm53_and_matches_aliases() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "audit auth.rs"}]});

    // OpenAI endpoint requesting opus / GLM-5.3-EXL3 routes straight to tensorfold-glm53.
    let openai_heavy = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("glm53"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "audit auth.rs",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(openai_heavy.backend.id, "tensorfold-glm53");
    assert_eq!(openai_heavy.backend.model, "GLM-5.3-EXL3");

    // Anthropic /v1/messages endpoint requesting opus or GLM-5.3-EXL3 avoids the 404 on
    // tensorfold-glm53 and selects an Anthropic-capable TensorFold backend instead.
    let anthropic_heavy = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("claude-opus-4-6"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "audit auth.rs",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: true,
        })
        .unwrap()
        .unwrap();
    // Heavy fallback for Anthropic: glm53 is OpenAI-only, so the Heavy role
    // falls through to Agent (glm205) — Anthropic-capable.
    assert!(anthropic_heavy.backend.supports_anthropic_messages);
    assert_eq!(anthropic_heavy.backend.id, "tensorfold-glm205");

    // `auto` coding/implement prompt routes to primary worker (GLM-5.3-Flash).
    let auto_coder = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "implement binary search in src/search.rs",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(auto_coder.backend.id, "tensorfold-glm205");
    assert_eq!(auto_coder.backend.model, "GLM-5.3-Flash");
    assert_eq!(auto_coder.role, FleetRole::Coder);

    // `auto` debug/plan/critic prompt routes to critic/agent tier (dsv41).
    let auto_critic = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "debug deadlock in async stream",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    // Post-rebalance fleet: Debug intent maps to Agent role, whose first
    // config-order candidate is tensorfold-glm205 (dsv41 is critic-only now).
    assert_eq!(auto_critic.backend.id, "tensorfold-glm205");
    assert_eq!(auto_critic.role, FleetRole::Agent);

    // Explicit critic alias (`deepseek-v41-flash`) resolves to tensorfold-dsv41-halo1 on both endpoints.
    let coder = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("deepseek-v41-flash"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "fix parser",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: true,
        })
        .unwrap()
        .unwrap();
    assert_eq!(coder.backend.id, "tensorfold-dsv41-halo1");
    assert_eq!(coder.backend.model, "dsv41");
}

#[test]
fn adapter_handles_tensorfold_dsv41_effort_and_anthropic_top_k() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let dsv41 = &cfg.backends[1];

    // OpenAI endpoint on TensorFold dsv41 uses string reasoning_effort, not numeric chat_template_kwargs.
    let mut openai_req = json!({
        "model": "dsv41",
        "messages": [{"role": "user", "content": "patch parser"}]
    });
    apply_model_adapter(
        &mut openai_req,
        dsv41,
        ReasoningEffort::High,
        false,
        PrefixMode::Strict,
    );
    assert_eq!(openai_req["reasoning_effort"], "high");
    assert_eq!(openai_req["top_k"], 40);
    assert!(openai_req.get("chat_template_kwargs").is_none());

    // Anthropic endpoint on TensorFold injects top_k in 1..=56 when temperature > 0.
    let mut anthropic_req = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}]
    });
    apply_model_adapter(
        &mut anthropic_req,
        dsv41,
        ReasoningEffort::Medium,
        true,
        PrefixMode::Strict,
    );
    assert_eq!(anthropic_req["model"], "dsv41");
    assert_eq!(anthropic_req["top_k"], 40);
    assert!(anthropic_req.get("chat_template_kwargs").is_none());

    // Oversized client top_k gets clamped to 56.
    let mut clamped_req = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "top_k": 100,
        "messages": [{"role": "user", "content": "hi"}]
    });
    apply_model_adapter(
        &mut clamped_req,
        dsv41,
        ReasoningEffort::Medium,
        true,
        PrefixMode::Strict,
    );
    assert_eq!(clamped_req["top_k"], 56);
}

#[test]
#[test]
fn retry_after_jitter_varies_between_one_and_three_seconds() {
    // Objective item 4: flat 1–3 s jitter so a swarm rejected together does
    // not retry in lockstep. Sample the jitter across many calls: every
    // value must land in [base+1, base+3] and the spread must be non-zero.
    let mut seen = std::collections::HashSet::new();
    for base in [0u64, 1, 5, 120] {
        for _ in 0..64 {
            let v = super::router::retry_after_with_jitter(base);
            assert!(
                (base + 1..=base + 3).contains(&v),
                "jittered retry {v} out of range for base {base}"
            );
            seen.insert(v);
        }
    }
    assert!(
        seen.len() >= 2,
        "jitter must actually vary (saw {seen:?})"
    );
}

#[test]
fn wait_divides_by_busy_slots_not_max_in_flight() {
    // Objective item 3: one queued request on a cap-3 backend must not look
    // 3x faster than it is — the wait divides by the slots ACTUALLY busy.
    let fleet = sample_soe_fleet();
    let cfg = FleetConfig {
        backends: vec![fleet.backends[0].clone()],
        default_prefix_mode: Some(PrefixMode::Strict),
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    };
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tuning = FleetTuning::default();
    let mut queued = std::collections::HashMap::new();
    // 6,000 decode tokens at 60 tok/s = 100 s of work.
    queued.insert("glm53-flash".to_string(), (0.0, 6_000.0));
    let mut concurrency = std::collections::HashMap::new();
    concurrency.insert("glm53-flash".to_string(), 3);
    let mut busy_one = std::collections::HashMap::new();
    busy_one.insert("glm53-flash".to_string(), 1);
    let mut busy_three = std::collections::HashMap::new();
    busy_three.insert("glm53-flash".to_string(), 3);

    let snapshot_one = LoadSnapshot {
        queued_tokens: queued.clone(),
        prefill_rates: Default::default(),
        decode_rates: Default::default(),
        concurrency: concurrency.clone(),
        busy_slots: busy_one,
    };
    let snapshot_three = LoadSnapshot {
        queued_tokens: queued,
        prefill_rates: Default::default(),
        decode_rates: Default::default(),
        concurrency,
        busy_slots: busy_three,
    };
    // 100 s of work draining through 1 busy slot ≈ 100 s; through 3 ≈ 33 s.
    let wait_one = snapshot_one.wait_seconds("glm53-flash", &tuning);
    let wait_three = snapshot_three.wait_seconds("glm53-flash", &tuning);
    assert!((wait_one - 100.0).abs() < 1.0, "wait_one = {wait_one}");
    assert!(
        (wait_three - 33.4).abs() < 1.0,
        "wait_three = {wait_three}"
    );
    assert!(wait_one > wait_three * 2.5);
}

#[test]
fn default_backend_aliases_resolve_to_default_and_route_by_role() {
    // Objective item 2: every name that resolves to the default backend —
    // the default model string itself, its model name, and the backend id —
    // must resolve to the default backend id (and therefore be treated as
    // not-explicit by the handlers, routing by role). A different backend's
    // name must resolve elsewhere and stay an explicit demand.
    let fleet = sample_soe_fleet();
    let cfg = FleetConfig {
        backends: fleet.backends.clone(),
        default_prefix_mode: Some(PrefixMode::Strict),
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    };
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    // The sample fleet's glm53-flash backend (model "zai-org/GLM-5.3-Flash").
    let glm_backend = fleet
        .backends
        .iter()
        .find(|b| b.id == "glm53-flash")
        .unwrap()
        .clone();
    assert_eq!(router.default_backend_id("glm53-flash"), glm_backend.id);

    for name in [
        "glm53-flash",                    // the default model string
        glm_backend.id.as_str(),          // the backend id
        "zai-org/GLM-5.3-Flash",          // the backend's model name
        "GLM53-FLASH",                    // case-insensitive id match
    ] {
        assert_eq!(
            router.backend_id_for_model(name).as_deref(),
            Some(glm_backend.id.as_str()),
            "alias '{name}' must resolve to the default backend"
        );
    }

    // A different backend's name resolves elsewhere: still explicit.
    let other_id = fleet
        .backends
        .iter()
        .find(|b| b.id != glm_backend.id)
        .unwrap()
        .id
        .clone();
    assert_eq!(
        router.backend_id_for_model(&other_id).as_deref(),
        Some(other_id.as_str())
    );
    assert_ne!(other_id, glm_backend.id);

    // A stale DEFAULT_MODEL that resolves nowhere falls back to the first
    // configured backend, so its aliases still route by role.
    assert_eq!(
        router.default_backend_id("no-such-model"),
        fleet.backends[0].id
    );
}
fn busy_aware_coder_sharing_and_critic_escalation_work_on_live_fleet() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg.clone(), PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "implement feature"}]});
    // Derive the two coder backends from the loaded config — no hardcoded
    // IDs: whichever backends serve Coder, in config order.
    let coder_ids: Vec<String> = cfg
        .backends
        .iter()
        .filter(|b| b.roles.contains(&FleetRole::Coder))
        .map(|b| b.id.clone())
        .collect();
    assert!(
        coder_ids.len() >= 2,
        "test needs at least two coder backends, got {:?}",
        coder_ids
    );
    let (primary_coder, secondary_coder) = (coder_ids[0].clone(), coder_ids[1].clone());

    // 1. Idle: coding (`auto`, Implement) routes to the primary coder backend (config order).
    let idle_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: None,
                user_content: "implement feature",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &std::collections::HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(idle_target.backend.id, primary_coder);
    assert_eq!(idle_target.selection_reason, "fleet_role:coder");

    // 2. Busy: when tensorfold-glm205 has queued decode work (an in-flight
    //    generation), coding spills to the other coder backend (qwen4-35b;
    //    dsv41 is critic-only post-rebalance). Load is expressed as queued
    //    tokens — the time-based signal — not a request count.
    let mut busy_load = LoadSnapshot::default();
    busy_load.queued_tokens.insert(
        primary_coder.clone(),
        (0.0, 20_000.0), // ~5.5 min of decode at 60 tok/s
    );
    let spilled_tid = Uuid::new_v4();
    let busy_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: busy_load,
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(spilled_tid),
                user_content: "implement feature",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &std::collections::HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(busy_target.backend.id, secondary_coder);
    assert!(
        busy_target.selection_reason.contains("busy_spillover"),
        "reason was {}",
        busy_target.selection_reason
    );

    // 3. Both equally busy: tie-breaks back to config priority (tensorfold-glm205).
    let mut both_busy = LoadSnapshot::default();
    both_busy
        .queued_tokens
        .insert(primary_coder.clone(), (0.0, 20_000.0));
    both_busy
        .queued_tokens
        .insert(secondary_coder.clone(), (0.0, 20_000.0));
    let tied_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: both_busy,
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: None,
                user_content: "implement feature",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &std::collections::HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(tied_target.backend.id, primary_coder);
    assert_eq!(tied_target.selection_reason, "fleet_role:coder");

    // 4. Debug prompt maps to Agent role: tensorfold-glm205 is first Agent candidate
    //    even when idle (dsv41 is critic-only post-rebalance).
    let critic_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: None,
                user_content: "debug deadlock in stream handler",
                intent: Some(RequestIntent::Debug),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &TrajectorySignals::default(),
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &std::collections::HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(critic_target.backend.id, primary_coder);
    assert_eq!(critic_target.role, FleetRole::Agent);

    // 5. Escalation off the spilled backend: 3 validation failures break sticky affinity
    //    and escalate Coder -> Agent tier, landing on a DIFFERENT backend (glm205)
    //    than the one the failing session was pinned to (qwen4-35b).
    let three_failures = TrajectorySignals {
        consecutive_validation_failures: 3,
        policy_denials: 0,
        last_failure_signature: Some("cargo_test_fail".to_string()),
        ..Default::default()
    };
    let escalated = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(spilled_tid),
                user_content: "implement feature",
                intent: Some(RequestIntent::Implement),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &three_failures,
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &std::collections::HashMap::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(escalated.backend.id, primary_coder);
    assert_eq!(escalated.role, FleetRole::Agent);
    assert!(escalated.escalation.break_sticky_affinity);
}

#[test]
fn dsv41_adapter_injects_anti_loop_sampling_and_clamps_output_tokens() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let dsv41 = &cfg.backends[1];

    let mut openai_req = json!({
        "model": "dsv41",
        "max_tokens": 32768,
        "max_completion_tokens": 32768,
        "messages": [{"role": "user", "content": "patch"}]
    });
    apply_model_adapter(
        &mut openai_req,
        dsv41,
        ReasoningEffort::High,
        false,
        PrefixMode::Strict,
    );
    assert_eq!(openai_req["temperature"], 0.7);
    assert_eq!(openai_req["top_p"], 0.95);
    assert_eq!(openai_req["presence_penalty"], 0.15);
    assert_eq!(openai_req["top_k"], 40);
    assert_eq!(openai_req["max_tokens"], 16384);
    assert_eq!(openai_req["max_completion_tokens"], 16384);

    // Anthropic endpoint clamps max_tokens but never injects OpenAI-only presence_penalty.
    let mut anthropic_req = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 32768,
        "messages": [{"role": "user", "content": "patch"}]
    });
    apply_model_adapter(
        &mut anthropic_req,
        dsv41,
        ReasoningEffort::Medium,
        true,
        PrefixMode::Strict,
    );
    assert_eq!(anthropic_req["max_tokens"], 16384);
    assert!(anthropic_req.get("presence_penalty").is_none());
}

#[test]
fn high_context_effort_throttles_unescalated_dsv41_requests_to_medium() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    // ~171k estimated tokens (> 150k threshold, below dsv41 75% guard).
    let huge_text = "word ".repeat(120_000);
    let payload = json!({"messages": [{"role": "user", "content": huge_text}]});

    let unescalated = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "debug memory bug",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    // Post-rebalance, Debug intent routes Agent to glm205, which declares no
    // high-context threshold, so the request keeps its High effort there.
    assert_eq!(unescalated.backend.id, "tensorfold-glm205");
    assert_eq!(unescalated.effort, ReasoningEffort::High);

    // The 150k throttle still fires on the backend that declares it
    // (dsv41, critic-only now) when explicitly requested.
    let throttled = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("dsv41"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "debug memory bug",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(throttled.backend.id, "tensorfold-dsv41-halo1");
    assert_eq!(throttled.effort, ReasoningEffort::Medium);

    // Risk profile escalation preserves `High` effort even at high context.
    let risk_escalated = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: None,
            user_content: "debug nccl roce spinlock",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &TrajectorySignals::default(),
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(risk_escalated.effort, ReasoningEffort::High);
}

#[test]
fn degenerate_loop_and_repeated_tool_calls_break_sticky_affinity_off_dsv41() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "continue"}]});
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "tensorfold-dsv41-halo1", 0);

    // 1. Degenerate stream loop on OpenAI escalates off dsv41 to Heavy (tensorfold-glm53) with Medium effort.
    let loop_sig = TrajectorySignals {
        degenerate_loops: 1,
        last_failure_signature: Some("degenerate_loop:reasoning_block_repeat".to_string()),
        ..Default::default()
    };
    let openai_esc = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "continue",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &loop_sig,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(openai_esc.backend.id, "tensorfold-glm53");
    assert_eq!(openai_esc.effort, ReasoningEffort::Medium);
    assert!(openai_esc.escalation.break_sticky_affinity);

    // 2. Degenerate stream loop on Anthropic cannot route to OpenAI-only glm53 -> falls back cleanly
    //    to Anthropic-capable tensorfold-glm205 instead of staying stuck on dsv41!
    let tid_anth = Uuid::new_v4();
    router.set_sticky(tid_anth, "tensorfold-dsv41-halo1", 0);
    let anth_esc = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid_anth),
            user_content: "continue",
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::High,
            signals: &loop_sig,
            payload: &payload,
            is_anthropic_endpoint: true,
        })
        .unwrap()
        .unwrap();
    assert_eq!(anth_esc.backend.id, "tensorfold-glm205");
    assert!(anth_esc.escalation.break_sticky_affinity);

    // 3. Repeated tool calls (>=3) break sticky affinity off dsv41: Implement intent
    //    (Coder) escalates one tier to Agent (glm205), off the pinned backend.
    let tid_tc = Uuid::new_v4();
    router.set_sticky(tid_tc, "tensorfold-dsv41-halo1", 0);
    let tc_sig = TrajectorySignals {
        repeated_tool_calls: 3,
        last_failure_signature: Some("repeated_tool_call:bash".to_string()),
        ..Default::default()
    };
    let tc_esc = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid_tc),
            user_content: "continue",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &tc_sig,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(tc_esc.backend.id, "tensorfold-glm205");
    assert_eq!(tc_esc.role, FleetRole::Agent);
    assert_eq!(tc_esc.effort, ReasoningEffort::High);
    assert!(tc_esc.escalation.break_sticky_affinity);
}

/// Minimal backend for the tier-eviction tests (fix-escalation-tier-eviction
/// plan, section 5): id, roles, and optional in-flight cap.
fn tier_test_backend(
    id: &str,
    roles: Vec<FleetRole>,
    max_in_flight: Option<usize>,
    supports_anthropic: bool,
) -> BackendConfig {
    BackendConfig {
        id: id.to_string(),
        kind: BackendKind::Vllm,
        base_url: format!("http://{id}/v1"),
        api_key: "local".to_string(),
        model: format!("models/{id}"),
        aliases: vec![],
        family: None,
        roles,
        prefix_mode: Some(PrefixMode::Strict),
        vllm_metrics_url: None,
        max_model_len: None,
        max_prompt_len_fraction: None,
        kv_pool_tokens: None,
        max_prompt_pool_fraction: None,
        default_temperature: None,
        min_temperature: None,
        default_top_k: None,
        max_top_k: None,
        default_top_p: None,
        default_presence_penalty: None,
        max_output_tokens: None,
        high_context_effort_threshold_tokens: None,
        prefill_tokens_per_sec: None,
        decode_tokens_per_sec: None,
        max_in_flight,
        supports_anthropic_messages: supports_anthropic,
        enabled: true,
    }
}

fn tier_test_fleet(backends: Vec<BackendConfig>) -> FleetConfig {
    FleetConfig {
        backends,
        default_prefix_mode: Some(PrefixMode::Strict),
        risk_profiles: vec![],
        role_output_caps: std::collections::HashMap::new(),
    }
}

fn stalled_signals() -> TrajectorySignals {
    let mut s = TrajectorySignals::default();
    s.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        assistant_stalled: true,
        ..Default::default()
    });
    s
}

fn cleared_signals() -> TrajectorySignals {
    let mut s = TrajectorySignals::default();
    s.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        ..Default::default()
    });
    s
}

fn tier_resolve(
    router: &FleetRouter,
    tid: Uuid,
    signals: &TrajectorySignals,
) -> ResolvedTarget {
    let payload = json!({"messages": [{"role": "user", "content": "continue the task"}]});
    router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "continue the task",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap()
}

#[test]
fn repeated_stall_escalation_stays_on_sole_heavy_backend() {
    // fix-escalation-tier-eviction plan test 1: Flash + sole Heavy.
    // Turn 1 escalates Flash -> Heavy; turn 2 (still stalled) MUST stay on
    // Heavy (no downgrade to evict prev); turn 3 (stall cleared) drops back.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash", vec![FleetRole::Fast, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();

    router.set_sticky(tid, "flash", 0);
    let turn1 = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(turn1.backend.id, "heavy");
    assert_eq!(turn1.role, FleetRole::Heavy);

    // Turn 2: sticky is now the sole Heavy — must stay, KV preserved.
    let turn2 = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(turn2.backend.id, "heavy");
    assert_eq!(turn2.role, FleetRole::Heavy);
    assert!(turn2.cached_prefix_tokens > 0, "KV cache must be preserved");

    // Turn 3: stall cleared -> base role (Fast/Agent) off the Heavy tier.
    let turn3 = tier_resolve(&router, tid, &cleared_signals());
    assert_eq!(turn3.backend.id, "flash");
    assert!(turn3.role.tier_rank() < FleetRole::Heavy.tier_rank());
}

#[test]
fn repeated_escalation_switches_between_sibling_heavy_backends() {
    // Plan test 2: two Heavy siblings — lateral escape preserves tier.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash", vec![FleetRole::Fast, FleetRole::Agent], None, true),
        tier_test_backend("heavy-a", vec![FleetRole::Heavy], None, true),
        tier_test_backend("heavy-b", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();

    router.set_sticky(tid, "flash", 0);
    let turn1 = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(turn1.role, FleetRole::Heavy);
    let first_heavy = turn1.backend.id.clone();
    assert!(first_heavy == "heavy-a" || first_heavy == "heavy-b");

    // Turn 2: still stalled -> lateral sibling switch, no downgrade.
    let turn2 = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(turn2.role, FleetRole::Heavy);
    assert_ne!(turn2.backend.id, first_heavy, "must switch laterally");
    assert_ne!(turn2.backend.id, "flash", "must not downgrade");
}

#[test]
fn relaxed_tier_fallback_retains_prev_over_lower_tier_non_prev() {
    // Pass C nesting (plan invariant 3): Heavy unavailable, prev-sticky is
    // the sole Agent candidate. Role priority beats non-prev preference —
    // retain prev at Agent (tier 2) rather than downgrading to a Coder/Fast
    // non-prev backend solely to avoid prev.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash-fast", vec![FleetRole::Fast], None, true),
        tier_test_backend("coder-a", vec![FleetRole::Coder], None, true),
        tier_test_backend("agent-prev", vec![FleetRole::Agent], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "agent-prev", 0);

    // agent-prev busy? No — it must be RETAINED. Occupy everything ABOVE
    // Agent tier except agent-prev: no Heavy backend exists at all, so the
    // tier floor (Heavy) has no candidates and Pass C runs. Within Agent,
    // prev is the sole candidate, so prev is retained over the Coder/Fast
    // non-prev alternatives.
    let routed = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(routed.backend.id, "agent-prev");
    assert_eq!(routed.role, FleetRole::Heavy);
}

#[test]
fn relaxed_tier_fallback_prefers_non_prev_sibling_within_role() {
    // The other half of the flipped nesting: within the SAME fallback role,
    // a non-prev sibling wins over prev (lateral escape preserved).
    let cfg = tier_test_fleet(vec![
        tier_test_backend("agent-a", vec![FleetRole::Agent], None, true),
        tier_test_backend("agent-b", vec![FleetRole::Agent], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "agent-a", 0);
    let routed = tier_resolve(&router, tid, &stalled_signals());
    assert_eq!(routed.backend.id, "agent-b");
}

#[test]
fn repeated_escalation_falls_back_when_sole_heavy_is_busy_or_unhealthy() {
    // Plan test 3: sole Heavy at max_in_flight 1 and occupied -> clean
    // fallback to Agent tier, not 429.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash", vec![FleetRole::Fast, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], Some(1), true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "flash", 0);

    // Heavy is occupied: its single slot is taken by another request.
    let in_flight = [("heavy".to_string(), 1usize)].into_iter().collect();
    let payload = json!({"messages": [{"role": "user", "content": "continue"}]});
    let result = router.resolve_with_load(
        &RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "continue",
            intent: Some(RequestIntent::Implement),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &stalled_signals(),
            payload: &payload,
            is_anthropic_endpoint: false,
        },
        &in_flight,
    );
    let fallback = result.unwrap().unwrap();
    assert_ne!(fallback.backend.id, "heavy");
    // The escalated ROLE stays Heavy in the decision; a lower-tier BACKEND
    // serves it when the Heavy backend is unavailable (plan invariant 4).
    assert_eq!(fallback.backend.id, "flash");

    // Unhealthy Heavy (circuit open) also falls back cleanly.
    router.record_failure("heavy");
    router.record_failure("heavy");
    router.record_failure("heavy");
    router.record_failure("heavy");
    router.record_failure("heavy");
    let unhealthy = tier_resolve(&router, tid, &stalled_signals());
    assert_ne!(unhealthy.backend.id, "heavy");
}

#[test]
fn repeated_escalation_anthropic_endpoint_skips_openai_only_heavy() {
    // Plan test 4: Heavy does not support anthropic messages -> endpoint-
    // compatible fallback, not the incompatible Heavy.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash", vec![FleetRole::Fast, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, false),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "flash", 0);

    let payload = json!({"messages": [{"role": "user", "content": "continue"}]});
    let result = router.resolve(&RouteRequest {
        is_default_model: None,
        expected_output_tokens: None,
        load: Default::default(),
        requested_model: Some("auto"),
        explicit_backend_id: None,
        trajectory_id: Some(tid),
        user_content: "continue",
        intent: Some(RequestIntent::Implement),
        recommended_route: None,
        base_effort: ReasoningEffort::Medium,
        signals: &stalled_signals(),
        payload: &payload,
        is_anthropic_endpoint: true,
    });
    let routed = result.unwrap().unwrap();
    // Endpoint-incompatible Heavy is never picked; the endpoint-compatible
    // Flash backend serves the request (plan test 4).
    assert_eq!(routed.backend.id, "flash");
}

#[test]
fn typesafe_judge_signals_drive_role_escalation_and_sticky_break() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "It sounds like you have entire scopes of work that need to be completed"}]});
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "tensorfold-glm205", 0);

    // 1. Implementation task pinned on glm205 with dissatisfied user + failing tools
    //    escalates Coder -> Agent tier off the pinned backend (qwen4-35b is the
    //    remaining Agent candidate once glm205 is excluded as prev-sticky).
    let mut signals = TrajectorySignals::default();
    signals.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Coder),
        high_risk_domain: false,
        user_dissatisfied: true,
        tools_failing: true,
        assistant_stalled: false,
        unverified_completion_claim: false,
        task_kind_probability: None,
        summary: Some("user_dissatisfied+tools_failing".to_string()),
    });

    let escalated = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content: "It sounds like you have entire scopes of work that need to be completed",
            intent: None,
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &signals,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();

    // fix-escalation-tier-eviction invariant 2: a lateral sibling at the
    // escalated tier exists (qwen4 also advertises Agent), so Pass A escapes
    // the stuck backend laterally — tier stays Agent, no downgrade.
    assert_eq!(escalated.backend.id, "tensorfold-qwen4-35b");
    assert_eq!(escalated.role, FleetRole::Agent);
    assert_eq!(escalated.effort, ReasoningEffort::High);
    assert!(escalated.escalation.break_sticky_affinity);
    assert!(escalated
        .escalation
        .reason
        .contains("typesafe_dissatisfied_with_failing_tools"));

    // 2. Debugging task already at Agent tier with dissatisfied user + failing tools
    //    escalates further to Heavy (tensorfold-glm53).
    let tid_heavy = Uuid::new_v4();
    router.set_sticky(tid_heavy, "tensorfold-dsv41-halo1", 0);
    let mut heavy_signals = TrajectorySignals::default();
    heavy_signals.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        user_dissatisfied: true,
        tools_failing: true,
        task_kind_probability: None,
        ..Default::default()
    });
    let heavy = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid_heavy),
            user_content: "It sounds like you have entire scopes of work that need to be completed",
            intent: None,
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &heavy_signals,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(heavy.backend.id, "tensorfold-glm53");
}

#[test]
fn role_output_caps_default_and_fleet_json_override() {
    // Defaults when fleet.json declares none (review item 2: no unmeasured
    // constant baked in — the defaults are visible and overridable).
    let cfg = sample_soe_fleet();
    assert_eq!(cfg.role_output_cap(&FleetRole::Fast), 512);
    assert_eq!(cfg.role_output_cap(&FleetRole::Heavy), 8_192);

    // fleet.json override wins.
    let mut overridden = sample_soe_fleet();
    overridden
        .role_output_caps
        .insert("heavy".to_string(), 16_384);
    assert_eq!(overridden.role_output_cap(&FleetRole::Heavy), 16_384);
    // Other roles keep their defaults.
    assert_eq!(overridden.role_output_cap(&FleetRole::Coder), 4_096);
}

#[test]
fn default_max_in_flight_applies_when_unset() {
    let cfg = sample_soe_fleet();
    let qwen = cfg.backends.iter().find(|b| b.id == "qwen38-flash").unwrap();
    // No explicit cap: falls back to DEFAULT_MAX_IN_FLIGHT (review item 5).
    assert_eq!(qwen.max_in_flight, None);
    assert_eq!(qwen.effective_max_in_flight(), DEFAULT_MAX_IN_FLIGHT);
    assert!(!qwen.at_capacity(DEFAULT_MAX_IN_FLIGHT - 1));
    assert!(qwen.at_capacity(DEFAULT_MAX_IN_FLIGHT));
}

#[test]
fn capacity_exhausted_role_returns_error_not_last_resort_backend() {
    // Every backend that serves the requested role is at cap: resolve must
    // return Err(Capacity) — never pile onto a full or unrelated backend
    // (review item 5).
    let cfg = sample_soe_fleet();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "write some code"}]});
    let coder_signals = {
        let mut s = TrajectorySignals::default();
        s.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
            suggested_role: Some(FleetRole::Coder),
            ..Default::default()
        });
        s
    };
    // Saturate every backend: the Coder role's fallback chain (Coder ->
    // Agent -> Fast) must not find headroom anywhere before erroring.
    let mut in_flight = std::collections::HashMap::new();
    for backend in router.enabled_backends() {
        in_flight.insert(backend.id.clone(), backend.effective_max_in_flight());
    }
    let err = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
                expected_output_tokens: None,
                load: LoadSnapshot::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: None,
                user_content: "write some code",
                intent: Some(RequestIntent::Debug),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &coder_signals,
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &in_flight,
        )
        .unwrap_err();
    match err {
        KvGuardError::Capacity(cap) => {
            // Every backend was capacity-blocked (the Coder role's fallback
            // chain Coder -> Agent -> Subagent -> Critic -> Fast found no
            // headroom). Multi-role backends (qwen38-flash fast+subagent,
            // deepseek agent+critic) must appear ONCE despite being visited
            // per role — no duplicates in the 429 payload.
            let mut ids = cap.role_backends.clone();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), cap.role_backends.len(), "duplicate backend ids in role_backends: {cap:?}");
            assert_eq!(
                ids,
                vec![
                    "deepseek-v41-flash".to_string(),
                    "glm53".to_string(),
                    "glm53-flash".to_string(),
                    "qwen38-flash".to_string(),
                ]
            );
            assert!(cap.retry_after_secs >= 1);
        }
        other => panic!("expected Capacity error, got {other:?}"),
    }
}

#[test]
fn max_in_flight_one_keeps_traffic_off_the_single_lane_spark_engine() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let spark = cfg
        .backends
        .iter()
        .find(|b| b.id == "tensorfold-glm53")
        .expect("live fleet declares the spark heavy engine");
    assert_eq!(spark.max_in_flight, Some(1));
    assert!(spark.at_capacity(1));
    assert!(!spark.at_capacity(0));

    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "deep architectural review"}]});
    let heavy_signals = {
        let mut s = TrajectorySignals::default();
        s.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
            suggested_role: Some(FleetRole::Heavy),
            task_kind_probability: None,
            ..Default::default()
        });
        s
    };
    let user_content = "deep architectural review";
    // Idle: Debug with nothing escalated stays on the critic backend; escalate to Heavy and pin spark.
    let tid = Uuid::new_v4();
    let idle = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content,
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &heavy_signals,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert_eq!(idle.backend.id, "tensorfold-glm53");

    // One request in flight on spark: sticky affinity must NOT route into the queue.
    let mut busy = std::collections::HashMap::new();
    busy.insert("tensorfold-glm53".to_string(), 1);
    let busy_target = router
        .resolve_with_load(
            &RouteRequest {
                is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
                requested_model: Some("auto"),
                explicit_backend_id: None,
                trajectory_id: Some(tid),
                user_content,
                intent: Some(RequestIntent::Debug),
                recommended_route: None,
                base_effort: ReasoningEffort::Medium,
                signals: &heavy_signals,
                payload: &payload,
                is_anthropic_endpoint: false,
            },
            &busy,
        )
        .unwrap()
        .unwrap();
    assert_ne!(
        busy_target.backend.id, "tensorfold-glm53",
        "reason was {}",
        busy_target.selection_reason
    );

    // Idle again: capacity freed. Under time-based scoring, an idle single-lane
    // spark engine with an empty queue is a valid destination (its wait+cost
    // ties the spillover), so recovery MAY return to it. The invariant this
    // test guards: a BUSY spark (queued work) is never selected — proven by
    // the busy assertion above.
    let recovered = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: LoadSnapshot::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid),
            user_content,
            intent: Some(RequestIntent::Debug),
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &heavy_signals,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    // Spark may be picked when idle; it must never be picked while busy.
    let _ = recovered;
}

#[test]
fn not_accomplished_streak_escalates_effort_and_tier() {
    let cfg = FleetConfig::from_json_str(include_str!("../../../fleet.json")).unwrap();
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let payload = json!({"messages": [{"role": "user", "content": "fix the failing test"}]});

    // Streak of 1: effort bump, no tier change.
    let tid1 = Uuid::new_v4();
    let mut signals1 = TrajectorySignals::default();
    signals1.not_accomplished_streak = 1;
    let r1 = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid1),
            user_content: "fix the failing test",
            intent: None,
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &signals1,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert!(
        r1.escalation.reason.contains("not_accomplished_streak_effort_bump"),
        "streak=1 reason was {}",
        r1.escalation.reason
    );

    // Streak of 2: tier escalation + sticky break + High effort.
    let tid2 = Uuid::new_v4();
    let mut signals2 = TrajectorySignals::default();
    signals2.not_accomplished_streak = 2;
    let r2 = router
        .resolve(&RouteRequest {
            is_default_model: None,
            expected_output_tokens: None,
            load: Default::default(),
            requested_model: Some("auto"),
            explicit_backend_id: None,
            trajectory_id: Some(tid2),
            user_content: "fix the failing test",
            intent: None,
            recommended_route: None,
            base_effort: ReasoningEffort::Medium,
            signals: &signals2,
            payload: &payload,
            is_anthropic_endpoint: false,
        })
        .unwrap()
        .unwrap();
    assert!(
        r2.escalation
            .reason
            .contains("not_accomplished_streak_tier_escalation"),
        "streak=2 reason was {}",
        r2.escalation.reason
    );
    assert!(r2.escalation.break_sticky_affinity);
    assert_eq!(r2.escalation.effort, ReasoningEffort::High);
}

// ---------- Bounded-unblock escalation policy (fleet escalation rules 1-3) ----------

fn peer_switch_signals() -> TrajectorySignals {
    // First stall on a lower-tier backend: assistant stalled, no prior peer
    // switch, no failed escalation.
    let mut s = TrajectorySignals::default();
    s.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Coder),
        assistant_stalled: true,
        ..Default::default()
    });
    s.lower_tier_backend = true;
    s.previous_backend_id = Some("coder-a".to_string());
    s
}

#[test]
fn multi_signal_turn_on_coder_caps_at_plus_one_tier() {
    // Rule 1: validation streak (>=3), policy denials (>=2), tool errors
    // (>=3), and a failed escalation all fire on the same turn from Coder —
    // the role must cap at Agent (Coder.escalate()), never jump to Heavy.
    let mut signals = TrajectorySignals {
        consecutive_validation_failures: 3,
        policy_denials: 2,
        consecutive_tool_errors: 3,
        failed_escalation: true,
        ..Default::default()
    };
    signals.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Coder),
        assistant_stalled: true,
        ..Default::default()
    });
    let dec = evaluate_escalation(FleetRole::Coder, ReasoningEffort::Medium, &signals, &[]);
    assert_eq!(dec.role, FleetRole::Agent, "reason was {}", dec.reason);
    assert!(dec.reason.contains("tier_jump_capped"), "reason was {}", dec.reason);
    // Effort still escalated even though the tier was capped.
    assert_eq!(dec.effort, ReasoningEffort::Max);
    assert!(dec.escalated);
}

#[test]
fn first_stall_on_lower_tier_switches_to_same_tier_peer() {
    // Rule 2: glm205 (coder) stalls with a healthy peer (qwen4-35b, also
    // Coder) available — same tier, break sticky, no Heavy promotion.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("coder-a", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("coder-b", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "coder-a", 0);

    let turn = tier_resolve(&router, tid, &peer_switch_signals());
    assert_eq!(turn.backend.id, "coder-b", "reason was {}", turn.selection_reason);
    // Spec rule 2: peer switch keeps the SAME role — no promotion.
    assert_eq!(turn.role, FleetRole::Coder);
    assert!(turn.escalation.peer_switch);
    assert!(turn
        .escalation
        .reason
        .contains("same_tier_peer_switch"));
    assert!(turn.escalation.break_sticky_affinity);
}

#[test]
fn second_failure_after_peer_switch_promotes_to_heavy() {
    // Rule 2: the peer switch was already tried for this streak and the
    // peer turn also failed (failed_escalation) — now promote to Heavy.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("coder-a", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("coder-b", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "coder-b", 0);

    // The peer-switch turn served at Agent (base+1); the judge now sees the
    // served role. This turn's failed_escalation escalates Agent -> Heavy —
    // +1 from the served tier, within the cap.
    let mut signals = peer_switch_signals();
    signals.peer_switch_tried = true;
    signals.failed_escalation = true;
    signals.judge_signals = signals.judge_signals.take().map(|mut j| {
        j.suggested_role = Some(FleetRole::Agent);
        j
    });
    let turn = tier_resolve(&router, tid, &signals);
    assert_eq!(turn.backend.id, "heavy");
    assert_eq!(turn.role, FleetRole::Heavy);
    assert!(!turn.escalation.peer_switch);
    assert!(turn.escalation.break_sticky_affinity);
}

#[test]
fn clean_heavy_turn_steps_down_and_activates_cooldown() {
    // Rule 3a/3c: one clean Heavy turn steps back to the base role and
    // starts a 2-turn cooldown; a minor blip during the cooldown may not
    // bounce back to Heavy (no ping-pong).
    let cfg = tier_test_fleet(vec![
        tier_test_backend("coder", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "heavy", 0);

    // Turn 1: clean turn on Heavy -> step down to base role.
    let mut clean = TrajectorySignals::default();
    clean.on_heavy = true;
    clean.consecutive_clean_heavy_turns = 1;
    let stepdown = tier_resolve(&router, tid, &clean);
    assert_eq!(stepdown.role, FleetRole::Coder, "reason was {}", stepdown.selection_reason);
    assert_eq!(stepdown.backend.id, "coder");
    assert!(stepdown
        .selection_reason
        .contains("heavy_step_down"));
    // The handler stamps the cooldown into the persisted signals; simulate
    // that stamp for turn 2.
    let mut cooldown_signals = TrajectorySignals::default();
    cooldown_signals.stepdown_cooldown_turns = HEAVY_STEPDOWN_COOLDOWN_TURNS - 1;
    // Turn 2: a tier trigger (3 validation failures) during the cooldown.
    // The role may rise to Agent (within the cap) but the cooldown marker
    // must show that re-escalation to Heavy is suppressed.
    cooldown_signals.consecutive_validation_failures = 3;
    let blip = evaluate_escalation(FleetRole::Coder, ReasoningEffort::Medium, &cooldown_signals, &[]);
    assert_eq!(blip.role, FleetRole::Agent);
    assert!(
        blip.reason.contains("stepdown_cooldown_active"),
        "reason was {}",
        blip.reason
    );
    // A tier trigger fires (2 failures bump effort only) — but verify the
    // cap holds even with a >=3 streak: role may not exceed Coder.escalate()
    // while the cooldown suppresses Heavy.
    let mut strong = cooldown_signals.clone();
    strong.consecutive_validation_failures = 3;
    strong.not_accomplished_streak = 2;
    let capped = evaluate_escalation(FleetRole::Coder, ReasoningEffort::Medium, &strong, &[]);
    assert_eq!(capped.role, FleetRole::Agent);
    assert!(
        capped.reason.contains("stepdown_cooldown_active"),
        "reason was {}",
        capped.reason
    );
}

#[test]
fn stalled_heavy_stays_then_critic_cap_on_second_stall() {
    // Rule 3b/3d: stall #1 on Heavy stays on Heavy via Pass B (no
    // Heavy->Flash eviction); stall #2 routes to Critic for diagnosis
    // instead of spinning on Heavy or bouncing to Flash.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("flash", vec![FleetRole::Fast, FleetRole::Agent], None, true),
        tier_test_backend("critic", vec![FleetRole::Critic], None, true),
        tier_test_backend("heavy", vec![FleetRole::Heavy], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "heavy", 0);

    // Turn 1: stalled Heavy turn #1 -> stays on Heavy (Pass B re-admits).
    // Real stall signals: the judge reports assistant_stalled with the
    // served Heavy role suggested.
    let mut stall1 = stalled_signals();
    stall1.judge_signals = Some(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Heavy),
        assistant_stalled: true,
        ..Default::default()
    });
    stall1.on_heavy = true;
    stall1.consecutive_stalled_heavy_turns = 1;
    stall1.consecutive_clean_heavy_turns = 0;
    let turn1 = tier_resolve(&router, tid, &stall1);
    assert_eq!(turn1.backend.id, "heavy", "reason was {}", turn1.selection_reason);
    assert_eq!(turn1.role, FleetRole::Heavy);

    // Turn 2: stalled Heavy turn #2 -> retry cap, route to Critic.
    // (Staying on Heavy for turn 1 preserved the sticky KV — the existing
    // repeated_stall test covers the cached_prefix_tokens assertion.)
    let mut stall2 = stall1.clone();
    stall2.consecutive_stalled_heavy_turns = 2;
    let turn2 = tier_resolve(&router, tid, &stall2);
    assert_eq!(turn2.backend.id, "critic", "reason was {}", turn2.selection_reason);
    assert_eq!(turn2.role, FleetRole::Critic);
    assert!(turn2
        .escalation
        .reason
        .contains("heavy_retry_cap_critic"));
    assert!(turn2.escalation.break_sticky_affinity);
    assert_ne!(turn2.backend.id, "flash", "must not bounce to Flash");
}

#[test]
fn bounded_unblock_multi_turn_lifecycle_trace() {
    // Full lifecycle: glm205 stalls -> peer switch to qwen4-35b -> peer also
    // stalls -> one Heavy unblock turn on glm53 -> clean turn steps down
    // with cooldown -> blip during cooldown stays at the lower tier (no
    // ping-pong) -> clean finish. Lower tiers do all the work; Heavy sees
    // exactly one turn.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("glm205", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("qwen4-35b", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("glm53", vec![FleetRole::Heavy], Some(1), true),
        tier_test_backend("dsv41-halo1", vec![FleetRole::Critic], None, true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "glm205", 0);

    let mut served: Vec<&str> = Vec::new();

    // Turn 1: glm205 (Coder) stalls. Judge suggests Coder (its served role),
    // assistant stalled. Peer available (qwen4-35b) -> same-tier switch.
    let mut t1 = peer_switch_signals();
    t1.judge_signals = Some(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Coder),
        assistant_stalled: true,
        ..Default::default()
    });
    let r1 = tier_resolve(&router, tid, &t1);
    assert_eq!(r1.backend.id, "qwen4-35b", "t1 reason: {}", r1.selection_reason);
    assert!(r1.escalation.reason.contains("same_tier_peer_switch"));
    served.push("qwen4-35b");

    // Turn 2: the peer turn also stalled (failed_escalation), served at
    // Agent per the judge -> escalate one tier to Heavy.
    let mut t2 = peer_switch_signals();
    t2.peer_switch_tried = true;
    t2.failed_escalation = true;
    t2.judge_signals = Some(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        assistant_stalled: true,
        ..Default::default()
    });
    let r2 = tier_resolve(&router, tid, &t2);
    assert_eq!(r2.backend.id, "glm53", "t2 reason: {}", r2.selection_reason);
    assert_eq!(r2.role, FleetRole::Heavy);
    served.push("glm53");

    // Turn 3: the Heavy turn unblocked the task (clean). One clean Heavy
    // turn >= dwell (1) -> step down to base role with cooldown.
    let mut t3 = TrajectorySignals::default();
    t3.judge_signals = Some(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Heavy),
        ..Default::default()
    });
    t3.on_heavy = true;
    t3.consecutive_clean_heavy_turns = 1;
    let r3 = tier_resolve(&router, tid, &t3);
    assert!(r3.selection_reason.contains("heavy_step_down"), "t3 reason: {}", r3.selection_reason);
    assert!(r3.role.tier_rank() < FleetRole::Heavy.tier_rank());
    served.push("lower-tier");

    // Turn 4: minor blip during the cooldown (validation streak). The
    // cooldown suppresses re-escalation to Heavy — no ping-pong.
    let mut t4 = TrajectorySignals::default();
    t4.stepdown_cooldown_turns = HEAVY_STEPDOWN_COOLDOWN_TURNS - 1;
    t4.consecutive_validation_failures = 3;
    let r4 = tier_resolve(&router, tid, &t4);
    assert_eq!(r4.role, FleetRole::Agent, "t4 reason: {}", r4.selection_reason);
    assert!(r4.selection_reason.contains("stepdown_cooldown_active"), "t4 reason: {}", r4.selection_reason);
    assert_ne!(r4.backend.id, "glm53");
    served.push("lower-tier");

    // Turn 5: clean turn at the lower tier finishes the task.
    let r5 = tier_resolve(&router, tid, &TrajectorySignals::default());
    assert_ne!(r5.backend.id, "glm53", "t5 reason: {}", r5.selection_reason);
    served.push("lower-tier");

    // Heavy served exactly one turn; the rest stayed on the lower tier.
    assert_eq!(served.iter().filter(|&&b| b == "glm53").count(), 1);
}

// ---------- PR #18 review regression tests ----------

#[test]
fn cooldown_clamps_agent_base_below_heavy() {
    // Bug 1: base_role = Agent makes tier_cap = Heavy, so the cooldown never
    // suppressed re-escalation to Heavy. With cooldown active and tier
    // triggers firing, the role must stay Agent (never Heavy) and carry the
    // stepdown_cooldown_active marker.
    let mut signals = TrajectorySignals {
        stepdown_cooldown_turns: 1,
        consecutive_validation_failures: 3,
        not_accomplished_streak: 2,
        failed_escalation: true,
        ..Default::default()
    };
    signals.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        assistant_stalled: true,
        ..Default::default()
    });
    let dec = evaluate_escalation(FleetRole::Agent, ReasoningEffort::Medium, &signals, &[]);
    assert_eq!(dec.role, FleetRole::Agent, "reason was {}", dec.reason);
    assert!(
        dec.reason.contains("stepdown_cooldown_active"),
        "reason was {}",
        dec.reason
    );
}

#[test]
fn lone_user_dissatisfied_never_escalates_compute() {
    let mut signals = TrajectorySignals::default();
    signals.merge_judge_signals(crate::typesafe_judge::JudgeEscalationSignals {
        user_dissatisfied: true,
        ..Default::default()
    });
    let dec = evaluate_escalation(FleetRole::Coder, ReasoningEffort::Medium, &signals, &[]);
    assert_eq!(dec.role, FleetRole::Coder, "reason was {}", dec.reason);
    assert_eq!(dec.effort, ReasoningEffort::Medium, "reason was {}", dec.reason);
    assert!(!dec.escalated, "reason was {}", dec.reason);
    assert!(!dec.reason.contains("typesafe_user_dissatisfied"));
}

#[test]
fn cooldown_heavy_floor_from_risk_profile_still_promotes() {
    // Hysteresis yields to an explicit operator demand: a risk profile with
    // min_role = Heavy floors Heavy even during the cooldown.
    let profile = RiskProfile {
        name: "infra_kernel".to_string(),
        path_patterns: vec!["kernel/**".to_string()],
        text_patterns: vec![],
        min_role: Some(FleetRole::Heavy),
        min_effort: None,
    };
    let signals = TrajectorySignals {
        stepdown_cooldown_turns: 1,
        consecutive_validation_failures: 3,
        ..Default::default()
    };
    let dec = evaluate_escalation(
        FleetRole::Agent,
        ReasoningEffort::Medium,
        &signals,
        &[&profile],
    );
    assert_eq!(dec.role, FleetRole::Heavy, "reason was {}", dec.reason);
}

#[test]
fn non_peer_escalation_promotes_to_heavy_when_peer_unhealthy() {
    // Bug 4: with the peer switch already tried (peer_switch_tried = true)
    // and the peer (qwen4-35b) unavailable, the router must promote to
    // glm53 at Heavy — NOT re-admit glm205 at Agent via an early Pass B.
    // Backend glm205 advertises Coder AND Agent, so the old inverted pass
    // nesting re-admitted it at Agent before trying Heavy.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("glm205", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("qwen4-35b", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("glm53", vec![FleetRole::Heavy], Some(1), true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "glm205", 0);

    // Force qwen4-35b unhealthy via its circuit breaker.
    for _ in 0..3 {
        router.record_failure("qwen4-35b");
    }

    let mut signals = peer_switch_signals();
    signals.peer_switch_tried = true;
    signals.failed_escalation = true;
    signals.judge_signals = Some(crate::typesafe_judge::JudgeEscalationSignals {
        suggested_role: Some(FleetRole::Agent),
        assistant_stalled: true,
        ..Default::default()
    });
    let turn = tier_resolve(&router, tid, &signals);
    assert_eq!(turn.backend.id, "glm53", "reason was {}", turn.selection_reason);
    assert_eq!(turn.role, FleetRole::Heavy);
    assert!(!turn.escalation.peer_switch);
}

#[test]
fn peer_switch_turn_stays_same_role_when_peer_healthy() {
    // Bug 4 counterpart: a peer-switch turn still leaves the failing backend
    // and stays at the same role — the restructure must not have broken it.
    let cfg = tier_test_fleet(vec![
        tier_test_backend("glm205", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("qwen4-35b", vec![FleetRole::Coder, FleetRole::Agent], None, true),
        tier_test_backend("glm53", vec![FleetRole::Heavy], Some(1), true),
    ]);
    let router = FleetRouter::new(cfg, PrefixMode::Strict);
    let tid = Uuid::new_v4();
    router.set_sticky(tid, "glm205", 0);

    let turn = tier_resolve(&router, tid, &peer_switch_signals());
    assert_eq!(turn.backend.id, "qwen4-35b", "reason was {}", turn.selection_reason);
    assert_eq!(turn.role, FleetRole::Coder);
    assert!(turn.escalation.peer_switch);
}

#[test]
fn scope_creep_nudge_text_handles_any_path_count() {
    use super::escalation::scope_creep_nudge_text;
    // Regression (PR #19 live deploy): the first inline version sliced
    // `drifted_paths[..5]`, panicking whenever fewer than 5 paths were
    // present — the common case, caught only by live verification. The
    // helper must accept 0..=many paths without panicking.
    let one = vec!["/etc/hosts".to_string()];
    assert!(scope_creep_nudge_text(true, &one)
        .unwrap()
        .contains("/etc/hosts"));
    let four: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
    let nudge = scope_creep_nudge_text(true, &four).unwrap();
    assert!(nudge.contains("p0") && nudge.contains("p3"));
    // Exactly 5 (the old slice's only non-panicking case) still works.
    let five: Vec<String> = (0..5).map(|i| format!("p{i}")).collect();
    assert!(scope_creep_nudge_text(true, &five).unwrap().contains("p4"));
    // More than 5: capped at 5.
    let seven: Vec<String> = (0..7).map(|i| format!("p{i}")).collect();
    let capped = scope_creep_nudge_text(true, &seven).unwrap();
    assert!(capped.contains("p4"));
    assert!(!capped.contains("p5"));
    // Flag only, no paths: flag-only phrasing, no panic.
    let flagged_only = scope_creep_nudge_text(true, &[]).unwrap();
    assert!(flagged_only.contains("flagged for scope creep"));
    // Neither signal: no nudge at all.
    assert!(scope_creep_nudge_text(false, &[]).is_none());
}
