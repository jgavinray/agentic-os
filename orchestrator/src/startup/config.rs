use std::collections::HashSet;
use std::env;

use crate::startup::env as startup_env;
use crate::{feature_extraction, sampling, state};

pub struct StartupConfig {
    pub db_url: String,
    pub capture_db_url: Option<String>,
    pub qdrant_url: Option<String>,
    pub litellm_url: Option<String>,
    pub litellm_key: String,
    pub api_keys: Vec<(String, String)>,
    pub default_model: String,
    pub summarizer_url: String,
    pub summarizer_key: Option<String>,
    pub summarizer_model: String,
    pub total_recall_url: Option<String>,
    pub vllm_metrics_url: Option<String>,
    pub summarizer_max_tokens: u64,
    pub default_task: String,
    pub cache_ttl_ms: u64,
    pub context_decay_rate: f64,
    pub rate_limit_per_minute: u32,
    pub rate_limit_burst: u32,
    pub execution_feedback_enabled: bool,
    pub trajectory_capture_enabled: bool,
    pub trajectory_idle_timeout_sec: u64,
    pub sampling_config: sampling::SamplingConfig,
    pub failure_history_token_budget: usize,
    pub feature_extraction_enabled: bool,
    pub tool_mediation_enabled: bool,
    pub classification_routing_enabled: bool,
    pub route_model_small: Option<String>,
    pub route_model_strong: Option<String>,
    pub prefix_cache_canary_enabled: bool,
    pub prefix_cache_canary_namespace_allowlist: HashSet<String>,
    pub summarizer_enabled: bool,
    pub history_compaction_enabled: bool,
    pub history_keep_recent_turns: usize,
    pub history_clamp_bytes: usize,
    pub operational_constraints_token_budget: usize,
    pub background_work_concurrency: usize,
    pub litellm_request_timeout_secs: u64,
    pub embed_model_path: Option<String>,
    pub startup_backfill_blocking: bool,
    pub prefix_mode: crate::fleet::PrefixMode,
    pub fleet_config: crate::fleet::FleetConfig,
    pub stream_heartbeat_interval_ms: u64,
    pub stream_status_in_reasoning: bool,
    pub typesafe_config: Option<crate::typesafe_judge::TypeSafeConfig>,
}

pub fn load_startup_config() -> Result<StartupConfig, anyhow::Error> {
    let db_url = env::var("DATABASE_URL").expect("DATABASE_URL must be set");
    let capture_db_url = startup_env::optional_trimmed_env("CAPTURE_DATABASE_URL");
    let qdrant_url = startup_env::optional_trimmed_url_env("QDRANT_URL");
    let litellm_url = startup_env::optional_trimmed_url_env("LITELLM_URL");
    let litellm_key = startup_env::optional_trimmed_env("LITELLM_KEY").unwrap_or_default();
    // BUG-12: canonical model name matches litessh-prompt.md
    let default_model =
        env::var("DEFAULT_MODEL").unwrap_or_else(|_| "qwen36-35b-heretic".to_string());
    let explicit_summarizer_url = startup_env::optional_trimmed_url_env("SUMMARIZER_BASE_URL");
    let summarizer_default_enabled = explicit_summarizer_url.is_some();
    let summarizer_url = explicit_summarizer_url
        .or_else(|| litellm_url.clone())
        .unwrap_or_default();
    let summarizer_key = startup_env::optional_trimmed_env("SUMMARIZER_KEY").or_else(|| {
        if litellm_url.as_deref() == Some(summarizer_url.as_str()) && !litellm_key.is_empty() {
            Some(litellm_key.clone())
        } else {
            None
        }
    });

    let fleet_config = crate::fleet::FleetConfig::load_from_env()?.unwrap_or_default();
    let default_prefix_mode = if !fleet_config.is_empty() {
        crate::fleet::PrefixMode::Strict
    } else {
        crate::fleet::PrefixMode::Legacy
    };
    let prefix_mode = startup_env::optional_trimmed_env("PREFIX_MODE")
        .and_then(|v| crate::fleet::PrefixMode::parse_env(&v))
        .or(fleet_config.default_prefix_mode)
        .unwrap_or(default_prefix_mode);

    Ok(StartupConfig {
        db_url,
        capture_db_url,
        qdrant_url,
        litellm_url,
        litellm_key,
        api_keys: startup_env::api_keys_from_env(),
        default_model: default_model.clone(),
        summarizer_url,
        summarizer_key,
        summarizer_model: env::var("SUMMARIZER_MODEL").unwrap_or_else(|_| default_model.clone()),
        total_recall_url: startup_env::optional_trimmed_url_env("TOTAL_RECALL_URL"),
        vllm_metrics_url: startup_env::optional_trimmed_env("VLLM_METRICS_URL"),
        summarizer_max_tokens: startup_env::parsed_env_min(
            "SUMMARIZER_MAX_TOKENS",
            state::SUMMARIZER_MAX_TOKENS,
            1,
        ),
        default_task: env::var("DEFAULT_TASK").unwrap_or_else(|_| "engineering".to_string()),
        cache_ttl_ms: startup_env::parsed_env("CONTEXT_CACHE_TTL_MS", state::CONTEXT_CACHE_TTL_MS),
        context_decay_rate: startup_env::parsed_env(
            "CONTEXT_DECAY_RATE",
            state::DEFAULT_CONTEXT_DECAY_RATE,
        ),
        rate_limit_per_minute: startup_env::parsed_env("RATE_LIMIT_PER_MINUTE", 60),
        rate_limit_burst: startup_env::parsed_env("RATE_LIMIT_BURST", 30),
        execution_feedback_enabled: startup_env::bool_env("EXECUTION_FEEDBACK_ENABLED", true),
        trajectory_capture_enabled: startup_env::bool_env("TRAJECTORY_CAPTURE_ENABLED", true),
        trajectory_idle_timeout_sec: startup_env::parsed_env(
            "TRAJECTORY_IDLE_TIMEOUT_SEC",
            crate::trajectory::DEFAULT_TRAJECTORY_IDLE_TIMEOUT_SEC,
        ),
        sampling_config: sampling::SamplingConfig::from_env()?,
        failure_history_token_budget: startup_env::parsed_env(
            "FAILURE_HISTORY_TOKEN_BUDGET",
            state::DEFAULT_FAILURE_HISTORY_TOKEN_BUDGET,
        ),
        feature_extraction_enabled: feature_extraction::feature_extraction_enabled_from_env(),
        tool_mediation_enabled: startup_env::bool_env("TOOL_MEDIATION_ENABLED", true),
        classification_routing_enabled: startup_env::bool_env(
            "CLASSIFICATION_ROUTING_ENABLED",
            false,
        ),
        route_model_small: startup_env::optional_trimmed_env("ROUTE_MODEL_SMALL"),
        route_model_strong: startup_env::optional_trimmed_env("ROUTE_MODEL_STRONG"),
        prefix_cache_canary_enabled: startup_env::bool_env("PREFIX_CACHE_CANARY_ENABLED", false),
        prefix_cache_canary_namespace_allowlist: startup_env::comma_list_env(
            "PREFIX_CACHE_CANARY_NAMESPACE_ALLOWLIST",
        ),
        summarizer_enabled: startup_env::bool_env("SUMMARIZER_ENABLED", summarizer_default_enabled),
        history_compaction_enabled: startup_env::bool_env("HISTORY_COMPACTION_ENABLED", false),
        history_keep_recent_turns: startup_env::parsed_env("HISTORY_KEEP_RECENT_TURNS", 3),
        history_clamp_bytes: startup_env::parsed_env("HISTORY_CLAMP_BYTES", 1500),
        operational_constraints_token_budget:
            feature_extraction::operational_constraints_token_budget_from_env(),
        background_work_concurrency: startup_env::parsed_env_min(
            "BACKGROUND_WORK_CONCURRENCY",
            state::DEFAULT_BACKGROUND_WORK_CONCURRENCY,
            1,
        ),
        litellm_request_timeout_secs: startup_env::parsed_env_min(
            "LITELLM_REQUEST_TIMEOUT_SECS",
            300,
            1,
        ),
        embed_model_path: startup_env::optional_trimmed_env("EMBED_MODEL_PATH"),
        startup_backfill_blocking: startup_env::bool_env("STARTUP_BACKFILL_BLOCKING", false),
        prefix_mode,
        stream_heartbeat_interval_ms: startup_env::parsed_env_min(
            "STREAM_HEARTBEAT_INTERVAL_MS",
            2000,
            250,
        ),
        stream_status_in_reasoning: startup_env::bool_env(
            "STREAM_STATUS_IN_REASONING",
            !fleet_config.is_empty(),
        ),
        typesafe_config: crate::typesafe_judge::TypeSafeConfig::from_env(),
        fleet_config,
    })
}
