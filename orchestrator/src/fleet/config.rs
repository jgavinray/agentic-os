use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrefixMode {
    /// Never mutate `system` or `tools` across turns. Dynamic guidance goes to
    /// the latest user turn only so vLLM KV prefix caching stays intact.
    #[default]
    Strict,
    /// Legacy small-model mode: injects prose contracts and shapes tool menus.
    Legacy,
}

impl PrefixMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Legacy => "legacy",
        }
    }

    pub fn parse_env(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "strict" | "cache_preserving" | "frontier" => Some(Self::Strict),
            "legacy" | "mutate" | "small_model" => Some(Self::Legacy),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    #[default]
    Vllm,
    #[serde(rename = "tensorfold", alias = "tensor_fold")]
    TensorFold,
    #[serde(rename = "openai", alias = "open_ai")]
    OpenAi,
    #[serde(rename = "litellm", alias = "lite_llm")]
    LiteLlm,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::TensorFold => "tensorfold",
            Self::OpenAi => "openai",
            Self::LiteLlm => "litellm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Glm53,
    Glm53Flash,
    #[serde(rename = "deepseek_v41_flash", alias = "deep_seek_v41_flash")]
    DeepSeekV41Flash,
    Qwen38Flash,
    Qwen4,
    #[default]
    Generic,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Glm53 => "glm53",
            Self::Glm53Flash => "glm53_flash",
            Self::DeepSeekV41Flash => "deepseek_v41_flash",
            Self::Qwen38Flash => "qwen38_flash",
            Self::Qwen4 => "qwen4",
            Self::Generic => "generic",
        }
    }

    pub fn infer_from_model_name(model: &str) -> Self {
        let m = model.to_ascii_lowercase();
        if m.contains("glm-5.3-flash") || m.contains("glm5.3-flash") || m.contains("glm53-flash") {
            Self::Glm53Flash
        } else if m.contains("glm-5.3") || m.contains("glm5.3") || m.contains("glm53") {
            Self::Glm53
        } else if m == "dsv41"
            || m.contains("dsv41")
            || m.contains("deepseek-v4.1")
            || m.contains("deepseek-v41")
            || m.contains("deepseek_v41")
            || (m.contains("deepseek") && m.contains("4.1"))
        {
            Self::DeepSeekV41Flash
        } else if m.contains("qwen4") || m.contains("qwen-4") {
            Self::Qwen4
        } else if m.contains("qwen3.8") || m.contains("qwen-3.8") || m.contains("qwen38") {
            Self::Qwen38Flash
        } else {
            Self::Generic
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FleetRole {
    Fast,
    Subagent,
    Coder,
    Agent,
    Critic,
    Heavy,
}

impl FleetRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Subagent => "subagent",
            Self::Coder => "coder",
            Self::Agent => "agent",
            Self::Critic => "critic",
            Self::Heavy => "heavy",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "subagent" => Some(Self::Subagent),
            "coder" => Some(Self::Coder),
            "agent" => Some(Self::Agent),
            "critic" => Some(Self::Critic),
            "heavy" => Some(Self::Heavy),
            _ => None,
        }
    }

    pub fn tier_rank(self) -> u8 {
        match self {
            Self::Fast | Self::Subagent => 0,
            Self::Coder => 1,
            Self::Agent | Self::Critic => 2,
            Self::Heavy => 3,
        }
    }

    /// Return the next heavier role when escalating after repeated failures.
    pub fn escalate(self) -> Self {
        match self {
            Self::Fast | Self::Subagent => Self::Coder,
            Self::Coder => Self::Agent,
            Self::Agent | Self::Critic => Self::Heavy,
            Self::Heavy => Self::Heavy,
        }
    }

    /// Fallback role search order if no backend explicitly advertises this role.
    pub fn fallback_order(self) -> &'static [FleetRole] {
        match self {
            Self::Fast => &[
                Self::Fast,
                Self::Subagent,
                Self::Coder,
                Self::Agent,
                Self::Heavy,
            ],
            Self::Subagent => &[
                Self::Subagent,
                Self::Fast,
                Self::Coder,
                Self::Agent,
                Self::Heavy,
            ],
            Self::Coder => &[Self::Coder, Self::Agent, Self::Heavy, Self::Fast],
            Self::Agent => &[Self::Agent, Self::Coder, Self::Heavy, Self::Fast],
            Self::Critic => &[
                Self::Critic,
                Self::Heavy,
                Self::Agent,
                Self::Coder,
                Self::Fast,
            ],
            Self::Heavy => &[Self::Heavy, Self::Agent, Self::Coder, Self::Fast],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    Low,
    Medium,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    pub fn bump(self) -> Self {
        match self {
            Self::Off => Self::Low,
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High | Self::Max => Self::Max,
        }
    }

    pub(crate) fn from_local_policy(policy: crate::local_reasoning::LocalReasoningPolicy) -> Self {
        match policy {
            crate::local_reasoning::LocalReasoningPolicy::Low => Self::Low,
            crate::local_reasoning::LocalReasoningPolicy::Medium => Self::Medium,
            crate::local_reasoning::LocalReasoningPolicy::High => Self::High,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendConfig {
    pub id: String,
    #[serde(default)]
    pub kind: BackendKind,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    pub model: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub family: Option<ModelFamily>,
    #[serde(default)]
    pub roles: Vec<FleetRole>,
    #[serde(default)]
    pub prefix_mode: Option<PrefixMode>,
    #[serde(default)]
    pub vllm_metrics_url: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<usize>,
    /// Maximum fraction of `max_model_len` allowed for a single prompt (e.g. 0.75).
    #[serde(default)]
    pub max_prompt_len_fraction: Option<f64>,
    /// Total KV cache pool capacity in tokens (e.g. 853921 on 2x DGX Spark).
    #[serde(default)]
    pub kv_pool_tokens: Option<usize>,
    /// Maximum fraction of `kv_pool_tokens` allowed for a single prompt (e.g. 0.25).
    #[serde(default)]
    pub max_prompt_pool_fraction: Option<f64>,
    #[serde(default)]
    pub default_temperature: Option<f64>,
    /// Floor for temperature clamping (e.g. 0.6 to avoid temperature=0 TP deadlocks).
    #[serde(default)]
    pub min_temperature: Option<f64>,
    /// Optional default `top_k` applied on Anthropic `/v1/messages` when sampling with temperature > 0.
    #[serde(default)]
    pub default_top_k: Option<u32>,
    /// Optional upper bound for `top_k` clamping (e.g. 56 for TensorFold's sampler).
    #[serde(default)]
    pub max_top_k: Option<u32>,
    /// Optional default `top_p` applied on OpenAI `/v1/chat/completions` when sampling with temperature > 0.
    #[serde(default)]
    pub default_top_p: Option<f64>,
    /// Optional default `presence_penalty` applied on OpenAI `/v1/chat/completions` when sampling with temperature > 0.
    #[serde(default)]
    pub default_presence_penalty: Option<f64>,
    /// Optional upper bound on `max_tokens` / `max_completion_tokens` for this backend.
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// Prompt token threshold above which unescalated reasoning effort is capped to `medium`.
    #[serde(default)]
    pub high_context_effort_threshold_tokens: Option<usize>,
    /// Observed cold prefill speed (tokens/sec) used to seed live prefill progress/ETA
    /// estimates before the control plane has learned a rate from real traffic.
    #[serde(default)]
    pub prefill_tokens_per_sec: Option<f64>,
    /// Observed decode speed (tokens/sec) used to seed live decode-rate
    /// estimates before the control plane has learned a rate from real
    /// traffic (swarm review item 4).
    #[serde(default)]
    pub decode_tokens_per_sec: Option<f64>,
    /// Maximum concurrent in-flight requests this backend can make progress on. Requests
    /// routed past this limit queue behind each other at the engine, so the router treats
    /// the backend as full (sticky affinity included). `None` means unlimited.
    #[serde(default)]
    pub max_in_flight: Option<usize>,
    #[serde(default)]
    pub supports_anthropic_messages: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl BackendConfig {
    pub fn effective_family(&self) -> ModelFamily {
        self.family
            .unwrap_or_else(|| ModelFamily::infer_from_model_name(&self.model))
    }

    /// Whether the backend already has its full complement of in-flight requests.
    /// Backends without an explicit `max_in_flight` default to
    /// DEFAULT_MAX_IN_FLIGHT (external review item 5: a ~60 tok/s model
    /// serves 2–4 concurrent requests well; unbounded pile-up queues
    /// everything behind one generation).
    pub fn at_capacity(&self, in_flight_count: usize) -> bool {
        in_flight_count >= self.effective_max_in_flight()
    }

    pub fn effective_max_in_flight(&self) -> usize {
        self.max_in_flight.unwrap_or(DEFAULT_MAX_IN_FLIGHT)
    }

    pub fn matches_model_name(&self, requested: &str) -> bool {
        let needle = requested.trim();
        if needle.is_empty() {
            return false;
        }
        self.id.eq_ignore_ascii_case(needle)
            || self.model.eq_ignore_ascii_case(needle)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(needle))
    }

    pub fn effective_prefix_mode(&self, global_default: PrefixMode) -> PrefixMode {
        self.prefix_mode.unwrap_or(global_default)
    }

    pub fn trimmed_base_url(&self) -> String {
        self.base_url.trim_end_matches('/').to_string()
    }

    /// Maximum safe prompt token count for this backend, derived from both
    /// `max_model_len * max_prompt_len_fraction` and `kv_pool_tokens * max_prompt_pool_fraction`.
    pub fn max_safe_prompt_tokens(&self) -> Option<usize> {
        let by_model_len = match (self.max_model_len, self.max_prompt_len_fraction) {
            (Some(len), Some(frac)) if frac > 0.0 && frac <= 1.0 => {
                Some((len as f64 * frac) as usize)
            }
            (Some(len), None) => Some(len),
            _ => None,
        };
        let by_kv_pool = match (self.kv_pool_tokens, self.max_prompt_pool_fraction) {
            (Some(pool), Some(frac)) if frac > 0.0 && frac <= 1.0 => {
                Some((pool as f64 * frac) as usize)
            }
            (Some(pool), None) => Some((pool as f64 * 0.25) as usize),
            _ => None,
        };
        match (by_model_len, by_kv_pool) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RiskProfile {
    pub name: String,
    #[serde(default)]
    pub path_patterns: Vec<String>,
    #[serde(default)]
    pub text_patterns: Vec<String>,
    #[serde(default)]
    pub min_role: Option<FleetRole>,
    #[serde(default)]
    pub min_effort: Option<ReasoningEffort>,
}

impl RiskProfile {
    pub fn matches(&self, text: &str) -> bool {
        let lower = text.to_ascii_lowercase();
        for pat in &self.path_patterns {
            let needle = pat.trim_matches('*').trim().to_ascii_lowercase();
            if !needle.is_empty() && lower.contains(&needle) {
                return true;
            }
        }
        for pat in &self.text_patterns {
            let needle = pat.trim().to_ascii_lowercase();
            if !needle.is_empty() && lower.contains(&needle) {
                return true;
            }
        }
        false
    }
}

/// Default per-backend concurrency cap when `max_in_flight` is absent
/// (external review item 5).
pub const DEFAULT_MAX_IN_FLIGHT: usize = 3;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FleetConfig {
    #[serde(default)]
    pub default_prefix_mode: Option<PrefixMode>,
    #[serde(default)]
    pub backends: Vec<BackendConfig>,
    #[serde(default)]
    pub risk_profiles: Vec<RiskProfile>,
    /// Typical expected output (tokens) per role when a request carries no
    /// `max_tokens`. Caps the decode half of the time-based routing score so
    /// a Fast one-liner does not look like a 32k-token Heavy generation
    /// (external review item 2). Configurable via fleet.json; defaults to
    /// DEFAULT_ROLE_OUTPUT_CAPS.
    #[serde(default)]
    pub role_output_caps: std::collections::HashMap<String, usize>,
}

/// Default role output caps (tokens) when fleet.json declares none.
pub const DEFAULT_ROLE_OUTPUT_CAPS: &[(&str, usize)] = &[
    ("fast", 512),
    ("subagent", 2_048),
    ("coder", 4_096),
    ("agent", 8_192),
    ("critic", 2_048),
    ("heavy", 8_192),
];

impl FleetConfig {
    /// Typical expected output tokens for a role, from fleet.json when
    /// declared, else DEFAULT_ROLE_OUTPUT_CAPS.
    pub fn role_output_cap(&self, role: &FleetRole) -> usize {
        let key = role.as_str();
        if let Some(cap) = self.role_output_caps.get(key) {
            return *cap;
        }
        DEFAULT_ROLE_OUTPUT_CAPS
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .unwrap_or(2_048)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, anyhow::Error> {
        let cfg: Self = serde_json::from_str(raw)?;
        Ok(cfg)
    }

    pub fn from_file(path: &Path) -> Result<Self, anyhow::Error> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn load_from_env() -> Result<Option<Self>, anyhow::Error> {
        if let Ok(raw) = std::env::var("FLEET_CONFIG_JSON") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Ok(Some(Self::from_json_str(trimmed)?));
            }
        }
        if let Ok(path) = std::env::var("FLEET_CONFIG_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                return Ok(Some(Self::from_file(Path::new(trimmed))?));
            }
        }
        Ok(None)
    }

    pub fn is_empty(&self) -> bool {
        self.backends.iter().all(|b| !b.enabled)
    }

    pub fn matching_risk_profiles(&self, text: &str) -> Vec<&RiskProfile> {
        self.risk_profiles
            .iter()
            .filter(|p| p.matches(text))
            .collect()
    }
}
