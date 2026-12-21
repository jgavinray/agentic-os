use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::fleet::adapter::estimate_prompt_tokens;
use crate::fleet::config::{
    BackendConfig, BackendKind, FleetConfig, FleetRole, PrefixMode, ReasoningEffort,
};
use crate::fleet::escalation::{evaluate_escalation, EscalationDecision, TrajectorySignals};
use crate::request_classification_types::{RecommendedRoute, RequestIntent};

const CIRCUIT_FAILURE_THRESHOLD: u32 = 3;
const CIRCUIT_COOLDOWN: Duration = Duration::from_secs(30);
const MAX_STICKY_ENTRIES: usize = 2048;

#[derive(Clone, Debug)]
struct StickyRoute {
    backend_id: String,
    last_used: Instant,
    /// Estimated prompt tokens at the time this trajectory last used the
    /// backend — the reusable-prefix floor for KV-affinity scoring.
    last_prompt_tokens: usize,
}

#[derive(Clone, Debug, Default)]
struct CircuitState {
    consecutive_failures: u32,
    open_until: Option<Instant>,
}

/// Time-based load snapshot for routing: queued work per backend in tokens
/// (prefill, decode) plus each backend's learned speeds. Replaces raw
/// in-flight request counts as the load signal (external review item 2).
#[derive(Clone, Debug, Default)]
pub struct LoadSnapshot {
    /// Queued (prefill, decode) token pairs per backend id.
    pub queued_tokens: HashMap<String, (f64, f64)>,
    /// Learned prefill speed per backend id (tokens/sec).
    pub prefill_rates: HashMap<String, f64>,
    /// Learned decode speed per backend id (tokens/sec).
    pub decode_rates: HashMap<String, f64>,
}

impl LoadSnapshot {
    /// Estimated seconds until this backend starts serving a NEW request
    /// (work queued ahead of it).
    fn wait_seconds(&self, backend_id: &str, tuning: &FleetTuning) -> f64 {
        let Some((q_prefill, q_decode)) = self.queued_tokens.get(backend_id) else {
            return 0.0;
        };
        let prefill_rate = self
            .prefill_rates
            .get(backend_id)
            .copied()
            .unwrap_or(tuning.default_prefill_rate);
        let decode_rate = self
            .decode_rates
            .get(backend_id)
            .copied()
            .unwrap_or(tuning.default_decode_rate);
        q_prefill / prefill_rate.max(1.0) + q_decode / decode_rate.max(1.0)
    }

    /// Estimated seconds to serve this request once started.
    fn cost_seconds(
        &self,
        backend_id: &str,
        uncached_prompt_tokens: usize,
        expected_output_tokens: usize,
        tuning: &FleetTuning,
    ) -> f64 {
        let prefill_rate = self
            .prefill_rates
            .get(backend_id)
            .copied()
            .unwrap_or(tuning.default_prefill_rate);
        let decode_rate = self
            .decode_rates
            .get(backend_id)
            .copied()
            .unwrap_or(tuning.default_decode_rate);
        uncached_prompt_tokens as f64 / prefill_rate.max(1.0)
            + expected_output_tokens as f64 / decode_rate.max(1.0)
    }

    /// Total score: wait + cost, in seconds (lower is better).
    fn score_seconds(
        &self,
        backend_id: &str,
        uncached_prompt_tokens: usize,
        expected_output_tokens: usize,
        tuning: &FleetTuning,
    ) -> f64 {
        self.wait_seconds(backend_id, tuning)
            + self.cost_seconds(backend_id, uncached_prompt_tokens, expected_output_tokens, tuning)
    }
}

/// Typical decode rate when a backend's own has not been learned (tokens/sec).
/// Overridable via `FLEET_DEFAULT_DECODE_RATE`.
pub const DEFAULT_DECODE_RATE: f64 = 60.0;

/// Typical cold-prefill rate until learned (tokens/sec) — conservative for
/// single-GPU local backends. Overridable via `FLEET_DEFAULT_PREFILL_RATE`.
pub const DEFAULT_PREFILL_RATE: f64 = 2000.0;

pub struct RouteRequest<'a> {
    pub requested_model: Option<&'a str>,
    /// True when the requested model is the orchestrator's DEFAULT_MODEL
    /// (client omitted `model`) — such requests route by role instead of
    /// pinning to the default model's backend.
    pub is_default_model: Option<bool>,
    /// Expected output tokens for this request: `max_tokens` from the payload
    /// when present, else a role-typical cap. Used by time-based scoring.
    pub expected_output_tokens: Option<usize>,
    /// Time-based load snapshot (queued tokens + learned speeds).
    pub load: LoadSnapshot,
    pub explicit_backend_id: Option<&'a str>,
    pub trajectory_id: Option<Uuid>,
    pub user_content: &'a str,
    pub intent: Option<RequestIntent>,
    pub recommended_route: Option<RecommendedRoute>,
    pub base_effort: ReasoningEffort,
    pub signals: &'a TrajectorySignals,
    pub payload: &'a serde_json::Value,
    pub is_anthropic_endpoint: bool,
}

#[derive(Clone, Debug)]
pub struct ResolvedTarget {
    pub backend: BackendConfig,
    pub prefix_mode: PrefixMode,
    pub role: FleetRole,
    pub effort: ReasoningEffort,
    pub selection_reason: String,
    pub escalation: EscalationDecision,
    pub estimated_prompt_tokens: usize,
    /// Time-based score (seconds) of the winning backend: queued wait + this
    /// request's prefill/decode cost (external review items 2+6).
    pub score_seconds: Option<f64>,
}

/// Every suitable backend is at its concurrency cap (external review item 5).
/// The caller should admit via a bounded queue or return 429 with Retry-After
/// instead of piling onto a full backend.
#[derive(Clone, Debug)]
pub struct CapacityExhausted {
    /// Backend ids that serve the requested role (all at capacity).
    pub role_backends: Vec<String>,
    pub retry_after_secs: u64,
}

impl std::fmt::Display for CapacityExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "all role backends at capacity: {} (retry in {}s)",
            self.role_backends.join(", "),
            self.retry_after_secs
        )
    }
}

#[derive(Clone, Debug)]
pub enum KvGuardError {
    /// Prompt exceeds the backend's safe KV/context guard.
    Kv {
        backend_id: String,
        estimated_prompt_tokens: usize,
        max_safe_prompt_tokens: usize,
    },
    /// Every suitable backend is at its concurrency cap (external review
    /// item 5). The caller should admit via a bounded queue or return 429
    /// with Retry-After instead of piling onto a full backend.
    Capacity(CapacityExhausted),
}

impl std::fmt::Display for KvGuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvGuardError::Kv {
                backend_id,
                estimated_prompt_tokens,
                max_safe_prompt_tokens,
            } => write!(
                f,
                "prompt (~{} tokens) exceeds safe KV/context guard ({} tokens) on backend '{}'",
                estimated_prompt_tokens, max_safe_prompt_tokens, backend_id
            ),
            KvGuardError::Capacity(e) => write!(f, "{}", e),
        }
    }
}

#[derive(Clone)]
pub struct FleetRouter {
    config: Arc<FleetConfig>,
    global_prefix_mode: PrefixMode,
    sticky: Arc<RwLock<HashMap<Uuid, StickyRoute>>>,
    circuits: Arc<RwLock<HashMap<String, CircuitState>>>,
    /// Env-overridable scoring constants (external review: no unmeasured
    /// constant baked in). Read once at startup.
    tuning: FleetTuning,
}

/// Scoring constants, overridable via env so nothing unmeasured is baked in:
/// - `FLEET_DEFAULT_PREFILL_RATE` (tok/s, until a backend's own is learned)
/// - `FLEET_DEFAULT_DECODE_RATE` (tok/s, until a backend's own is learned)
#[derive(Clone, Copy, Debug)]
pub struct FleetTuning {
    pub default_prefill_rate: f64,
    pub default_decode_rate: f64,
}

impl Default for FleetTuning {
    fn default() -> Self {
        Self {
            default_prefill_rate: DEFAULT_PREFILL_RATE,
            default_decode_rate: DEFAULT_DECODE_RATE,
        }
    }
}

impl FleetTuning {
    fn from_env() -> Self {
        Self {
            default_prefill_rate: crate::startup_env::parsed_env(
                "FLEET_DEFAULT_PREFILL_RATE",
                DEFAULT_PREFILL_RATE,
            ),
            default_decode_rate: crate::startup_env::parsed_env(
                "FLEET_DEFAULT_DECODE_RATE",
                DEFAULT_DECODE_RATE,
            ),
        }
    }
}

impl FleetRouter {
    pub fn new(config: FleetConfig, global_prefix_mode: PrefixMode) -> Self {
        let effective_prefix = config.default_prefix_mode.unwrap_or(global_prefix_mode);
        Self {
            config: Arc::new(config),
            global_prefix_mode: effective_prefix,
            sticky: Arc::new(RwLock::new(HashMap::new())),
            circuits: Arc::new(RwLock::new(HashMap::new())),
            tuning: FleetTuning::from_env(),
        }
    }

    /// Fleet config (backends, role output caps, risk profiles).
    pub fn config(&self) -> &FleetConfig {
        &self.config
    }

    pub fn is_empty(&self) -> bool {
        self.config.is_empty()
    }

    pub fn global_prefix_mode(&self) -> PrefixMode {
        self.global_prefix_mode
    }

    pub fn backends(&self) -> &[BackendConfig] {
        &self.config.backends
    }

    pub fn enabled_backends(&self) -> Vec<&BackendConfig> {
        self.config.backends.iter().filter(|b| b.enabled).collect()
    }

    pub fn record_success(&self, backend_id: &str) {
        if let Ok(mut circuits) = self.circuits.write() {
            if let Some(entry) = circuits.get_mut(backend_id) {
                entry.consecutive_failures = 0;
                entry.open_until = None;
            }
        }
    }

    pub fn record_failure(&self, backend_id: &str) {
        if let Ok(mut circuits) = self.circuits.write() {
            let entry = circuits.entry(backend_id.to_string()).or_default();
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            if entry.consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD {
                entry.open_until = Some(Instant::now() + CIRCUIT_COOLDOWN);
                tracing::warn!(
                    backend_id,
                    failures = entry.consecutive_failures,
                    cooldown_secs = CIRCUIT_COOLDOWN.as_secs(),
                    "fleet backend circuit breaker opened"
                );
            }
        }
    }

    pub fn is_healthy(&self, backend_id: &str) -> bool {
        let Ok(circuits) = self.circuits.read() else {
            return true;
        };
        match circuits.get(backend_id).and_then(|c| c.open_until) {
            Some(until) => Instant::now() >= until,
            None => true,
        }
    }

    pub fn resolve(&self, req: &RouteRequest<'_>) -> Result<Option<ResolvedTarget>, KvGuardError> {
        self.resolve_with_load(req, &HashMap::new())
    }

    pub fn resolve_with_load(
        &self,
        req: &RouteRequest<'_>,
        in_flight: &HashMap<String, usize>,
    ) -> Result<Option<ResolvedTarget>, KvGuardError> {
        let enabled = self.enabled_backends();
        if enabled.is_empty() {
            return Ok(None);
        }

        let estimated_tokens = estimate_prompt_tokens(req.payload);
        let judge_role = req
            .signals
            .judge_signals
            .as_ref()
            .and_then(|j| j.suggested_role);
        let base_role = infer_base_role(
            req.requested_model,
            req.intent,
            req.recommended_route,
            judge_role,
        );
        let matched_profiles = self.config.matching_risk_profiles(req.user_content);
        let escalation =
            evaluate_escalation(base_role, req.base_effort, req.signals, &matched_profiles);

        // 1. Explicit backend override via header (`x-agent-backend`) or exact backend id / model name / alias.
        // Admission control applies to pins too (external review item 5): a
        // pinned backend at its concurrency cap returns Capacity so the caller
        // can 429 instead of queueing behind a full backend. Use
        // `is_healthy`-checked auto routing if you need a fallback instead.
        let capacity_error = |backends: Vec<String>| {
            let retry_after_secs = backends
                .iter()
                .filter_map(|id| enabled.iter().find(|b| &b.id == id))
                .map(|b| req.load.wait_seconds(&b.id, &self.tuning))
                .fold(f64::INFINITY, f64::min)
                .ceil()
                .max(1.0) as u64;
            KvGuardError::Capacity(CapacityExhausted {
                role_backends: backends,
                retry_after_secs,
            })
        };
        if let Some(explicit_id) = req.explicit_backend_id {
            if let Some(backend) = enabled.iter().copied().find(|b| b.id == explicit_id) {
                let count = in_flight.get(&backend.id).copied().unwrap_or(0);
                if backend.at_capacity(count) {
                    return Err(capacity_error(vec![backend.id.clone()]));
                }
                return self.finalize_target(
                    backend,
                    &enabled,
                    estimated_tokens,
                    escalation,
                    req.trajectory_id,
                    req.is_anthropic_endpoint,
                    "explicit_backend_header",
                    None,
                );
            }
        }
        // Exact-model match honors an explicit client model request, but the
        // orchestrator's DEFAULT_MODEL is a deployment default, not a client
        // demand: pinning every default-model request to one backend starves
        // the rest of the fleet (swarm review finding). When the request
        // carries the default model, fall through to role-based selection.
        if let Some(requested_model) = req.requested_model {
            let is_default_model = req.is_default_model.unwrap_or(false);
            if !is_default_model {
                if let Some(backend) = enabled.iter().copied().find(|b| {
                    b.matches_model_name(requested_model)
                        && backend_supports_endpoint(b, req.is_anthropic_endpoint)
                }) {
                    if !escalation.break_sticky_affinity {
                        let count = in_flight.get(&backend.id).copied().unwrap_or(0);
                        if backend.at_capacity(count) {
                            return Err(capacity_error(vec![backend.id.clone()]));
                        }
                        return self.finalize_target(
                            backend,
                            &enabled,
                            estimated_tokens,
                            escalation,
                            req.trajectory_id,
                            req.is_anthropic_endpoint,
                            "exact_model_match",
                            None,
                        );
                    }
                }
            }
        }

        // 2. (Removed) Trajectory-sticky affinity no longer returns early:
        // the sticky backend is now preferred inside role-based selection via
        // the time score (its cached prefix lowers its cost), and a queued
        // backend loses to an idle one automatically (external review item 4).

        // 3. Role-based selection with fallback order, preferring healthy backends that fit KV guard
        //    and balancing shared roles across whichever backend has fewer in-flight requests.
        let previous_sticky = if escalation.break_sticky_affinity {
            req.trajectory_id.and_then(|tid| self.get_sticky(tid))
        } else {
            None
        };

        let mut chosen: Option<&BackendConfig> = None;
        let mut busy_spillover = false;
        let mut selected_score_seconds: Option<f64> = None;
        // Why candidates were excluded, so a None result can be attributed:
        // capacity exhaustion (429 + Retry-After is actionable) vs unhealthy
        // (circuit open) or KV-guard no-fit (retrying won't help) — external
        // review: don't mask outages behind a capacity 429.
        let mut capacity_blocked: Vec<String> = Vec::new();
        let mut unhealthy_or_unfit: Vec<String> = Vec::new();

        for role in escalation.role.fallback_order() {
            if escalation.break_sticky_affinity
                && escalation.escalated
                && role.tier_rank() < escalation.role.tier_rank()
            {
                // During upward escalation, try equal/higher tiers before falling back to lower tiers.
                continue;
            }
            let candidates: Vec<&BackendConfig> = enabled
                .iter()
                .copied()
                .filter(|backend| {
                    if !backend.roles.contains(role) {
                        return false;
                    }
                    if self.is_healthy(&backend.id)
                        && backend_supports_endpoint(backend, req.is_anthropic_endpoint)
                        && backend_fits_prompt(backend, estimated_tokens)
                    {
                        if backend.at_capacity(in_flight.get(&backend.id).copied().unwrap_or(0)) {
                            // A multi-role backend is visited once per role in
                            // the fallback chain; record it once.
                            if !capacity_blocked.contains(&backend.id) {
                                capacity_blocked.push(backend.id.clone());
                            }
                            false
                        } else {
                            true
                        }
                    } else if !unhealthy_or_unfit.contains(&backend.id) {
                        unhealthy_or_unfit.push(backend.id.clone());
                        false
                    } else {
                        false
                    }
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }

            let pool: Vec<&BackendConfig> = if let Some(ref prev) = previous_sticky {
                let non_prev: Vec<&BackendConfig> = candidates
                    .iter()
                    .copied()
                    .filter(|b| &b.id != prev)
                    .collect();
                if non_prev.is_empty() {
                    // Wait for higher tier in fallback_order instead of staying stuck on `prev`.
                    continue;
                }
                non_prev
            } else {
                candidates
            };

            let primary_id = &pool[0].id;
            // Time-based selection (external review items 2+3): score each
            // candidate by estimated seconds to complete THIS request —
            // queued work ahead of it (wait) plus its own prefill+decode
            // cost — with the prompt reduced by the prefix the backend
            // already holds for this conversation. Sticky affinity falls out
            // naturally: a warm backend skips re-prefill and wins unless its
            // queue costs more than re-prefilling elsewhere.
            let expected_output = req
                .expected_output_tokens
                .unwrap_or(self.config.role_output_cap(&escalation.role));
            let selected = *pool
                .iter()
                .min_by(|a, b| {
                    let score_a = self.time_score(req, a, estimated_tokens, expected_output);
                    let score_b = self.time_score(req, b, estimated_tokens, expected_output);
                    score_a
                        .partial_cmp(&score_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .expect("non-empty candidate pool");
            busy_spillover = &selected.id != primary_id;
            selected_score_seconds = Some(self.time_score(
                req,
                &selected,
                estimated_tokens,
                expected_output,
            ));
            chosen = Some(selected);
            break;
        }

        // Relax tier-floor filter first while preserving endpoint compatibility and preferring
        // backends other than `previous_sticky`, then fall back to endpoint-relaxed or any healthy backend.
        let chosen = chosen
            .or_else(|| {
                for require_non_prev in [true, false] {
                    for role in escalation.role.fallback_order() {
                        let candidates: Vec<&BackendConfig> = enabled
                            .iter()
                            .copied()
                            .filter(|backend| {
                                backend.roles.contains(role)
                                    && self.is_healthy(&backend.id)
                                    && backend_supports_endpoint(backend, req.is_anthropic_endpoint)
                                    && backend_fits_prompt(backend, estimated_tokens)
                                    && !backend.at_capacity(
                                        in_flight.get(&backend.id).copied().unwrap_or(0),
                                    )
                                    && (!require_non_prev
                                        || previous_sticky
                                            .as_ref()
                                            .is_none_or(|prev| &backend.id != prev))
                            })
                            .collect();
                        if candidates.is_empty() {
                            continue;
                        }
                        if let Some(best) = candidates
                            .iter()
                            .copied()
                            .min_by_key(|b| in_flight.get(&b.id).copied().unwrap_or(0))
                        {
                            return Some(best);
                        }
                    }
                }
                None
            })
            .or_else(|| {
                for role in escalation.role.fallback_order() {
                    let candidates: Vec<&BackendConfig> = enabled
                        .iter()
                        .copied()
                        .filter(|backend| {
                            backend.roles.contains(role)
                                && self.is_healthy(&backend.id)
                                && backend_fits_prompt(backend, estimated_tokens)
                                && !backend
                                    .at_capacity(in_flight.get(&backend.id).copied().unwrap_or(0))
                        })
                        .collect();
                    if candidates.is_empty() {
                        continue;
                    }
                    let pool: Vec<&BackendConfig> = if let Some(ref prev) = previous_sticky {
                        let non_prev: Vec<&BackendConfig> = candidates
                            .iter()
                            .copied()
                            .filter(|b| &b.id != prev)
                            .collect();
                        if non_prev.is_empty() {
                            candidates
                        } else {
                            non_prev
                        }
                    } else {
                        candidates
                    };
                    if let Some(best) = pool
                        .iter()
                        .copied()
                        .min_by_key(|b| in_flight.get(&b.id).copied().unwrap_or(0))
                    {
                        return Some(best);
                    }
                }
                None
            });
        // External review item 5: no last-resort fallback. When every
        // suitable backend is at capacity, return None so the caller can
        // admit via the bounded queue / 429 path instead of piling onto a
        // full backend's generation.

        let Some(backend) = chosen else {
            // External review item 5: every suitable backend is at its
            // concurrency cap → Capacity (429 + Retry-After is actionable).
            // But when NO backend was excluded by capacity — the fleet is
            // unhealthy (circuit open) or the prompt fits no KV guard — a
            // capacity 429 would mislead the client into retrying a request
            // that can never succeed. Fall through to Ok(None) (the caller's
            // no-fleet path) and log the real reason.
            if capacity_blocked.is_empty() {
                tracing::warn!(
                    role = escalation.role.as_str(),
                    excluded = ?unhealthy_or_unfit,
                    "no fleet backend available: all unhealthy or prompt exceeds KV guard"
                );
                return Ok(None);
            }
            let retry_after_secs = capacity_blocked
                .iter()
                .filter_map(|id| enabled.iter().find(|b| &b.id == id))
                .map(|b| req.load.wait_seconds(&b.id, &self.tuning))
                .fold(f64::INFINITY, f64::min)
                .ceil()
                .max(1.0) as u64;
            return Err(KvGuardError::Capacity(CapacityExhausted {
                role_backends: capacity_blocked,
                retry_after_secs,
            }));
        };

        let reason = if escalation.escalated {
            format!("fleet_role_escalated:{}", escalation.reason)
        } else if busy_spillover {
            format!("fleet_role:{}:busy_spillover", escalation.role.as_str())
        } else {
            format!("fleet_role:{}", escalation.role.as_str())
        };

        self.finalize_target(
            backend,
            &enabled,
            estimated_tokens,
            escalation,
            req.trajectory_id,
            req.is_anthropic_endpoint,
            &reason,
            selected_score_seconds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_target(
        &self,
        backend: &BackendConfig,
        enabled: &[&BackendConfig],
        estimated_tokens: usize,
        escalation: EscalationDecision,
        trajectory_id: Option<Uuid>,
        is_anthropic_endpoint: bool,
        reason: &str,
        score_seconds: Option<f64>,
    ) -> Result<Option<ResolvedTarget>, KvGuardError> {
        let selected = if backend_fits_prompt(backend, estimated_tokens) {
            backend
        } else if let Some(spillover) = enabled
            .iter()
            .copied()
            .find(|b| {
                self.is_healthy(&b.id)
                    && backend_supports_endpoint(b, is_anthropic_endpoint)
                    && backend_fits_prompt(b, estimated_tokens)
            })
            .or_else(|| {
                enabled
                    .iter()
                    .copied()
                    .find(|b| self.is_healthy(&b.id) && backend_fits_prompt(b, estimated_tokens))
            })
        {
            tracing::warn!(
                original_backend = %backend.id,
                spillover_backend = %spillover.id,
                estimated_tokens,
                "prompt exceeded backend KV guard; spilling over to backend with headroom"
            );
            spillover
        } else {
            return Err(KvGuardError::Kv {
                backend_id: backend.id.clone(),
                estimated_prompt_tokens: estimated_tokens,
                max_safe_prompt_tokens: backend.max_safe_prompt_tokens().unwrap_or(0),
            });
        };

        if let Some(tid) = trajectory_id {
            self.set_sticky(tid, &selected.id, estimated_tokens);
        }

        let prefix_mode = selected.effective_prefix_mode(self.global_prefix_mode);
        let role = escalation.role;
        let mut effort = escalation.effort;
        if let Some(threshold) = selected.high_context_effort_threshold_tokens {
            if estimated_tokens >= threshold
                && !escalation.escalated
                && escalation.matched_risk_profiles.is_empty()
                && effort > ReasoningEffort::Medium
            {
                tracing::info!(
                    backend_id = %selected.id,
                    estimated_tokens,
                    threshold,
                    original_effort = effort.as_str(),
                    "throttling unescalated high-context reasoning effort to medium"
                );
                effort = ReasoningEffort::Medium;
            }
        }

        Ok(Some(ResolvedTarget {
            backend: selected.clone(),
            prefix_mode,
            role,
            effort,
            selection_reason: reason.to_string(),
            escalation,
            estimated_prompt_tokens: estimated_tokens,
            score_seconds,
        }))
    }

    fn get_sticky(&self, trajectory_id: Uuid) -> Option<String> {
        self.get_sticky_route(trajectory_id).map(|r| r.backend_id)
    }

    fn get_sticky_route(&self, trajectory_id: Uuid) -> Option<StickyRoute> {
        // Read lock only, no touch: every lookup used to take the write lock
        // just to bump last_used, serializing concurrent lookups (swarm review
        // finding). LRU recency from set_sticky is enough — an entry is
        // refreshed when a route is written for it, which is the moment that
        // matters for eviction.
        let sticky = self.sticky.read().ok()?;
        sticky.get(&trajectory_id).cloned()
    }

    /// Reusable-prefix estimate for `backend_id`: the tokens already in its KV
    /// cache from this trajectory's last request there. Zero when the backend
    /// has not served this trajectory (no affinity to reward).
    fn kv_affinity_bonus(&self, trajectory_id: Option<Uuid>, backend_id: &str) -> usize {
        trajectory_id
            .and_then(|tid| self.get_sticky_route(tid))
            .filter(|r| r.backend_id == backend_id)
            .map(|r| r.last_prompt_tokens)
            .unwrap_or(0)
    }

    /// Estimated seconds for THIS request on this backend: work queued ahead
    /// (wait) + this request's own prefill/decode cost, with the prompt
    /// reduced by the prefix the backend already holds for this conversation.
    fn time_score(
        &self,
        req: &RouteRequest<'_>,
        backend: &BackendConfig,
        estimated_tokens: usize,
        expected_output: usize,
    ) -> f64 {
        let cached = self.kv_affinity_bonus(req.trajectory_id, &backend.id);
        let uncached = estimated_tokens.saturating_sub(cached);
        req.load.score_seconds(
            &backend.id,
            uncached,
            expected_output,
            &self.tuning,
        )
    }

    pub(crate) fn set_sticky(&self, trajectory_id: Uuid, backend_id: &str, prompt_tokens: usize) {
        let Ok(mut sticky) = self.sticky.write() else {
            return;
        };
        if sticky.len() >= MAX_STICKY_ENTRIES && !sticky.contains_key(&trajectory_id) {
            // Evict the oldest sticky entry to keep memory bounded.
            if let Some(oldest_key) = sticky
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| *k)
            {
                sticky.remove(&oldest_key);
            }
        }
        sticky.insert(
            trajectory_id,
            StickyRoute {
                backend_id: backend_id.to_string(),
                last_used: Instant::now(),
                last_prompt_tokens: prompt_tokens,
            },
        );
    }
}

fn backend_supports_endpoint(backend: &BackendConfig, is_anthropic_endpoint: bool) -> bool {
    !is_anthropic_endpoint
        || backend.supports_anthropic_messages
        || backend.kind == BackendKind::LiteLlm
}

fn backend_fits_prompt(backend: &BackendConfig, estimated_tokens: usize) -> bool {
    match backend.max_safe_prompt_tokens() {
        Some(limit) => estimated_tokens <= limit,
        None => true,
    }
}

fn infer_base_role(
    requested_model: Option<&str>,
    intent: Option<RequestIntent>,
    recommended_route: Option<RecommendedRoute>,
    judge_role: Option<FleetRole>,
) -> FleetRole {
    // 1. Honor Claude tier aliases dynamically against the fleet.
    if let Some(model) = requested_model {
        let lower = model.to_ascii_lowercase();
        if lower.contains("opus") {
            return FleetRole::Heavy;
        }
        if lower.contains("haiku") {
            return FleetRole::Fast;
        }
        if lower.contains("sonnet") {
            return FleetRole::Coder;
        }
    }

    // 2. Prefer TypeSafe Jev semantic task_kind when available on `auto` / generic requests.
    if let Some(role) = judge_role {
        return role;
    }

    // 3. Map classification route + intent onto fleet roles.
    match (recommended_route, intent) {
        (Some(RecommendedRoute::StrongLocalModel), _) => FleetRole::Heavy,
        (_, Some(RequestIntent::Explain | RequestIntent::Summarize | RequestIntent::Classify)) => {
            FleetRole::Fast
        }
        (_, Some(RequestIntent::Debug | RequestIntent::Plan)) => FleetRole::Agent,
        (_, Some(RequestIntent::Implement | RequestIntent::ModifyConfig)) => FleetRole::Coder,
        (Some(RecommendedRoute::SmallLocalModel), _) => FleetRole::Fast,
        _ => FleetRole::Coder,
    }
}
