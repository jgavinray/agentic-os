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

/// Bounded-unblock rule 3a: clean Heavy turns required before stepping the
/// trajectory back down to its base role. 1 = step down after the first
/// progressing Heavy turn.
pub const HEAVY_STEPDOWN_DWELL_TURNS: u32 = 1;
/// Bounded-unblock rule 3c: turns after stepping down from Heavy during
/// which re-escalation back to Heavy is suppressed (except degenerate
/// loops >= 2).
pub const HEAVY_STEPDOWN_COOLDOWN_TURNS: u32 = 2;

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
    /// Concurrency per backend id (effective max_in_flight).
    pub concurrency: HashMap<String, usize>,
    /// Slots actually busy per backend id (active requests + reservations).
    /// The wait for a NEW request is the time until a busy slot frees:
    /// remaining queued work divided by the busy slots draining it — not by
    /// max_in_flight (objective item 3: one queued request on a cap-3
    /// backend must not look 3x faster than it is).
    pub busy_slots: HashMap<String, usize>,
}

impl LoadSnapshot {
    /// Estimated seconds until this backend starts serving a NEW request:
    /// queued work divided by the backend's concurrency (up to
    /// `max_in_flight` requests run side by side), not serially.
    pub(crate) fn wait_seconds(&self, backend_id: &str, tuning: &FleetTuning) -> f64 {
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
        // Objective item 3: divide by the slots ACTUALLY busy draining this
        // work, not by max_in_flight. One queued request on a cap-3 backend
        // frees its slot in work/1, not work/3.
        let busy = self.busy_slots.get(backend_id).copied().unwrap_or(0);
        let parallel = busy.max(1) as f64;
        (q_prefill / prefill_rate.max(1.0) + q_decode / decode_rate.max(1.0)) / parallel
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

#[derive(Clone, Debug)]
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
    /// Tokens of the prompt the winning backend already holds in KV cache
    /// for this conversation (its sticky prefix). The uncached remainder is
    /// what actually costs prefill time — the queued-token ledger must
    /// record only that (swarm review item 2).
    pub cached_prefix_tokens: usize,
    /// Expected output tokens the router scored this request with: the
    /// client's max_tokens (when sent), else the role cap, capped by the
    /// backend's own output limit (swarm review item 5). The queued-token
    /// ledger records this, not the raw role cap.
    pub expected_output_tokens: usize,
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

    /// The backend the DEFAULT_MODEL name resolves to: the backend whose
    /// id/model/aliases match the default model name; if the name resolves
    /// nowhere (stale DEFAULT_MODEL), the first configured backend stands in
    /// (config order = operator priority).
    pub fn default_backend_id(&self, default_model: &str) -> String {
        self.backend_id_for_model(default_model)
            .unwrap_or_else(|| self.config.backends[0].id.clone())
    }

    /// Backend a model name resolves to via id, model, or alias
    /// (case-insensitive). None when no backend claims the name.
    pub fn backend_id_for_model(&self, name: &str) -> Option<String> {
        let needle = name.trim();
        if needle.is_empty() {
            return None;
        }
        self.config
            .backends
            .iter()
            .find(|b| b.matches_model_name(needle))
            .map(|b| b.id.clone())
    }

    /// Fleet config (backends, role output caps, risk profiles).
    pub fn config(&self) -> &FleetConfig {
        &self.config
    }

    /// Time score for a pinned backend (swarm review item 7a): pins record
    /// score_seconds too so their decisions are auditable in the routing
    /// ledger like role-based selections. The pinned backend's cached
    /// prefix (if any) lowers its cost the same way as role selection.
    fn pin_score_seconds(
        &self,
        req: &RouteRequest<'_>,
        escalation: &EscalationDecision,
        backend: &BackendConfig,
        estimated_tokens: usize,
    ) -> Option<f64> {
        let expected = scored_expected_output_for(
            req,
            self.config.role_output_cap(&escalation.role),
            backend,
        );
        let cached = self.kv_affinity_bonus(req.trajectory_id, &backend.id);
        let uncached = estimated_tokens.saturating_sub(cached);
        Some(
            req.load
                .score_seconds(&backend.id, uncached, expected, &self.tuning),
        )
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
        let mut escalation =
            evaluate_escalation(base_role, req.base_effort, req.signals, &matched_profiles);

        // Bounded-unblock rule 3d (Heavy retry cap): two consecutive stalled
        // Heavy turns — stop spinning on Heavy and do NOT bounce to Flash.
        // Route one turn to Critic for diagnosis; the escalation reason
        // carries the handoff marker so the receiving model knows its job.
        if req.signals.consecutive_stalled_heavy_turns >= 2 {
            escalation.role = FleetRole::Critic;
            escalation.effort = escalation.effort.max(ReasoningEffort::High);
            escalation.escalated = true;
            escalation.break_sticky_affinity = true;
            escalation.peer_switch = false;
            escalation.reason = if escalation.reason.is_empty() {
                "heavy_retry_cap_critic".to_string()
            } else {
                format!("{}+heavy_retry_cap_critic", escalation.reason)
            };
        }
        // Bounded-unblock rule 3a (dwell step-down): a clean Heavy turn at
        // or above the dwell threshold steps the trajectory back to its
        // base role and starts the re-escalation cooldown, so the next
        // minor blip cannot bounce straight back to Heavy (no ping-pong).
        // Never step down on a stall (handled above: stalled turns keep the
        // Heavy streak counters and stay on Heavy via Pass B).
        else if req.signals.on_heavy
            && req.signals.consecutive_clean_heavy_turns >= HEAVY_STEPDOWN_DWELL_TURNS
        {
            // The step-down target is the task's own role, not the judge's
            // echo of the Heavy backend that just served. Re-derive the
            // base without the judge role when it would pin Heavy.
            let judge_role = req
                .signals
                .judge_signals
                .as_ref()
                .and_then(|j| j.suggested_role);
            let stepdown_base = if judge_role == Some(FleetRole::Heavy) {
                infer_base_role(
                    req.requested_model,
                    req.intent,
                    req.recommended_route,
                    None,
                )
            } else {
                base_role
            };
            escalation.role = stepdown_base;
            escalation.escalated = true;
            escalation.break_sticky_affinity = false;
            escalation.peer_switch = false;
            escalation.reason = format!(
                "heavy_step_down:cooldown={}",
                HEAVY_STEPDOWN_COOLDOWN_TURNS
            );
        }

        let pin_score_for = |b: &BackendConfig| {
            let expected = (req
                .expected_output_tokens
                .unwrap_or_else(|| self.config.role_output_cap(&escalation.role)) as u64)
                .min(b.max_output_tokens.unwrap_or(u64::MAX)) as usize;
            let cached = self.kv_affinity_bonus(req.trajectory_id, &b.id);
            let uncached = estimated_tokens.saturating_sub(cached);
            req.load.score_seconds(&b.id, uncached, expected, &self.tuning)
        };

        // 1. Explicit backend override via header (`x-agent-backend`) or exact backend id / model name / alias.
        // Admission control applies to pins too (external review item 5): a
        // pinned backend at its concurrency cap returns Capacity so the caller
        // can 429 instead of queueing behind a full backend. Use
        // `is_healthy`-checked auto routing if you need a fallback instead.
        let capacity_error = |backends: Vec<String>| {
            let base_retry_after = backends
                .iter()
                .filter_map(|id| enabled.iter().find(|b| &b.id == id))
                .map(|b| req.load.wait_seconds(&b.id, &self.tuning))
                .fold(f64::INFINITY, f64::min)
                .ceil()
                .max(1.0) as u64;
            KvGuardError::Capacity(CapacityExhausted {
                role_backends: backends,
                retry_after_secs: retry_after_with_jitter(base_retry_after),
            })
        };
        if let Some(explicit_id) = req.explicit_backend_id {
            if let Some(backend) = enabled.iter().copied().find(|b| b.id == explicit_id) {
                // Swarm review item 7: a pinned backend that is unhealthy
                // (circuit open) cannot serve anyone — fall through to role
                // selection instead of dispatching into a dead backend.
                // At capacity the pin still 429s: an explicit backend
                // header is an operator demand, not a hint.
                if !self.is_healthy(&backend.id) {
                    tracing::warn!(
                        pinned_backend = %backend.id,
                        "pinned backend unhealthy; falling back to role selection"
                    );
                } else {
                    let count = in_flight.get(&backend.id).copied().unwrap_or(0);
                    if backend.at_capacity(count) {
                        return Err(capacity_error(vec![backend.id.clone()]));
                    }
                    let pin_score = pin_score_for(backend);
                    let pin_expected = (req
                        .expected_output_tokens
                        .unwrap_or_else(|| self.config.role_output_cap(&escalation.role)) as u64)
                        .min(backend.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                    return self.finalize_target(
                        backend,
                        &enabled,
                        estimated_tokens,
                        escalation,
                        req.trajectory_id,
                        req.is_anthropic_endpoint,
                        "explicit_backend_header",
                        Some(pin_score),
                        Some(pin_expected),
                        in_flight,
                    );
                }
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
                        // Swarm review item 7: a model-name pin is a soft
                        // demand — when the named backend is unhealthy or
                        // full, fall back to role selection instead of 429ing
                        // while the rest of the fleet is idle.
                        let count = in_flight.get(&backend.id).copied().unwrap_or(0);
                        if self.is_healthy(&backend.id) && !backend.at_capacity(count) {
                            let pin_score = pin_score_for(backend);
                            let pin_expected = (req
                                .expected_output_tokens
                                .unwrap_or_else(|| self.config.role_output_cap(&escalation.role))
                                    as u64)
                                .min(backend.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                            return self.finalize_target(
                                backend,
                                &enabled,
                                estimated_tokens,
                                escalation,
                                req.trajectory_id,
                                req.is_anthropic_endpoint,
                                "exact_model_match",
                                Some(pin_score),
                                Some(pin_expected),
                                in_flight,
                            );
                        }
                        tracing::warn!(
                            pinned_model = requested_model,
                            backend_id = %backend.id,
                            "model-pinned backend unhealthy or at capacity; falling back to role selection"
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
        let mut sticky_preserved_at_tier = false;
        // Why candidates were excluded, so a None result can be attributed:
        // capacity exhaustion (429 + Retry-After is actionable) vs unhealthy
        // (circuit open) or KV-guard no-fit (retrying won't help) — external
        // review: don't mask outages behind a capacity 429.
        let mut capacity_blocked: Vec<String> = Vec::new();
        let mut unhealthy_or_unfit: Vec<String> = Vec::new();

        // fix-escalation-tier-eviction plan: Pass A tries non-prev candidates
        // first; Pass B (allow_prev) re-admits previous_sticky at the same
        // tier when it is the only candidate, instead of skipping the role
        // and downgrading to a lower tier (the 1-for-1 ping-pong root cause).
        let allow_prev_passes: &[bool] = if previous_sticky.is_some() {
            &[false, true]
        } else {
            &[true]
        };
        // Pass structure (external review): the allow_prev passes must be
        // OUTSIDE the role fallback chain — Pass B re-admitting
        // previous_sticky at a role it shares (e.g. a Coder/Agent backend)
        // before higher tiers are tried would defeat escalation to Heavy.
        // A peer-switch turn is the exception: it must leave the failing
        // backend but stay at the SAME role, so its passes run per-role
        // inside the chain.
        if escalation.peer_switch {
        'peer_chain: for role in escalation.role.fallback_order() {
            if escalation.break_sticky_affinity
                && escalation.escalated
                && role.tier_rank() < escalation.role.tier_rank()
            {
                // During upward escalation, try equal/higher tiers before falling back to lower tiers.
                continue;
            }
            let peer_passes: &[bool] = if previous_sticky.is_some() {
                &[false, true]
            } else {
                &[true]
            };
            'peer: for &peer_allow_prev in peer_passes {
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
                        && (peer_allow_prev
                            || previous_sticky
                                .as_ref()
                                .is_none_or(|prev| &backend.id != prev))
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

            // fix-escalation-tier-eviction plan: two-pass primary loop.
            // Pass A (allow_prev=false) escapes the stuck backend within the
            // tier; when that leaves an empty pool, Pass B (allow_prev=true)
            // RE-ADMITS previous_sticky at the same tier instead of letting
            // the loop `continue` and fall through to a lower tier — the old
            // behavior caused the 1-for-1 Heavy<->Flash ping-pong.
            let pool: Vec<&BackendConfig> = if peer_allow_prev {
                candidates
            } else if let Some(prev) = previous_sticky.as_ref() {
                let non_prev: Vec<&BackendConfig> = candidates
                    .iter()
                    .copied()
                    .filter(|b| &b.id != prev)
                    .collect();
                if non_prev.is_empty() {
                    // Pass A left only previous_sticky: skip — Pass B
                    // re-admits it at the same tier.
                    continue 'peer;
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
            // Swarm review item 5: expected output is the client's
            // max_tokens (when sent), else the role cap — and never above
            // this backend's own output limit.
            let cap = |b: &BackendConfig| {
                (req.expected_output_tokens
                    .unwrap_or(self.config.role_output_cap(&escalation.role)) as u64)
                    .min(b.max_output_tokens.unwrap_or(u64::MAX)) as usize
            };
            let selected = *pool
                .iter()
                .min_by(|a, b| {
                    let score_a = self.time_score(req, a, estimated_tokens, cap(a));
                    let score_b = self.time_score(req, b, estimated_tokens, cap(b));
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
                cap(&selected),
            ));
            chosen = Some(selected);
            // fix-escalation-tier-eviction observability: when Pass B kept
            // previous_sticky at the escalated tier (it was the sole
            // tier-compatible candidate), surface it in selection_reason so
            // routing logs show the conversation stayed rather than bounced.
            if !peer_allow_prev {
                // Pass A escape.
            } else if previous_sticky.as_ref() == Some(&selected.id) {
                sticky_preserved_at_tier = true;
            }
            break 'peer_chain;
        }
        }
        } else {
        // Normal escalation: passes hoisted OUTSIDE the role chain, so all
        // tiers are tried with prev-exclusion (Pass A) before any tier
        // re-admits previous_sticky (Pass B).
        'primary: for &peer_allow_prev in allow_prev_passes {
        for role in escalation.role.fallback_order() {
            if escalation.break_sticky_affinity
                && escalation.escalated
                && role.tier_rank() < escalation.role.tier_rank()
            {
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
                        && (peer_allow_prev
                            || previous_sticky
                                .as_ref()
                                .is_none_or(|prev| &backend.id != prev))
                    {
                        if backend.at_capacity(in_flight.get(&backend.id).copied().unwrap_or(0)) {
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
            let pool: Vec<&BackendConfig> = if peer_allow_prev {
                candidates
            } else if let Some(prev) = previous_sticky.as_ref() {
                let non_prev: Vec<&BackendConfig> = candidates
                    .iter()
                    .copied()
                    .filter(|b| &b.id != prev)
                    .collect();
                if non_prev.is_empty() {
                    // Pass A left only previous_sticky: skip — Pass B
                    // re-admits it, but only after higher tiers had their
                    // Pass A shot.
                    continue;
                }
                non_prev
            } else {
                candidates
            };

            let primary_id = &pool[0].id;
            let cap = |b: &BackendConfig| {
                (req.expected_output_tokens
                    .unwrap_or(self.config.role_output_cap(&escalation.role)) as u64)
                    .min(b.max_output_tokens.unwrap_or(u64::MAX)) as usize
            };
            let selected = *pool
                .iter()
                .min_by(|a, b| {
                    let score_a = self.time_score(req, a, estimated_tokens, cap(a));
                    let score_b = self.time_score(req, b, estimated_tokens, cap(b));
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
                cap(&selected),
            ));
            chosen = Some(selected);
            if peer_allow_prev && previous_sticky.as_ref() == Some(&selected.id) {
                sticky_preserved_at_tier = true;
            }
            break 'primary;
        }
        }
        }

        // Relaxed fallback in the plan's priority order (fix-escalation-tier-eviction):
        // Pass A — tier floor (never below the escalated tier), non-prev preferred;
        // Pass B — tier floor, prev allowed (prevents the 1-for-1 ping-pong);
        // Pass C — relaxed tier (tier floor drops), non-prev preferred;
        // Pass D — endpoint-relaxed / any healthy (existing last resort).
        // Capacity-blocked and unhealthy-or-unfit stay tracked so the 429
        // attribution remains correct.
        let tier_floor = escalation.role.tier_rank();
        let chosen = chosen.or_else(|| {
            let allow_prev_passes: [bool; 2] = [false, true];
            // Pass A/B: tier floor, endpoint-compatible, KV-fitting.
            for allow_prev in allow_prev_passes {
                for role in escalation.role.fallback_order() {
                    if role.tier_rank() < tier_floor {
                        continue;
                    }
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
                                && (allow_prev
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
                        .min_by(|a, b| {
                            let cap_a = (req.expected_output_tokens.unwrap_or(
                                self.config.role_output_cap(&escalation.role),
                            ) as u64)
                                .min(a.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                            let cap_b = (req.expected_output_tokens.unwrap_or(
                                self.config.role_output_cap(&escalation.role),
                            ) as u64)
                                .min(b.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                            let sa = self.time_score(req, a, estimated_tokens, cap_a);
                            let sb = self.time_score(req, b, estimated_tokens, cap_b);
                            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                        })
                    {
                        return Some(best);
                    }
                }
            }
            // Pass C: relaxed tier floor. Role priority beats non-prev
            // preference (plan: flip the nesting) — prefer a non-prev
            // sibling within each role, but never skip a higher fallback
            // tier just to avoid previous_sticky (invariant 3). Reached only
            // when NO tier-floor backend is healthy/compatible/under
            // capacity.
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
                    })
                    .collect();
                if candidates.is_empty() {
                    continue;
                }
                let pool: Vec<&BackendConfig> = match previous_sticky.as_ref() {
                    Some(prev) => {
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
                    }
                    None => candidates,
                };
                {
                    if let Some(best) = pool
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            let cap_a = (req.expected_output_tokens.unwrap_or(
                                self.config.role_output_cap(&escalation.role),
                            ) as u64)
                                .min(a.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                            let cap_b = (req.expected_output_tokens.unwrap_or(
                                self.config.role_output_cap(&escalation.role),
                            ) as u64)
                                .min(b.max_output_tokens.unwrap_or(u64::MAX)) as usize;
                            let sa = self.time_score(req, a, estimated_tokens, cap_a);
                            let sb = self.time_score(req, b, estimated_tokens, cap_b);
                            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                        })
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
            let base_retry_after = capacity_blocked
                .iter()
                .filter_map(|id| enabled.iter().find(|b| &b.id == id))
                .map(|b| req.load.wait_seconds(&b.id, &self.tuning))
                .fold(f64::INFINITY, f64::min)
                .ceil()
                .max(1.0) as u64;
            return Err(KvGuardError::Capacity(CapacityExhausted {
                role_backends: capacity_blocked,
                retry_after_secs: retry_after_with_jitter(base_retry_after),
            }));
        };

        let reason = if sticky_preserved_at_tier {
            format!(
                "sticky_preserved:{}",
                escalation.reason
            )
        } else if escalation.escalated {
            format!("fleet_role_escalated:{}", escalation.reason)
        } else if busy_spillover {
            format!("fleet_role:{}:busy_spillover", escalation.role.as_str())
        } else {
            format!("fleet_role:{}", escalation.role.as_str())
        };
        let scored_expected_output = selected_score_seconds.map(|_| {
            scored_expected_output_for(
                req,
                self.config.role_output_cap(&escalation.role),
                backend,
            )
        });

        self.finalize_target(
            backend,
            &enabled,
            estimated_tokens,
            escalation,
            req.trajectory_id,
            req.is_anthropic_endpoint,
            &reason,
            selected_score_seconds,
            scored_expected_output,
            in_flight,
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
        scored_expected_output: Option<usize>,
        in_flight: &HashMap<String, usize>,
    ) -> Result<Option<ResolvedTarget>, KvGuardError> {
        // Swarm review item 8: the KV-guard spill must respect capacity and
        // pick by time score, not land on the first healthy backend with
        // room for the prompt (which could be at its concurrency cap).
        let spill_fits = |b: &BackendConfig| {
            self.is_healthy(&b.id)
                && backend_supports_endpoint(b, is_anthropic_endpoint)
                && backend_fits_prompt(b, estimated_tokens)
                && !b.at_capacity(in_flight.get(&b.id).copied().unwrap_or(0))
        };
        let selected = if backend_fits_prompt(backend, estimated_tokens) {
            backend
        } else if let Some(spillover) = enabled
            .iter()
            .find(|b| spill_fits(b))
            .or_else(|| {
                enabled
                    .iter()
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

        // Read the cached prefix BEFORE set_sticky overwrites the sticky
        // entry with this request's prompt: kv_affinity_bonus returns the
        // PREVIOUS turn's prompt tokens (the prefix the backend already
        // holds). Reading after set_sticky made every sticky request ledger
        // 0 uncached tokens (objective item 1: load must stay visible).
        let cached_prefix_tokens = self.kv_affinity_bonus(trajectory_id, &selected.id);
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
            cached_prefix_tokens,
            expected_output_tokens: scored_expected_output
                .unwrap_or_else(|| self.config.role_output_cap(&role)),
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

/// Objective item 4: flat 1–3 s jitter so a swarm rejected together does
/// not retry in lockstep (a 0–25% relative jitter collapses to 0 for short
/// waits, which is exactly when lockstep hurts).
pub(crate) fn retry_after_with_jitter(base_secs: u64) -> u64 {
    // Cheap per-process jitter without pulling a rand dependency: mix the
    // nanosecond clock into a multiplicative hash.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mixed = nanos.wrapping_mul(0x9E3779B97F4A7C15) >> 32;
    base_secs + 1 + (mixed % 3)
}

/// Expected output tokens used for scoring/ledgering this request: the
/// client's max_tokens (when sent), else `role_cap`, capped by the
/// backend's own output limit (swarm review item 5).
fn scored_expected_output_for(
    req: &RouteRequest<'_>,
    role_cap: usize,
    backend: &BackendConfig,
) -> usize {
    (req.expected_output_tokens.unwrap_or(role_cap) as u64)
        .min(backend.max_output_tokens.unwrap_or(u64::MAX)) as usize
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
