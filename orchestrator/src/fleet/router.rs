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

#[derive(Clone, Debug)]
pub struct RouteRequest<'a> {
    pub requested_model: Option<&'a str>,
    /// True when the requested model is the orchestrator's DEFAULT_MODEL
    /// (client omitted `model`) — such requests route by role instead of
    /// pinning to the default model's backend.
    pub is_default_model: Option<bool>,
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
}

#[derive(Clone, Debug)]
pub struct KvGuardError {
    pub backend_id: String,
    pub estimated_prompt_tokens: usize,
    pub max_safe_prompt_tokens: usize,
}

impl std::fmt::Display for KvGuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt (~{} tokens) exceeds safe KV/context guard ({} tokens) on backend '{}'",
            self.estimated_prompt_tokens, self.max_safe_prompt_tokens, self.backend_id
        )
    }
}

#[derive(Clone)]
pub struct FleetRouter {
    config: Arc<FleetConfig>,
    global_prefix_mode: PrefixMode,
    sticky: Arc<RwLock<HashMap<Uuid, StickyRoute>>>,
    circuits: Arc<RwLock<HashMap<String, CircuitState>>>,
}

impl FleetRouter {
    pub fn new(config: FleetConfig, global_prefix_mode: PrefixMode) -> Self {
        let effective_prefix = config.default_prefix_mode.unwrap_or(global_prefix_mode);
        Self {
            config: Arc::new(config),
            global_prefix_mode: effective_prefix,
            sticky: Arc::new(RwLock::new(HashMap::new())),
            circuits: Arc::new(RwLock::new(HashMap::new())),
        }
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
        if let Some(explicit_id) = req.explicit_backend_id {
            if let Some(backend) = enabled.iter().copied().find(|b| b.id == explicit_id) {
                return self.finalize_target(
                    backend,
                    &enabled,
                    estimated_tokens,
                    escalation,
                    req.trajectory_id,
                    req.is_anthropic_endpoint,
                    "explicit_backend_header",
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
                        return self.finalize_target(
                            backend,
                            &enabled,
                            estimated_tokens,
                            escalation,
                            req.trajectory_id,
                            req.is_anthropic_endpoint,
                            "exact_model_match",
                        );
                    }
                }
            }
        }

        // 2. Trajectory-sticky affinity (preserve warm KV cache unless escalation broke affinity).
        // A backend at its in-flight limit would only queue the request behind the current
        // ones, so fall through to role-based selection even though the KV cache stays warm.
        if !escalation.break_sticky_affinity {
            if let Some(trajectory_id) = req.trajectory_id {
                if let Some(sticky_id) = self.get_sticky(trajectory_id) {
                    if let Some(backend) = enabled.iter().copied().find(|b| b.id == sticky_id) {
                        if self.is_healthy(&backend.id)
                            && backend_fits_prompt(backend, estimated_tokens)
                            && backend_supports_endpoint(backend, req.is_anthropic_endpoint)
                            && !backend
                                .at_capacity(in_flight.get(&backend.id).copied().unwrap_or(0))
                        {
                            return self.finalize_target(
                                backend,
                                &enabled,
                                estimated_tokens,
                                escalation,
                                Some(trajectory_id),
                                req.is_anthropic_endpoint,
                                "trajectory_sticky_affinity",
                            );
                        }
                    }
                }
            }
        }

        // 3. Role-based selection with fallback order, preferring healthy backends that fit KV guard
        //    and balancing shared roles across whichever backend has fewer in-flight requests.
        let previous_sticky = if escalation.break_sticky_affinity {
            req.trajectory_id.and_then(|tid| self.get_sticky(tid))
        } else {
            None
        };

        let mut chosen: Option<&BackendConfig> = None;
        let mut busy_spillover = false;
        let mut first_role_candidate: Option<&BackendConfig> = None;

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
                    if first_role_candidate.is_none() {
                        first_role_candidate = Some(backend);
                    }
                    self.is_healthy(&backend.id)
                        && backend_supports_endpoint(backend, req.is_anthropic_endpoint)
                        && backend_fits_prompt(backend, estimated_tokens)
                        && !backend.at_capacity(in_flight.get(&backend.id).copied().unwrap_or(0))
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
            // KV-affinity selection: score by in-flight load minus the
            // reusable-prefix estimate, so a backend holding this
            // trajectory's warm prefix wins a tie or beats a modestly
            // busier cold backend. `min_by_key` returns the first
            // minimum, preserving config order on ties.
            let selected = *pool
                .iter()
                .min_by_key(|b| {
                    let load = in_flight.get(&b.id).copied().unwrap_or(0);
                    let affinity = self.kv_affinity_bonus(req.trajectory_id, &b.id);
                    load.saturating_sub(affinity.min(load.max(1)))
                })
                .expect("non-empty candidate pool");
            busy_spillover = &selected.id != primary_id;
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
            })
            .or_else(|| {
                enabled
                    .iter()
                    .copied()
                    .filter(|b| {
                        self.is_healthy(&b.id)
                            && backend_fits_prompt(b, estimated_tokens)
                            && !b.at_capacity(in_flight.get(&b.id).copied().unwrap_or(0))
                    })
                    .min_by_key(|b| in_flight.get(&b.id).copied().unwrap_or(0))
            })
            .or(first_role_candidate)
            .or_else(|| enabled.first().copied());

        let Some(backend) = chosen else {
            return Ok(None);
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
            return Err(KvGuardError {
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
        }))
    }

    fn get_sticky(&self, trajectory_id: Uuid) -> Option<String> {
        self.get_sticky_route(trajectory_id).map(|r| r.backend_id)
    }

    fn get_sticky_route(&self, trajectory_id: Uuid) -> Option<StickyRoute> {
        // Read lock only: lookups must not serialize on a write lock. The
        // last_used touch is deferred to a separate short write (swarm review
        // finding).
        let sticky = self.sticky.read().ok()?;
        let entry = sticky.get(&trajectory_id)?;
        let route = entry.clone();
        drop(sticky);
        if let Ok(mut sticky) = self.sticky.write() {
            if let Some(entry) = sticky.get_mut(&trajectory_id) {
                entry.last_used = Instant::now();
            }
        }
        Some(route)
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
