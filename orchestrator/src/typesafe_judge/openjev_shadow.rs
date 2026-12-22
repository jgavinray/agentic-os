//! OpenJev shadow lane: parallel System One judgments against a local
//! openjev-server (Jev-compatible `POST /v1/systemone`), logged as
//! `provider='openjev'` alongside the primary TypeSafe Jev judgment without
//! adding latency to foreground requests. The shadow sends the exact same
//! redacted `state` and question set as the primary, so paired judgments are
//! directly comparable in `agentstack_capture`.
//!
//! Shadow calls enqueue into a single-worker FIFO channel so multi-hop bursts
//! are recorded in full; queue backlog wait is captured in
//! `decision_metadata->'orchestrator_queue_wait_ms'` and never counted against
//! the per-call timeout.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use deadpool_postgres::Pool;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::startup::env as startup_env;
use crate::fleet::FleetRole;
use crate::typesafe_judge::decision::{
    decide_post_turn, decide_pre_route, PostTurnDecision, SystemOneResponse,
};
use crate::typesafe_judge::NOUL_YES_THRESHOLD;
use crate::typesafe_judge::questions::{
    post_turn_questions, pre_route_questions, questions_sha256, POST_TURN_QUESTIONS_VERSION,
    PRE_ROUTE_QUESTIONS_VERSION,
};
use crate::typesafe_judge::store::{insert_best_effort, TypeSafeJudgmentRecord};

pub const OPENJEV_PROVIDER: &str = "openjev";
pub const OPENJEV_MODEL_REQUESTED: &str = "openjev";

const DEFAULT_OPENJEV_TIMEOUT_MS: u64 = 30_000;
const MIN_OPENJEV_TIMEOUT_MS: u64 = 500;

#[derive(Clone, Debug)]
pub struct OpenJevShadowConfig {
    pub base_url: String,
    pub timeout_ms: u64,
    pub model: String,
    pub token: String,
}

impl OpenJevShadowConfig {
    pub fn from_env() -> Option<Self> {
        let base_url = startup_env::optional_trimmed_url_env("OPENJEV_SHADOW_URL")?;
        let timeout_ms = startup_env::parsed_env_min(
            "OPENJEV_SHADOW_TIMEOUT_MS",
            DEFAULT_OPENJEV_TIMEOUT_MS,
            MIN_OPENJEV_TIMEOUT_MS,
        );
        let model = startup_env::optional_trimmed_env("OPENJEV_SHADOW_MODEL")
            .unwrap_or_else(|| OPENJEV_MODEL_REQUESTED.to_string());
        let token = startup_env::optional_trimmed_env("OPENJEV_SHADOW_TOKEN").unwrap_or_default();
        Some(Self {
            base_url,
            timeout_ms,
            model,
            token,
        })
    }
}

#[derive(Clone, Copy)]
pub enum ShadowPhase {
    PreRoute,
    PostTurn,
}

impl ShadowPhase {
    fn as_str(self) -> &'static str {
        match self {
            Self::PreRoute => "pre_route",
            Self::PostTurn => "post_turn",
        }
    }

    fn questions(self) -> Value {
        match self {
            Self::PreRoute => pre_route_questions(),
            Self::PostTurn => post_turn_questions(),
        }
    }

    fn version(self) -> &'static str {
        match self {
            Self::PreRoute => PRE_ROUTE_QUESTIONS_VERSION,
            Self::PostTurn => POST_TURN_QUESTIONS_VERSION,
        }
    }

    fn questions_sha256(self) -> String {
        questions_sha256(&self.questions())
    }
}

pub struct ShadowEvalContext {
    pub exchange_id: Uuid,
    pub attempt_id: Option<Uuid>,
    pub trajectory_id: Option<Uuid>,
    pub session_id: Option<String>,
    pub repo: String,
    pub endpoint: String,
    pub state: Value,
}

struct OpenJevCallError {
    http_status: Option<i32>,
    latency_ms: i32,
    request_payload: Value,
    response_payload: Option<Value>,
    message: String,
}

struct QueuedShadowEval {
    pool: Pool,
    phase: ShadowPhase,
    ctx: ShadowEvalContext,
    enqueued_at: Instant,
}

fn attach_queue_wait_ms(record: &mut TypeSafeJudgmentRecord, queue_wait_ms: i64) {
    match &mut record.decision_metadata {
        Some(Value::Object(meta)) => {
            meta.insert("orchestrator_queue_wait_ms".to_string(), json!(queue_wait_ms));
        }
        _ => {
            record.decision_metadata = Some(json!({
                "orchestrator_queue_wait_ms": queue_wait_ms,
            }));
        }
    }
}

fn spawn_worker_with<F, Fut>(
    core: Arc<OpenJevShadowCore>,
    mut rx: mpsc::UnboundedReceiver<QueuedShadowEval>,
    mut on_record: F,
) where
    F: FnMut(Pool, TypeSafeJudgmentRecord) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send,
{
    tokio::spawn(async move {
        while let Some(item) = rx.recv().await {
            let queue_wait_ms = item.enqueued_at.elapsed().as_millis() as i64;
            let mut record = core.evaluate_record(item.phase, item.ctx).await;
            attach_queue_wait_ms(&mut record, queue_wait_ms);
            on_record(item.pool, record).await;
        }
    });
}

struct OpenJevShadowCore {
    config: OpenJevShadowConfig,
    http: reqwest::Client,
}

/// Objective item 5: a pre-route role hint produced by the shadow judge,
/// cached per trajectory. The FIRST turn of a conversation routes with the
/// deterministic role while the background eval runs; later turns read this
/// hint — routing is never blocked on the judge.
#[derive(Clone, Debug)]
pub struct RoleHint {
    pub role: FleetRole,
    pub probability: f64,
    pub task_kind: Option<String>,
    pub created_at: Instant,
}

/// Freshness window for role hints (objective item 5: ignore judgments from
/// an earlier user turn). Env-overridable.
pub fn role_hint_ttl_secs() -> u64 {
    startup_env::parsed_env("JUDGE_ROLE_HINT_TTL_SECS", 600)
}

/// Objective item 5: a role hint steers routing only above this confidence
/// (the decision gate's own margin, so the hint never fires on coin-flip
/// classifications). Env-overridable.
pub fn role_hint_min_prob() -> f64 {
    startup_env::parsed_env("JUDGE_ROLE_HINT_MIN_PROB", 0.55)
}

/// Extract a role hint from a pre-route judgment record (objective item 5):
/// the suggested role + its probability, only when both are present.
fn role_hint_from_record(record: &TypeSafeJudgmentRecord) -> Option<RoleHint> {
    let meta = record.decision_metadata.as_ref()?;
    let role_str = meta.get("suggested_role")?.as_str()?;
    let probability = meta.get("signals")?.get("task_kind_probability")?.as_f64()?;
    let role = FleetRole::parse(role_str)?;
    Some(RoleHint {
        role,
        probability,
        task_kind: meta.get("task_kind").and_then(Value::as_str).map(str::to_string),
        created_at: Instant::now(),
    })
}

/// Map a post-turn judgment onto a simple verdict + reason (objective item
/// 5b): pass / needs_retry / fail, so per-task outcomes are auditable.
pub fn post_turn_verdict(dec: &PostTurnDecision) -> (&'static str, String) {
    let accomplished = dec.request_accomplished.as_deref().unwrap_or("unknown");
    let outcome = dec.turn_outcome.as_deref().unwrap_or("unknown");
    // verification_passed is a noul probability, not a bool — threshold it
    // at NOUL_YES_THRESHOLD before calling it a pass (swarm review).
    let verified = dec
        .verification_passed
        .is_some_and(|p| p >= NOUL_YES_THRESHOLD);
    let mut reason = format!(
        "accomplished={accomplished} outcome={outcome} verified={verified}"
    );
    if dec.flag_unverified_completion {
        return ("needs_retry", format!("unverified completion claim; {reason}"));
    }
    if dec.turn_outcome.as_deref() == Some("intermediate_tool_hop") {
        reason.push_str(" (tool hop — not a final verdict)");
        return ("needs_retry", reason);
    }
    match accomplished {
        // Labels come from the post-turn question criteria
        // (accomplished / partial / not_accomplished), not yes/no.
        "accomplished" if verified => ("pass", reason),
        "accomplished" => ("needs_retry", format!("not verified; {reason}")),
        "partial" => ("needs_retry", format!("partial; {reason}")),
        "not_accomplished" => ("fail", reason),
        _ => ("needs_retry", format!("unjudged; {reason}")),
    }
}

#[derive(Clone)]
pub struct OpenJevShadowClient {
    core: Arc<OpenJevShadowCore>,
    queue_tx: Arc<OnceLock<mpsc::UnboundedSender<QueuedShadowEval>>>,
    /// Role hints per session, written by the shadow worker after each
    /// pre-route eval, read by the handlers at route time (objective item 5).
    /// Keyed by session — begin_trajectory_for_request mints a fresh
    /// trajectory per user turn, so a trajectory key would never survive
    /// turn 1 and single-turn tasks would get zero judge influence.
    role_hints: Arc<std::sync::RwLock<HashMap<String, RoleHint>>>,
}

impl OpenJevShadowClient {
    pub fn new(config: OpenJevShadowConfig, http: reqwest::Client) -> Self {
        Self {
            core: Arc::new(OpenJevShadowCore { config, http }),
            queue_tx: Arc::new(OnceLock::new()),
            role_hints: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Objective item 5: read the cached role hint for a session (None
    /// when the shadow has not judged it yet, it is stale, or the hint is
    /// below the confidence threshold).
    pub fn role_hint(&self, session_key: &str) -> Option<RoleHint> {
        let guard = self.role_hints.read().ok()?;
        let hint = guard.get(session_key)?;
        if hint.created_at.elapsed().as_secs() > role_hint_ttl_secs() {
            return None;
        }
        if hint.probability < role_hint_min_prob() {
            return None;
        }
        Some(hint.clone())
    }

    fn record_role_hint(&self, session_key: String, hint: RoleHint) {
        if let Ok(mut hints) = self.role_hints.write() {
            // Bound the store: drop stale entries when it grows.
            if hints.len() >= 4_096 {
                let ttl = role_hint_ttl_secs();
                hints.retain(|_, h| h.created_at.elapsed().as_secs() <= ttl);
            }
            hints.insert(session_key, hint);
        }
    }

    pub fn base_url(&self) -> &str {
        &self.core.config.base_url
    }

    pub fn spawn_pre_route(&self, pool: Pool, ctx: ShadowEvalContext) {
        self.spawn_phase(pool, ShadowPhase::PreRoute, ctx);
    }

    pub fn spawn_post_turn(&self, pool: Pool, ctx: ShadowEvalContext) {
        self.spawn_phase(pool, ShadowPhase::PostTurn, ctx);
    }

    fn sender(&self) -> &mpsc::UnboundedSender<QueuedShadowEval> {
        self.queue_tx.get_or_init(|| {
            // Unbounded: the shadow never drops an evaluation. The single FIFO
            // worker keeps ordering; bursts queue instead of losing samples.
            let (tx, rx) = mpsc::unbounded_channel();
            let core = Arc::clone(&self.core);
            // Objective item 5: the worker records pre-route role hints so
            // later turns of the same trajectory steer by the judge's
            // classification (first turn routes deterministically).
            let role_hints = Arc::clone(&self.role_hints);
            spawn_worker_with(core, rx, move |pool, record| {
                let role_hints = Arc::clone(&role_hints);
                async move {
                    if record.provider == OPENJEV_PROVIDER
                        && record.phase == ShadowPhase::PreRoute.as_str()
                        && record.error_message.is_none()
                        && record.session_id.is_some()
                    {
                        if let Some(hint) = role_hint_from_record(&record) {
                            if let Some(sid) = record.session_id.clone() {
                                if let Ok(mut hints) = role_hints.write() {
                                    if hints.len() >= 4_096 {
                                        let ttl = role_hint_ttl_secs();
                                        hints.retain(|_, h| h.created_at.elapsed().as_secs() <= ttl);
                                    }
                                    hints.insert(sid, hint);
                                }
                            }
                        }
                    }
                    insert_best_effort(Some(&pool), record).await;
                }
            });
            tx
        })
    }

    fn spawn_phase(&self, pool: Pool, phase: ShadowPhase, ctx: ShadowEvalContext) {
        let item = QueuedShadowEval {
            pool,
            phase,
            ctx,
            enqueued_at: Instant::now(),
        };
        if self.sender().send(item).is_err() {
            tracing::warn!(
                phase = phase.as_str(),
                reason = "queue_closed",
                "openjev shadow queue closed; item not enqueued"
            );
        }
    }

    pub async fn evaluate_record(
        &self,
        phase: ShadowPhase,
        ctx: ShadowEvalContext,
    ) -> TypeSafeJudgmentRecord {
        self.core.evaluate_record(phase, ctx).await
    }
}

impl OpenJevShadowCore {
    async fn call_systemone(
        &self,
        request_payload: &Value,
    ) -> Result<(i32, i32, Value, SystemOneResponse), OpenJevCallError> {
        let url = format!("{}/v1/systemone", self.config.base_url);
        let started = Instant::now();
        let mut call = self
            .http
            .post(&url)
            .timeout(Duration::from_millis(self.config.timeout_ms))
            .json(request_payload);
        if !self.config.token.is_empty() {
            call = call.bearer_auth(&self.config.token);
        }
        let resp = call.send().await.map_err(|e| OpenJevCallError {
            http_status: None,
            latency_ms: started.elapsed().as_millis() as i32,
            request_payload: request_payload.clone(),
            response_payload: None,
            message: format!("openjev request error: {e}"),
        })?;

        let status = resp.status();
        let status_code = status.as_u16() as i32;
        let body_text = resp.text().await.unwrap_or_default();
        let latency_ms = started.elapsed().as_millis() as i32;
        let parsed_json = serde_json::from_str::<Value>(&body_text).ok();

        if !status.is_success() {
            return Err(OpenJevCallError {
                http_status: Some(status_code),
                latency_ms,
                request_payload: request_payload.clone(),
                response_payload: parsed_json,
                message: format!(
                    "openjev HTTP {}: {}",
                    status_code,
                    body_text.chars().take(300).collect::<String>()
                ),
            });
        }

        let raw_val = parsed_json.ok_or_else(|| OpenJevCallError {
            http_status: Some(status_code),
            latency_ms,
            request_payload: request_payload.clone(),
            response_payload: None,
            message: "openjev response was not valid JSON".to_string(),
        })?;

        let typed: SystemOneResponse =
            serde_json::from_value(raw_val.clone()).map_err(|e| OpenJevCallError {
                http_status: Some(status_code),
                latency_ms,
                request_payload: request_payload.clone(),
                response_payload: Some(raw_val.clone()),
                message: format!("openjev response schema mismatch: {e}"),
            })?;

        Ok((status_code, latency_ms, raw_val, typed))
    }

    pub async fn evaluate_record(
        &self,
        phase: ShadowPhase,
        ctx: ShadowEvalContext,
    ) -> TypeSafeJudgmentRecord {
        let request_payload = json!({
            "model": self.config.model,
            "state": ctx.state,
            "questions": phase.questions(),
        });
        match self.call_systemone(&request_payload).await {
            Ok((status, latency_ms, raw_resp, parsed)) => {
                let (decision_taken, decision_metadata) = match phase {
                    ShadowPhase::PreRoute => {
                        let dec = decide_pre_route(&parsed);
                        (
                            dec.decision_taken,
                            json!({
                                "shadow_only": true,
                                "task_kind": dec.task_kind,
                                "task_kind_probability": dec.task_kind_probability,
                                "probabilities": dec.probabilities,
                                "signals": dec.signals,
                                // Objective item 5: the suggested role is the
                                // steering signal — surfaced for the role-hint
                                // store the router reads on later turns.
                                "suggested_role": dec.signals.suggested_role.map(|r| r.as_str().to_string()),
                                "turn_kind": ctx.state.get("turn_kind").and_then(Value::as_str).unwrap_or("fresh_user"),
                            }),
                        )
                    }
                    ShadowPhase::PostTurn => {
                        let dec = decide_post_turn(&parsed);
                        // Objective item 5b: map the judgment onto a simple
                        // verdict with a reason so outcomes are auditable
                        // per task (pass / needs_retry / fail).
                        let (verdict, reason) = post_turn_verdict(&dec);
                        (
                            dec.decision_taken,
                            json!({
                                "turn_outcome": dec.turn_outcome,
                                "verification_passed": dec.verification_passed,
                                "unverified_completion_claim": dec.unverified_completion_claim,
                                "flag_unverified_completion": dec.flag_unverified_completion,
                                "scope_creep": dec.scope_creep,
                                "flag_scope_creep": dec.flag_scope_creep,
                                "request_accomplished": dec.request_accomplished,
                                "request_accomplished_probability": dec.request_accomplished_probability,
                                "verdict": verdict,
                                "verdict_reason": reason,
                            }),
                        )
                    }
                };

                TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: phase.as_str().to_string(),
                    provider: OPENJEV_PROVIDER.to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id,
                    repo: Some(ctx.repo),
                    endpoint: ctx.endpoint,
                    model_requested: self.config.model.clone(),
                    model_resolved: Some(parsed.model),
                    questions_version: phase.version().to_string(),
                    questions_sha256: phase.questions_sha256(),
                    request_payload,
                    response_payload: Some(raw_resp),
                    http_status: Some(status),
                    latency_ms,
                    input_tokens: parsed.usage.as_ref().map(|u| u.input_tokens),
                    output_tokens: parsed.usage.as_ref().map(|u| u.output_tokens),
                    decision_taken,
                    decision_metadata: Some(decision_metadata),
                    error_message: None,
                }
            }
            Err(err) => {
                tracing::warn!(
                    phase = phase.as_str(),
                    exchange_id = %ctx.exchange_id,
                    error = %err.message,
                    "openjev shadow judgment failed"
                );
                TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: phase.as_str().to_string(),
                    provider: OPENJEV_PROVIDER.to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id,
                    repo: Some(ctx.repo),
                    endpoint: ctx.endpoint,
                    model_requested: self.config.model.clone(),
                    model_resolved: None,
                    questions_version: phase.version().to_string(),
                    questions_sha256: phase.questions_sha256(),
                    request_payload: err.request_payload,
                    response_payload: err.response_payload,
                    http_status: err.http_status,
                    latency_ms: err.latency_ms,
                    input_tokens: None,
                    output_tokens: None,
                    decision_taken: "shadow_error".to_string(),
                    decision_metadata: None,
                    error_message: Some(err.message),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::RwLock as StdRwLock;

    use axum::{http::StatusCode, routing::post, Json, Router};
    use tokio::net::TcpListener;

    use super::*;
    use crate::fleet::FleetRole;

    #[tokio::test]
    async fn posts_primary_questions_and_records_openjev_judgment() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_questions = Arc::new(StdRwLock::new(Value::Null));

        let app_calls = Arc::clone(&calls);
        let app_seen = Arc::clone(&seen_questions);
        let app = Router::new()
            .route(
                "/v1/systemone",
                post(
                    move |Json(body): Json<Value>| async move {
                        app_calls.fetch_add(1, Ordering::SeqCst);
                        *app_seen.write().unwrap() = body["questions"].clone();
                        assert_eq!(body["model"], "openjev");
                        assert!(body["state"].is_object());
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "oj-test",
                                "model": "OpenJev-Q4_K_M",
                                "answers": {
                                    "task_kind": {"type": "choice", "choice": "debugging_root_cause",
                                        "confidence": 0.80,
                                        "probabilities": {
                                            "quick_question": 0.05, "code_implementation": 0.10,
                                            "debugging_root_cause": 0.80, "architecture_planning": 0.03,
                                            "code_review_critic": 0.02}},
                                    "high_risk_domain": {"type": "noul", "noul": 0.12},
                                    "user_dissatisfied_or_correcting": {"type": "noul", "noul": 0.86},
                                    "recent_tools_failing_or_unreliable": {"type": "noul", "noul": 0.78},
                                    "assistant_stalled": {"type": "noul", "noul": 0.20},
                                    "reaction_type": {"type": "choice", "choice": "neutral",
                                        "confidence": 0.9,
                                        "probabilities": {"acceptance": 0.02, "factual_correction": 0.02,
                                            "policy_override": 0.01, "dissatisfaction": 0.05, "neutral": 0.90}}
                                },
                                "usage": {"input_tokens": 350, "output_tokens": 0}
                            })),
                        )
                    },
                ),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = OpenJevShadowClient::new(
            OpenJevShadowConfig {
                base_url: format!("http://{addr}"),
                timeout_ms: 2000,
                model: "openjev".to_string(),
                token: String::new(),
            },
            reqwest::Client::new(),
        );

        let record = client
            .evaluate_record(
                ShadowPhase::PreRoute,
                ShadowEvalContext {
                    exchange_id: Uuid::new_v4(),
                    attempt_id: None,
                    trajectory_id: None,
                    session_id: Some("sess".to_string()),
                    repo: "demo".to_string(),
                    endpoint: "/v1/messages".to_string(),
                    state: json!({"latest_user_message": "build is broken"}),
                },
            )
            .await;

        assert_eq!(record.provider, "openjev");
        assert_eq!(record.phase, "pre_route");
        assert_eq!(record.http_status, Some(200));
        assert_eq!(record.model_resolved.as_deref(), Some("OpenJev-Q4_K_M"));
        assert_eq!(record.input_tokens, Some(350));
        assert_eq!(record.questions_version, "pre_route_v2");
        assert_eq!(record.questions_sha256, questions_sha256(&pre_route_questions()));

        let seen = seen_questions.read().unwrap().clone();
        assert_eq!(seen, pre_route_questions());

        let dec = decide_pre_route(&serde_json::from_value::<SystemOneResponse>(
            record.response_payload.clone().unwrap(),
        )
        .unwrap());
        assert_eq!(dec.task_kind.as_deref(), Some("debugging_root_cause"));
        assert_eq!(dec.signals.suggested_role, Some(FleetRole::Agent));
        assert!(dec.signals.user_dissatisfied);
        assert!(dec.signals.tools_failing);
        assert_eq!(dec.decision_taken, "escalate_dissatisfied_with_failing_tools");
        let meta = record.decision_metadata.unwrap();
        assert_eq!(meta["shadow_only"], Value::Bool(true));
        assert_eq!(meta["task_kind"], "debugging_root_cause");
    }

    #[tokio::test]
    async fn records_shadow_error_when_endpoint_is_down() {
        // Bind and immediately drop: nothing listens on this port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let client = OpenJevShadowClient::new(
            OpenJevShadowConfig {
                base_url: format!("http://{addr}"),
                timeout_ms: 500,
                model: "openjev".to_string(),
                token: String::new(),
            },
            reqwest::Client::new(),
        );

        let record = client
            .evaluate_record(
                ShadowPhase::PostTurn,
                ShadowEvalContext {
                    exchange_id: Uuid::new_v4(),
                    attempt_id: None,
                    trajectory_id: None,
                    session_id: None,
                    repo: "demo".to_string(),
                    endpoint: "/v1/messages".to_string(),
                    state: json!({"assistant_response": "done"}),
                },
            )
            .await;

        assert_eq!(record.provider, "openjev");
        assert_eq!(record.decision_taken, "shadow_error");
        assert!(record.error_message.is_some());
        assert_eq!(record.http_status, None);
        assert_eq!(record.questions_version, "post_turn_v3");
    }

    #[test]
    fn shadow_questions_match_the_primary_question_set() {
        // The paired-comparison query joins primary and shadow rows on
        // exchange_id + phase; identical question versions and hashes keep the
        // comparison honest.
        assert_eq!(
            ShadowPhase::PreRoute.questions_sha256(),
            questions_sha256(&pre_route_questions())
        );
        assert_eq!(
            ShadowPhase::PostTurn.questions_sha256(),
            questions_sha256(&post_turn_questions())
        );
        assert_eq!(ShadowPhase::PreRoute.version(), "pre_route_v2");
        assert_eq!(ShadowPhase::PostTurn.version(), "post_turn_v3");
    }
}
