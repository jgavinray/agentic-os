pub mod decision;
pub mod openjev_shadow;
pub mod questions;
pub mod state_builder;
pub mod store;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use deadpool_postgres::Pool;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::fleet::TrajectorySignals;
use crate::startup::env as startup_env;

pub use decision::{
    decide_post_turn, decide_pre_route, decide_trajectory_review, noul_prob,
    JudgeEscalationSignals, PostTurnDecision, PreRouteDecision, SystemOneAnswer,
    SystemOneResponse, SystemOneUsage, TrajectoryReviewDecision,
};
pub use openjev_shadow::{
    OpenJevShadowClient, OpenJevShadowConfig, RoleHint, ShadowEvalContext,
};
pub use questions::CHOICE_MIN_PROBABILITY;
pub use questions::NOUL_YES_THRESHOLD;
pub use questions::{
    post_turn_questions, pre_route_questions, questions_sha256, tool_result_questions,
    trajectory_review_questions, POST_TURN_QUESTIONS_VERSION, PRE_ROUTE_QUESTIONS_VERSION,
    TOOL_RESULT_QUESTIONS_VERSION, TRAJECTORY_REVIEW_QUESTIONS_VERSION,
};
pub use state_builder::{
    build_post_turn_state, build_pre_route_state, build_trajectory_review_state,
    extract_reasoning_tail_from_sse, extract_reasoning_tail_from_value,
    extract_recent_tool_outputs, redact_secrets, should_invoke_pre_route,
};
pub use store::{init, insert_best_effort, TypeSafeJudgmentRecord};

const DEFAULT_BASE_URL: &str = "https://api.typesafe.ai";
const DEFAULT_MODEL: &str = "jev-latest";
const DEFAULT_PRE_ROUTE_TIMEOUT_MS: u64 = 800;
const MIN_PRE_ROUTE_TIMEOUT_MS: u64 = 100;
const DEFAULT_POST_TURN_TIMEOUT_MS: u64 = 4000;

#[derive(Clone, Debug)]
pub struct TypeSafeConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub pre_route_timeout_ms: u64,
    pub post_turn_timeout_ms: u64,
    pub pre_route_enabled: bool,
    pub post_turn_enabled: bool,
    pub pre_route_shadow_only: bool,
    pub repo_allowlist: HashSet<String>,
    pub openjev_shadow: Option<OpenJevShadowConfig>,
}

impl TypeSafeConfig {
    pub fn from_env() -> Option<Self> {
        // Swarm review (Jev, lean): the local OpenJev shadow judge must be
        // buildable WITHOUT a TypeSafe API key — on lean defaults the
        // shadow URL is set but the key is empty, and bailing here left
        // OpenJev entirely dark. With no key the judge runs shadow-only:
        // it spawns OpenJev evaluations in the background and never calls
        // the TypeSafe API.
        let api_key = startup_env::optional_trimmed_env("TYPESAFE_API_KEY").unwrap_or_default();
        let openjev_shadow = OpenJevShadowConfig::from_env();
        if api_key.is_empty() && openjev_shadow.is_none() {
            return None;
        }
        let base_url = startup_env::optional_trimmed_url_env("TYPESAFE_BASE_URL")
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        let model = startup_env::optional_trimmed_env("TYPESAFE_MODEL")
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let pre_route_timeout_ms = startup_env::parsed_env_min(
            "TYPESAFE_TIMEOUT_MS",
            DEFAULT_PRE_ROUTE_TIMEOUT_MS,
            MIN_PRE_ROUTE_TIMEOUT_MS,
        );
        let post_turn_timeout_ms = DEFAULT_POST_TURN_TIMEOUT_MS.max(pre_route_timeout_ms);
        let pre_route_enabled = startup_env::bool_env("TYPESAFE_PRE_ROUTE_ENABLED", true);
        let post_turn_enabled = startup_env::bool_env("TYPESAFE_POST_TURN_ENABLED", true);
        let pre_route_shadow_only = startup_env::bool_env("TYPESAFE_PRE_ROUTE_SHADOW_ONLY", false);
        let repo_allowlist = startup_env::comma_list_env("TYPESAFE_REPO_ALLOWLIST");
        Some(Self {
            api_key,
            base_url,
            model,
            pre_route_timeout_ms,
            post_turn_timeout_ms,
            pre_route_enabled,
            post_turn_enabled,
            pre_route_shadow_only,
            repo_allowlist,
            openjev_shadow,
        })
    }
}

pub struct PreRouteContext<'a> {
    pub exchange_id: Uuid,
    pub session_id: Option<&'a str>,
    pub trajectory_id: Option<Uuid>,
    pub repo: &'a str,
    pub task: &'a str,
    pub endpoint: &'a str,
    pub payload: &'a Value,
    pub user_content: &'a str,
    pub is_anthropic: bool,
}

/// Background per-tool-result evaluation context. `tool_outputs` is the
/// recent-window extraction; the newest entry is the result under judgment.
pub struct ToolResultContext<'a> {
    pub exchange_id: Uuid,
    pub attempt_id: Option<Uuid>,
    pub session_id: Option<&'a str>,
    pub trajectory_id: Option<Uuid>,
    pub repo: &'a str,
    pub endpoint: &'a str,
    pub user_content: &'a str,
    pub assistant_content: &'a str,
    pub tool_outputs: &'a [String],
}

/// Decision from the tool-result questions: does the newest result resolve
/// the intent, is it actionable, does it suggest the path is wrong.
#[derive(Clone, Debug, Default)]
pub struct ToolResultDecision {
    pub resolved_intent: Option<f64>,
    pub actionable: Option<f64>,
    pub suggests_wrong_path: Option<f64>,
    pub decision_taken: String,
}

pub struct PostTurnContext<'a> {
    pub exchange_id: Uuid,
    pub attempt_id: Option<Uuid>,
    pub session_id: Option<&'a str>,
    pub trajectory_id: Option<Uuid>,
    pub repo: &'a str,
    pub endpoint: &'a str,
    pub user_content: &'a str,
    pub assistant_content: &'a str,
    pub reasoning_tail: &'a str,
    pub tool_outputs: &'a [String],
    pub stop_reason: Option<&'a str>,
    pub backend_id: &'a str,
    pub model: &'a str,
    pub escalated: bool,
}

/// Inputs for the whole-trajectory review (L2.1).
pub struct TrajectoryReviewContext {
    pub trajectory_id: Uuid,
    pub session_id: Option<String>,
    pub repo: String,
    pub original_request: String,
    pub user_messages: Vec<String>,
    pub assistant_responses: Vec<String>,
    pub tool_outputs: Vec<String>,
    pub total_tool_calls: i64,
    pub total_validations: i64,
    pub models_used: Vec<String>,
    pub files_touched: Vec<String>,
}

#[derive(Clone)]
pub struct TypeSafeJudge {
    config: TypeSafeConfig,
    http: reqwest::Client,
    pre_route_questions: Value,
    pre_route_sha256: String,
    post_turn_questions: Value,
    post_turn_sha256: String,
    tool_result_questions: Value,
    tool_result_sha256: String,
    openjev_shadow: Option<OpenJevShadowClient>,
}

impl TypeSafeJudge {
    pub fn new(config: TypeSafeConfig) -> Result<Self, anyhow::Error> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(500))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()?;
        let pre_q = pre_route_questions();
        let pre_sha = questions_sha256(&pre_q);
        let post_q = post_turn_questions();
        let post_sha = questions_sha256(&post_q);
        let tool_q = tool_result_questions();
        let tool_sha = questions_sha256(&tool_q);
        let openjev_shadow = config
            .openjev_shadow
            .clone()
            .map(|cfg| OpenJevShadowClient::new(cfg, http.clone()));
        Ok(Self {
            config,
            http,
            pre_route_questions: pre_q,
            pre_route_sha256: pre_sha,
            post_turn_questions: post_q,
            post_turn_sha256: post_sha,
            tool_result_questions: tool_q,
            tool_result_sha256: tool_sha,
            openjev_shadow,
        })
    }

    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Objective item 5: cached pre-route role hint for a session, from
    /// the OpenJev shadow worker (None when unjudged, stale, or below the
    /// confidence threshold). Never blocks: it is a map read. Keyed by
    /// session because fresh user turns mint fresh trajectory ids.
    pub fn role_hint(&self, session_key: &str) -> Option<crate::typesafe_judge::RoleHint> {
        self.openjev_shadow
            .as_ref()
            .and_then(|shadow| shadow.role_hint(session_key))
    }

    pub fn openjev_shadow_url(&self) -> Option<&str> {
        self.openjev_shadow.as_ref().map(OpenJevShadowClient::base_url)
    }

    pub fn repo_allowed(&self, repo: &str) -> bool {
        self.config.repo_allowlist.is_empty() || self.config.repo_allowlist.contains(repo)
    }

    pub fn pre_route_shadow_only(&self) -> bool {
        self.config.pre_route_shadow_only
    }

    pub fn should_run_pre_route(
        &self,
        repo: &str,
        payload: &Value,
        is_anthropic: bool,
        signals: &TrajectorySignals,
    ) -> bool {
        self.config.pre_route_enabled
            && self.repo_allowed(repo)
            && should_invoke_pre_route(payload, is_anthropic, signals)
    }

    pub fn post_turn_enabled(&self, repo: &str) -> bool {
        self.config.post_turn_enabled && self.repo_allowed(repo)
    }

    pub async fn evaluate_pre_route(
        &self,
        capture_pool: Option<&Pool>,
        ctx: PreRouteContext<'_>,
    ) -> Result<PreRouteDecision, anyhow::Error> {
        let state = build_pre_route_state(
            ctx.payload,
            ctx.is_anthropic,
            ctx.user_content,
            ctx.repo,
            ctx.task,
        );
        if let (Some(shadow), Some(pool)) = (&self.openjev_shadow, capture_pool) {
            shadow.spawn_pre_route(
                pool.clone(),
                ShadowEvalContext {
                    exchange_id: ctx.exchange_id,
                    attempt_id: None,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: ctx.repo.to_string(),
                    endpoint: ctx.endpoint.to_string(),
                    state: state.clone(),
                },
            );
        }
        // Lean mode (swarm review, Jev): no TypeSafe API key — the judge is
        // shadow-only. The OpenJev eval above is already spawned in the
        // background; return a no-op decision without calling the API so
        // routing is never blocked.
        if self.config.api_key.is_empty() {
            return Ok(PreRouteDecision {
                signals: JudgeEscalationSignals::default(),
                decision_taken: "openjev_shadow_only".to_string(),
                task_kind: None,
                task_kind_probability: None,
                reaction_type: None,
                reaction_probability: None,
                probabilities: Value::Null,
            });
        }
        let request_payload = json!({
            "model": self.config.model,
            "state": state,
            "questions": self.pre_route_questions,
        });
        let call = self
            .call_systemone(
                &request_payload,
                Duration::from_millis(self.config.pre_route_timeout_ms),
            )
            .await;

        match call {
            Ok((status, latency_ms, raw_resp, parsed)) => {
                let decision = decide_pre_route(&parsed);
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "pre_route".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: None,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: Some(parsed.model.clone()),
                    questions_version: PRE_ROUTE_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.pre_route_sha256.clone(),
                    request_payload,
                    response_payload: Some(raw_resp),
                    http_status: Some(status),
                    latency_ms,
                    input_tokens: parsed.usage.as_ref().map(|u| u.input_tokens),
                    output_tokens: parsed.usage.as_ref().map(|u| u.output_tokens),
                    decision_taken: decision.decision_taken.clone(),
                    decision_metadata: Some(json!({
                        "shadow_only": self.config.pre_route_shadow_only,
                        "task_kind": decision.task_kind,
                        "task_kind_probability": decision.task_kind_probability,
                        "reaction_type": decision.reaction_type,
                        "reaction_probability": decision.reaction_probability,
                        "probabilities": decision.probabilities,
                        "signals": decision.signals,
                        "turn_kind": state.get("turn_kind").and_then(Value::as_str).unwrap_or("fresh_user"),
                    })),
                    error_message: None,
                };
                insert_best_effort(capture_pool, record).await;
                Ok(decision)
            }
            Err(err) => {
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "pre_route".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: None,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: None,
                    questions_version: PRE_ROUTE_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.pre_route_sha256.clone(),
                    request_payload,
                    response_payload: err.response_payload,
                    http_status: err.http_status,
                    latency_ms: err.latency_ms,
                    input_tokens: None,
                    output_tokens: None,
                    decision_taken: "fallback_on_error".to_string(),
                    decision_metadata: None,
                    error_message: Some(err.message.clone()),
                };
                insert_best_effort(capture_pool, record).await;
                Err(anyhow::anyhow!(err.message))
            }
        }
    }

    pub async fn evaluate_post_turn(
        &self,
        capture_pool: Option<&Pool>,
        ctx: PostTurnContext<'_>,
    ) -> Result<PostTurnDecision, anyhow::Error> {
        let state = build_post_turn_state(
            ctx.user_content,
            ctx.assistant_content,
            ctx.reasoning_tail,
            ctx.tool_outputs,
            ctx.stop_reason,
            ctx.backend_id,
            ctx.model,
            ctx.escalated,
        );
        if let (Some(shadow), Some(pool)) = (&self.openjev_shadow, capture_pool) {
            shadow.spawn_post_turn(
                pool.clone(),
                ShadowEvalContext {
                    exchange_id: ctx.exchange_id,
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: ctx.repo.to_string(),
                    endpoint: ctx.endpoint.to_string(),
                    state: state.clone(),
                },
            );
        }
        // Lean mode (swarm review, Jev): shadow-only — OpenJev eval is
        // spawned above; no TypeSafe API call, routing never blocked.
        if self.config.api_key.is_empty() {
            return Ok(PostTurnDecision {
                turn_outcome: None,
                verification_passed: None,
                unverified_completion_claim: None,
                flag_unverified_completion: false,
                scope_creep: None,
                flag_scope_creep: false,
                request_accomplished: None,
                request_accomplished_probability: None,
                decision_taken: "openjev_shadow_only".to_string(),
            });
        }
        let request_payload = json!({
            "model": self.config.model,
            "state": state,
            "questions": self.post_turn_questions,
        });
        let call = self
            .call_systemone(
                &request_payload,
                Duration::from_millis(self.config.post_turn_timeout_ms),
            )
            .await;

        match call {
            Ok((status, latency_ms, raw_resp, parsed)) => {
                let decision = decide_post_turn(&parsed);
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "post_turn".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: Some(parsed.model.clone()),
                    questions_version: POST_TURN_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.post_turn_sha256.clone(),
                    request_payload,
                    response_payload: Some(raw_resp),
                    http_status: Some(status),
                    latency_ms,
                    input_tokens: parsed.usage.as_ref().map(|u| u.input_tokens),
                    output_tokens: parsed.usage.as_ref().map(|u| u.output_tokens),
                    decision_taken: decision.decision_taken.clone(),
                    decision_metadata: Some(json!({
                        "turn_outcome": decision.turn_outcome,
                        "verification_passed": decision.verification_passed,
                        "unverified_completion_claim": decision.unverified_completion_claim,
                        "flag_unverified_completion": decision.flag_unverified_completion,
                        "scope_creep": decision.scope_creep,
                        "flag_scope_creep": decision.flag_scope_creep,
                        "request_accomplished": decision.request_accomplished,
                        "request_accomplished_probability": decision.request_accomplished_probability,
                    })),
                    error_message: None,
                };
                insert_best_effort(capture_pool, record).await;
                Ok(decision)
            }
            Err(err) => {
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "post_turn".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: None,
                    questions_version: POST_TURN_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.post_turn_sha256.clone(),
                    request_payload,
                    response_payload: err.response_payload,
                    http_status: err.http_status,
                    latency_ms: err.latency_ms,
                    input_tokens: None,
                    output_tokens: None,
                    decision_taken: "fallback_on_error".to_string(),
                    decision_metadata: None,
                    error_message: Some(err.message.clone()),
                };
                insert_best_effort(capture_pool, record).await;
                Err(anyhow::anyhow!(err.message))
            }
        }
    }

    /// Whole-trajectory review (L2.1 / arXiv L3): one independent-context
    /// judgment per completed trajectory. The reviewer sees the original
    /// request, bounded work evidence, and final status — never the per-turn
    /// judge's verdicts. One critic to start (arXiv: one critic ≈ four).
    pub async fn evaluate_trajectory_review(
        &self,
        capture_pool: Option<&Pool>,
        ctx: TrajectoryReviewContext,
    ) -> Result<TrajectoryReviewDecision, anyhow::Error> {
        let state = build_trajectory_review_state(
            &ctx.original_request,
            &ctx.user_messages,
            &ctx.assistant_responses,
            &ctx.tool_outputs,
            ctx.total_tool_calls,
            ctx.total_validations,
            &ctx.models_used,
            &ctx.files_touched,
        );
        let request_payload = json!({
            "model": self.config.model,
            "state": state,
            "questions": trajectory_review_questions(),
        });
        let call = self
            .call_systemone(
                &request_payload,
                Duration::from_millis(self.config.post_turn_timeout_ms),
            )
            .await;

        match call {
            Ok((status, latency_ms, raw_resp, parsed)) => {
                let decision = decide_trajectory_review(&parsed);
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "trajectory_review".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: None,
                    attempt_id: None,
                    trajectory_id: Some(ctx.trajectory_id),
                    session_id: ctx.session_id.clone(),
                    repo: Some(ctx.repo.clone()),
                    endpoint: "trajectory_review".to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: Some(parsed.model.clone()),
                    questions_version: TRAJECTORY_REVIEW_QUESTIONS_VERSION.to_string(),
                    questions_sha256: questions_sha256(&trajectory_review_questions()),
                    request_payload: request_payload.clone(),
                    response_payload: Some(raw_resp),
                    http_status: Some(status),
                    latency_ms: latency_ms,
                    input_tokens: parsed.usage.as_ref().map(|u| u.input_tokens),
                    output_tokens: parsed.usage.as_ref().map(|u| u.output_tokens),
                    decision_taken: decision.decision_taken.clone(),
                    decision_metadata: Some(json!({
                        "task_accomplished": decision.task_accomplished,
                        "evidence_quality": decision.evidence_quality,
                        "review_confidence": decision.review_confidence,
                    })),
                    error_message: None,
                };
                insert_best_effort(capture_pool, record).await;
                Ok(decision)
            }
            Err(err) => {
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "trajectory_review".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: None,
                    attempt_id: None,
                    trajectory_id: Some(ctx.trajectory_id),
                    session_id: ctx.session_id.clone(),
                    repo: Some(ctx.repo.clone()),
                    endpoint: "trajectory_review".to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: None,
                    questions_version: TRAJECTORY_REVIEW_QUESTIONS_VERSION.to_string(),
                    questions_sha256: questions_sha256(&trajectory_review_questions()),
                    request_payload: request_payload,
                    response_payload: None,
                    http_status: None,
                    latency_ms: 0,
                    input_tokens: None,
                    output_tokens: None,
                    decision_taken: "fallback_on_error".to_string(),
                    decision_metadata: None,
                    error_message: Some(err.message.clone()),
                };
                insert_best_effort(capture_pool, record).await;
                Err(anyhow::anyhow!(err.message))
            }
        }
    }

    /// Background tool-result judgment. Runs only when the turn's history
    /// carries fresh tool outputs; persists a `tool_result` phase record
    /// whose decision feeds trajectory signals on the next request.
    pub async fn evaluate_tool_result(
        &self,
        capture_pool: Option<&Pool>,
        ctx: ToolResultContext<'_>,
    ) -> Result<ToolResultDecision, anyhow::Error> {
        if ctx.tool_outputs.is_empty() {
            return Ok(ToolResultDecision::default());
        }
        let state = build_post_turn_state(
            ctx.user_content,
            ctx.assistant_content,
            "",
            ctx.tool_outputs,
            None,
            "unknown",
            "unknown",
            false,
        );
        let request_payload = json!({
            "model": self.config.model,
            "state": state,
            "questions": self.tool_result_questions,
        });
        let call = self
            .call_systemone(
                &request_payload,
                Duration::from_millis(self.config.post_turn_timeout_ms),
            )
            .await;
        match call {
            Ok((status, latency_ms, raw_resp, parsed)) => {
                let p_resolved = noul_prob(&parsed, "result_resolved_intent");
                let p_actionable = noul_prob(&parsed, "result_actionable");
                let p_wrong = noul_prob(&parsed, "result_suggests_wrong_path");
                let resolved = p_resolved.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
                let wrong = p_wrong.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
                let decision_taken = if wrong {
                    "tool_result_suggests_wrong_path"
                } else if resolved {
                    "tool_result_resolved"
                } else {
                    "tool_result_unresolved"
                }
                .to_string();
                let decision = ToolResultDecision {
                    resolved_intent: p_resolved,
                    actionable: p_actionable,
                    suggests_wrong_path: p_wrong,
                    decision_taken: decision_taken.clone(),
                };
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "tool_result".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: Some(parsed.model.clone()),
                    questions_version: TOOL_RESULT_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.tool_result_sha256.clone(),
                    request_payload,
                    response_payload: Some(raw_resp),
                    http_status: Some(status),
                    latency_ms,
                    input_tokens: parsed.usage.as_ref().map(|u| u.input_tokens),
                    output_tokens: parsed.usage.as_ref().map(|u| u.output_tokens),
                    decision_taken,
                    decision_metadata: Some(json!({
                        "result_resolved_intent": decision.resolved_intent,
                        "result_actionable": decision.actionable,
                        "result_suggests_wrong_path": decision.suggests_wrong_path,
                    })),
                    error_message: None,
                };
                insert_best_effort(capture_pool, record).await;
                Ok(decision)
            }
            Err(err) => {
                let record = TypeSafeJudgmentRecord {
                    judgment_id: Uuid::new_v4(),
                    phase: "tool_result".to_string(),
                    provider: "typesafe".to_string(),
                    exchange_id: Some(ctx.exchange_id),
                    attempt_id: ctx.attempt_id,
                    trajectory_id: ctx.trajectory_id,
                    session_id: ctx.session_id.map(str::to_string),
                    repo: Some(ctx.repo.to_string()),
                    endpoint: ctx.endpoint.to_string(),
                    model_requested: self.config.model.clone(),
                    model_resolved: None,
                    questions_version: TOOL_RESULT_QUESTIONS_VERSION.to_string(),
                    questions_sha256: self.tool_result_sha256.clone(),
                    request_payload,
                    response_payload: err.response_payload,
                    http_status: err.http_status,
                    latency_ms: err.latency_ms,
                    input_tokens: None,
                    output_tokens: None,
                    decision_taken: "fallback_on_error".to_string(),
                    decision_metadata: None,
                    error_message: Some(err.message.clone()),
                };
                insert_best_effort(capture_pool, record).await;
                Err(anyhow::anyhow!(err.message))
            }
        }
    }

    async fn call_systemone(
        &self,
        request_payload: &Value,
        timeout: Duration,
    ) -> Result<(i32, i32, Value, SystemOneResponse), SystemOneCallError> {
        let url = format!("{}/v1/systemone", self.config.base_url);
        let started = Instant::now();
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.config.api_key)
            .timeout(timeout)
            .json(request_payload)
            .send()
            .await
            .map_err(|e| SystemOneCallError {
                http_status: None,
                latency_ms: started.elapsed().as_millis() as i32,
                response_payload: None,
                message: format!("request error: {e}"),
            })?;

        let status = resp.status();
        let status_code = status.as_u16() as i32;
        let body_text = resp.text().await.unwrap_or_default();
        let latency_ms = started.elapsed().as_millis() as i32;
        let parsed_json = serde_json::from_str::<Value>(&body_text).ok();

        if !status.is_success() {
            return Err(SystemOneCallError {
                http_status: Some(status_code),
                latency_ms,
                response_payload: parsed_json,
                message: format!(
                    "typesafe HTTP {}: {}",
                    status_code,
                    body_text.chars().take(300).collect::<String>()
                ),
            });
        }

        let raw_val = parsed_json.ok_or_else(|| SystemOneCallError {
            http_status: Some(status_code),
            latency_ms,
            response_payload: None,
            message: "typesafe response was not valid JSON".to_string(),
        })?;

        let typed: SystemOneResponse =
            serde_json::from_value(raw_val.clone()).map_err(|e| SystemOneCallError {
                http_status: Some(status_code),
                latency_ms,
                response_payload: Some(raw_val.clone()),
                message: format!("typesafe response schema mismatch: {e}"),
            })?;

        Ok((status_code, latency_ms, raw_val, typed))
    }
}

struct SystemOneCallError {
    http_status: Option<i32>,
    latency_ms: i32,
    response_payload: Option<Value>,
    message: String,
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::post,
        Json, Router,
    };
    use tokio::net::TcpListener;

    use super::*;
    use crate::fleet::FleetRole;

    #[test]
    fn redact_secrets_strips_bearer_keys_and_assignments() {
        let input = "Authorization: Bearer supersecret_bearer_token_12345\nsk-agent-clean-002_longkey123 api_key=\"ts_abcdef12345678\"";
        let redacted = redact_secrets(input);
        assert!(!redacted.contains("supersecret_bearer_token_12345"));
        assert!(!redacted.contains("sk-agent-clean-002"));
        assert!(!redacted.contains("ts_abcdef12345678"));
        assert!(redacted.contains("Bearer [REDACTED]"));
        assert!(redacted.contains("api_key=[REDACTED]"));
    }

    #[test]
    fn pre_route_trigger_gates_rapid_healthy_tool_hops_and_fires_on_user_errors_or_6th_hop() {
        let clean_signals = TrajectorySignals::default();

        // Trailing real user message triggers.
        let user_turn = json!({
            "messages": [{"role": "user", "content": "So this is done and now working?"}]
        });
        assert!(should_invoke_pre_route(&user_turn, false, &clean_signals));

        // Healthy rapid tool hop (1st tool output) does NOT trigger.
        let hop1 = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1, false, &clean_signals));

        // Trailing synthetic <system-reminder> wrapper on a non-6th hop does NOT trigger.
        let hop1_reminder = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"},
                {"role": "user", "content": "<system-reminder>continue</system-reminder>"}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1_reminder, false, &clean_signals));

        // The wrapper gate also covers session-naming, composer-prediction,
        // recap, and handoff payloads: none of them are user turns.
        let hop1_recap = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"},
                {"role": "user", "content": "<recap>User stepped away; returning.</recap>"}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1_recap, false, &clean_signals));

        let hop1_title = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"},
                {"role": "user", "content": "<title-request>Name this session.</title-request>"}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1_title, false, &clean_signals));

        let hop1_prediction = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"},
                {"role": "user", "content": "<composer-prediction>Predict the user's next message.</composer-prediction>"}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1_prediction, false, &clean_signals));

        let hop1_handoff = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "content": "fn main() {}"},
                {"role": "user", "content": "Context replaced. The handoff below is your own working memory."}
            ]
        });
        assert!(!should_invoke_pre_route(&hop1_handoff, false, &clean_signals));

        // Any tool error in TrajectorySignals DOES trigger.
        let err_signals = TrajectorySignals {
            consecutive_tool_errors: 1,
            ..Default::default()
        };
        assert!(should_invoke_pre_route(&hop1, false, &err_signals));

        // Every 6th assistant tool turn since real user message DOES trigger.
        let mut msgs = vec![json!({"role": "user", "content": "fix bug"})];
        for i in 0..6 {
            msgs.push(json!({"role": "assistant", "tool_calls": [{"id": i.to_string(), "function": {"name": "bash", "arguments": "{}"}}]}));
            msgs.push(json!({"role": "tool", "content": "ok"}));
        }
        let hop6 = json!({"messages": msgs});
        assert!(should_invoke_pre_route(&hop6, false, &clean_signals));
    }

    #[test]
    fn tool_result_decision_maps_probabilities() {
        let resp: SystemOneResponse = serde_json::from_value(json!({
            "model": "jev-1.14.0",
            "answers": {
                "result_resolved_intent": {"type": "noul", "noul": 0.25},
                "result_actionable": {"type": "noul", "noul": 0.60},
                "result_suggests_wrong_path": {"type": "noul", "noul": 0.85}
            },
            "usage": {"input_tokens": 180, "output_tokens": 9}
        }))
        .unwrap();
        let p_resolved = noul_prob(&resp, "result_resolved_intent");
        let p_wrong = noul_prob(&resp, "result_suggests_wrong_path");
        assert_eq!(p_resolved, Some(0.25));
        assert_eq!(p_wrong, Some(0.85));
        // Threshold semantics shared with the pre-route truth table.
        let resolved = p_resolved.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
        let wrong = p_wrong.is_some_and(|p| p >= NOUL_YES_THRESHOLD);
        assert!(!resolved);
        assert!(wrong);
    }

    #[test]
    fn cascade_draft_low_margin_emits_role_and_probability() {
        // task_kind confidence 0.42 is below CHOICE_MIN_PROBABILITY (0.55):
        // the cascade still emits the best-guess role plus the probability,
        // and marks the decision cascade_draft_low_margin.
        let resp: SystemOneResponse = serde_json::from_value(json!({
            "model": "jev-1.14.0",
            "answers": {
                "task_kind": {
                    "type": "choice",
                    "choice": "code_implementation",
                    "confidence": 0.42,
                    "probabilities": {
                        "quick_question": 0.20,
                        "code_implementation": 0.42,
                        "debugging_root_cause": 0.38,
                        "architecture_planning": 0.0,
                        "code_review_critic": 0.0
                    }
                },
                "high_risk_domain": {"type": "noul", "noul": 0.05},
                "user_dissatisfied_or_correcting": {"type": "noul", "noul": 0.10},
                "recent_tools_failing_or_unreliable": {"type": "noul", "noul": 0.08},
                "assistant_stalled": {"type": "noul", "noul": 0.05}
            },
            "usage": {"input_tokens": 220, "output_tokens": 12}
        }))
        .unwrap();

        let dec = decide_pre_route(&resp);
        assert_eq!(dec.signals.suggested_role, Some(FleetRole::Coder));
        assert_eq!(dec.signals.task_kind_probability, Some(0.42));
        assert_eq!(dec.decision_taken, "cascade_draft_low_margin");
    }

    use crate::fleet::{evaluate_escalation, ReasoningEffort};
    #[test]
    fn cascade_skips_effort_bump_when_other_signals_escalate() {
        // Low-margin classification WITH high_risk_domain: the risk floor owns
        // the decision; the cascade must not double-bump effort on top.
        let mut signals = TrajectorySignals::default();
        signals.merge_judge_signals(JudgeEscalationSignals {
            suggested_role: Some(FleetRole::Coder),
            high_risk_domain: true,
            user_dissatisfied: false,
            tools_failing: false,
            assistant_stalled: false,
            unverified_completion_claim: false,
            task_kind_probability: Some(0.40),
            summary: None,
        });
        let dec = evaluate_escalation(
            FleetRole::Coder,
            ReasoningEffort::Medium,
            &signals,
            &[],
        );
        assert!(dec.escalated);
        assert!(dec.reason.contains("typesafe_high_risk_domain"));
        assert!(!dec.reason.contains("cascade_draft_low_margin"));
        assert_eq!(dec.effort, ReasoningEffort::High);
    }

    #[test]
    fn cascade_bumps_effort_on_clean_low_margin() {
        // Low-margin classification with no other signals: one effort bump,
        // trajectory stays on the cheap draft tier.
        let mut signals = TrajectorySignals::default();
        signals.merge_judge_signals(JudgeEscalationSignals {
            suggested_role: Some(FleetRole::Coder),
            high_risk_domain: false,
            user_dissatisfied: false,
            tools_failing: false,
            assistant_stalled: false,
            unverified_completion_claim: false,
            task_kind_probability: Some(0.40),
            summary: None,
        });
        let dec = evaluate_escalation(
            FleetRole::Coder,
            ReasoningEffort::Low,
            &signals,
            &[],
        );
        assert_eq!(dec.role, FleetRole::Coder);
        assert_eq!(dec.effort, ReasoningEffort::Medium);
        assert!(dec.reason.contains("cascade_draft_low_margin"));
    }

    #[test]
    fn truth_table_handles_calibrated_probabilities_and_thresholds() {
        let resp: SystemOneResponse = serde_json::from_value(json!({
            "model": "jev-1.14.0",
            "answers": {
                "task_kind": {
                    "type": "choice",
                    "choice": "debugging_root_cause",
                    "confidence": 0.85,
                    "probabilities": {
                        "quick_question": 0.05,
                        "code_implementation": 0.10,
                        "debugging_root_cause": 0.80,
                        "architecture_planning": 0.03,
                        "code_review_critic": 0.02
                    }
                },
                "high_risk_domain": {"type": "noul", "noul": 0.12},
                "user_dissatisfied_or_correcting": {"type": "noul", "noul": 0.88},
                "recent_tools_failing_or_unreliable": {"type": "noul", "noul": 0.75},
                "assistant_stalled": {"type": "noul", "noul": 0.25}
            },
            "usage": {"input_tokens": 220, "output_tokens": 12}
        }))
        .unwrap();

        let dec = decide_pre_route(&resp);
        assert_eq!(dec.signals.suggested_role, Some(FleetRole::Agent));
        assert!(!dec.signals.high_risk_domain);
        assert!(dec.signals.user_dissatisfied);
        assert!(dec.signals.tools_failing);
        assert!(!dec.signals.assistant_stalled);
        assert_eq!(
            dec.decision_taken,
            "escalate_dissatisfied_with_failing_tools"
        );
    }

    #[tokio::test]
    async fn client_posts_openapi_shape_with_bearer_and_fails_open_on_error() {
        #[derive(Clone, Default)]
        struct Seen {
            auth: Arc<Mutex<Option<String>>>,
            body: Arc<Mutex<Option<Value>>>,
            fail_next: Arc<Mutex<bool>>,
        }

        let seen = Seen::default();
        let app = Router::new()
            .route(
                "/v1/systemone",
                post(
                    |State(seen): State<Seen>, headers: HeaderMap, Json(body): Json<Value>| async move {
                        *seen.auth.lock().unwrap() = headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        *seen.body.lock().unwrap() = Some(body);
                        if *seen.fail_next.lock().unwrap() {
                            return (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(json!({"detail": "boom"})),
                            );
                        }
                        (
                            StatusCode::OK,
                            Json(json!({
                                "model": "jev-1.14.0",
                                "answers": {
                                    "task_kind": {
                                        "type": "choice",
                                        "choice": "code_implementation",
                                        "confidence": 0.9,
                                        "probabilities": {"code_implementation": 0.9, "quick_question": 0.1}
                                    },
                                    "high_risk_domain": {"type": "noul", "noul": 0.05},
                                    "user_dissatisfied_or_correcting": {"type": "noul", "noul": 0.10},
                                    "recent_tools_failing_or_unreliable": {"type": "noul", "noul": 0.05},
                                    "assistant_stalled": {"type": "noul", "noul": 0.02}
                                },
                                "usage": {"input_tokens": 111, "output_tokens": 9}
                            })),
                        )
                    },
                ),
            )
            .with_state(seen.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let judge = TypeSafeJudge::new(TypeSafeConfig {
            api_key: "ts_test_secret_123456".to_string(),
            base_url: format!("http://{addr}"),
            model: "jev-latest".to_string(),
            pre_route_timeout_ms: 500,
            post_turn_timeout_ms: 500,
            pre_route_enabled: true,
            post_turn_enabled: true,
            pre_route_shadow_only: false,
            repo_allowlist: HashSet::new(),
            openjev_shadow: None,
        })
        .unwrap();

        let payload = json!({
            "messages": [{"role": "user", "content": "implement search using Bearer abcdefghijklmnop"}]
        });
        let dec = judge
            .evaluate_pre_route(
                None,
                PreRouteContext {
                    exchange_id: Uuid::new_v4(),
                    session_id: Some("sess-1"),
                    trajectory_id: None,
                    repo: "demo",
                    task: "engineering",
                    endpoint: "chat/completions",
                    payload: &payload,
                    user_content: "implement search using Bearer abcdefghijklmnop",
                    is_anthropic: false,
                },
            )
            .await
            .expect("mock call should succeed");

        assert_eq!(dec.signals.suggested_role, Some(FleetRole::Coder));
        assert_eq!(
            seen.auth.lock().unwrap().as_deref(),
            Some("Bearer ts_test_secret_123456")
        );
        let sent_body = seen.body.lock().unwrap().clone().unwrap();
        assert_eq!(sent_body["model"], "jev-latest");
        assert!(!sent_body.to_string().contains("abcdefghijklmnop"));
        assert!(sent_body["questions"]["task_kind"]["criteria"].is_object());

        // Error path surfaces Err cleanly instead of treating error as "no".
        *seen.fail_next.lock().unwrap() = true;
        let err = judge
            .evaluate_pre_route(
                None,
                PreRouteContext {
                    exchange_id: Uuid::new_v4(),
                    session_id: None,
                    trajectory_id: None,
                    repo: "demo",
                    task: "engineering",
                    endpoint: "chat/completions",
                    payload: &payload,
                    user_content: "continue",
                    is_anthropic: false,
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("500"));
    }
}
