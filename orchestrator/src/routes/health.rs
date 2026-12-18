use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use std::sync::Arc;

use crate::auth::check_auth;
use crate::state::AppState;
use crate::{db, telemetry};

#[tracing::instrument(name = "handler.health")]
pub async fn health() -> axum::Json<Value> {
    axum::Json(serde_json::json!({"status": "ok"}))
}

#[tracing::instrument(name = "handler.health_live")]
pub async fn health_live() -> axum::Json<Value> {
    axum::Json(serde_json::json!({"status": "ok"}))
}

/// Fleet signal freshness: is each decision lane actually receiving data?
/// `/health/ready` says whether services answer; this says whether the
/// lanes behind them have gone quiet (the 12-day shadow gap class).
#[tracing::instrument(name = "handler.health_signals", skip(state))]
pub async fn health_signals(State(state): State<Arc<AppState>>) -> axum::Json<Value> {
    let signals = crate::health_signals::snapshot(state.capture_pool.as_ref()).await;
    let any_stale = signals
        .iter()
        .any(|s| s.get("status").and_then(|v| v.as_str()) != Some("fresh"));
    let overall = if any_stale { "degraded" } else { "ok" };
    axum::Json(serde_json::json!({
        "status": overall,
        "signals": signals,
        "checked_at": chrono::Utc::now().to_rfc3339(),
    }))
}

#[tracing::instrument(name = "handler.health_ready", skip(state))]
pub async fn health_ready(
    State(state): State<Arc<AppState>>,
) -> Result<axum::Json<Value>, (StatusCode, axum::Json<Value>)> {
    let http = state.http.clone();
    let mut healthy = Vec::new();
    let mut unhealthy = Vec::new();

    if db::check_ready(&state.pool).await.is_ok() {
        healthy.push("postgres");
    } else {
        unhealthy.push("postgres");
    }

    if let Some(qdrant_url) = state.qdrant_url.as_deref() {
        let qdrant_started = std::time::Instant::now();
        if http
            .get(format!("{qdrant_url}/collections"))
            .send()
            .await
            .map(|r| {
                let status = r.status();
                telemetry::record_qdrant_request(
                    "health",
                    qdrant_started.elapsed(),
                    &status.as_u16().to_string(),
                );
                status.is_success()
            })
            .unwrap_or(false)
        {
            healthy.push("qdrant");
        } else {
            unhealthy.push("qdrant");
        }
    }

    // Check direct fleet backends when configured, otherwise check LiteLLM.
    let fleet_backends = state.fleet.enabled_backends();
    if !fleet_backends.is_empty() {
        let mut any_fleet_ready = false;
        for backend in &fleet_backends {
            let mut req_builder = http.get(format!("{}/models", backend.trimmed_base_url()));
            if !backend.api_key.is_empty() {
                req_builder = req_builder.bearer_auth(&backend.api_key);
            }
            let ok = req_builder
                .send()
                .await
                .map(|r| r.status().is_success() || r.status() == 401)
                .unwrap_or(false);
            if ok {
                any_fleet_ready = true;
            }
        }
        if any_fleet_ready {
            healthy.push("fleet");
        } else {
            unhealthy.push("fleet");
        }
    } else if let Some(litellm_url) = state.litellm_url.as_deref() {
        if http
            .get(format!("{litellm_url}/models"))
            .send()
            .await
            .map(|r| r.status().is_success() || r.status() == 401)
            .unwrap_or(false)
        {
            healthy.push("litellm");
        } else {
            unhealthy.push("litellm");
        }
    }

    if !unhealthy.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({
                "status": "degraded",
                "healthy": healthy,
                "unhealthy": unhealthy,
            })),
        ));
    }

    Ok(axum::Json(serde_json::json!({
        "status": "ready",
        "services": healthy,
    })))
}

#[tracing::instrument(name = "handler.list_models", skip(state, headers))]
pub async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    if !state.fleet.is_empty() {
        let data: Vec<Value> = state
            .fleet
            .enabled_backends()
            .into_iter()
            .map(|b| {
                serde_json::json!({
                    "id": b.model,
                    "backend_id": b.id,
                    "object": "model",
                    "owned_by": b.kind.as_str(),
                    "served_model": b.model,
                    "aliases": b.aliases,
                    "family": b.effective_family().as_str(),
                    "roles": b.roles,
                    "context_length": b.max_model_len,
                    "max_model_len": b.max_model_len,
                    "supports_anthropic_messages": b.supports_anthropic_messages,
                    "prefix_mode": b.effective_prefix_mode(state.prefix_mode).as_str(),
                    "healthy": state.fleet.is_healthy(&b.id),
                })
            })
            .collect();
        return axum::Json(serde_json::json!({
            "data": data,
            "object": "list"
        }))
        .into_response();
    }

    let Some(litellm_url) = state.litellm_url.as_deref() else {
        return fallback_model_list(&state).into_response();
    };
    let url = format!("{litellm_url}/models");
    let started = std::time::Instant::now();
    match state
        .http
        .get(&url)
        .bearer_auth(&state.litellm_key)
        .send()
        .await
    {
        Ok(r) => {
            let status = r.status();
            telemetry::record_upstream_litellm(
                "models",
                started.elapsed(),
                &status.as_u16().to_string(),
            );
            if !status.is_success() {
                telemetry::record_upstream_litellm_error(
                    "models",
                    telemetry::upstream_error_kind(status),
                );
            }
            match r.json::<Value>().await {
                Ok(v) => (status, axum::Json(v)).into_response(),
                Err(_) => {
                    telemetry::record_upstream_litellm_error("models", "parse");
                    fallback_model_list(&state).into_response()
                }
            }
        }
        Err(e) => {
            telemetry::record_upstream_litellm("models", started.elapsed(), "error");
            telemetry::record_upstream_litellm_error("models", telemetry::reqwest_error_kind(&e));
            fallback_model_list(&state).into_response()
        }
    }
}

fn fallback_model_list(state: &AppState) -> axum::Json<Value> {
    axum::Json(serde_json::json!({
        "data": [{"id": state.default_model, "object": "model", "owned_by": "orchestrator"}],
        "object": "list"
    }))
}
