use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::sync::Arc;
use uuid::Uuid;

use crate::auth::check_auth;
use crate::db;
use crate::state::AppState;
use crate::trajectory::retry_brief::{compose_retry_brief, RetryBriefInputs};

#[derive(Debug, Serialize)]
struct RetryBriefResponse {
    trajectory_id: String,
    verdict: String,
    recommended_followup: Option<String>,
    brief_markdown: String,
}

#[tracing::instrument(name = "handler.retry_brief", skip(state, headers))]
pub async fn retry_brief(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(trajectory_id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let trajectory_id = match Uuid::parse_str(&trajectory_id) {
        Ok(id) => id,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "invalid_trajectory_id"})),
            )
                .into_response();
        }
    };

    let Some(capture_pool) = state.capture_pool.as_ref() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({"error": "capture_store_unavailable"})),
        )
            .into_response();
    };

    let verdict =
        match crate::trajectory::verdict_store::latest_verdict(capture_pool, trajectory_id).await {
            Ok(Some(verdict)) => verdict,
            Ok(None) => {
                return (
                    StatusCode::NOT_FOUND,
                    axum::Json(serde_json::json!({"error": "trajectory_verdict_not_found"})),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    axum::Json(serde_json::json!({
                        "error": "failed_to_fetch_trajectory_verdict",
                        "detail": e.to_string(),
                    })),
                )
                    .into_response();
            }
        };

    let original_request = match db::first_user_message_content(&state.pool, trajectory_id).await {
        Ok(Some(content)) => content,
        Ok(None) => String::new(),
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({
                    "error": "failed_to_fetch_original_request",
                    "detail": e.to_string(),
                })),
            )
                .into_response();
        }
    };

    let edit_targets =
        match crate::tool_mediation::edit_targets::all_targets(capture_pool, trajectory_id).await {
            Ok(targets) => targets,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    axum::Json(serde_json::json!({
                        "error": "failed_to_fetch_edit_targets",
                        "detail": e.to_string(),
                    })),
                )
                    .into_response();
            }
        };

    let turns_used = match crate::tool_mediation::turns_used(&state.pool, trajectory_id).await {
        Ok(turns) => turns,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({
                    "error": "failed_to_fetch_turn_count",
                    "detail": e.to_string(),
                })),
            )
                .into_response();
        }
    };

    let brief_markdown = compose_retry_brief(&RetryBriefInputs {
        original_request,
        verdict: verdict.verdict.clone(),
        reasons: verdict.reasons.clone(),
        edit_targets,
        turns_used,
    });

    axum::Json(RetryBriefResponse {
        trajectory_id: trajectory_id.to_string(),
        verdict: verdict.verdict,
        recommended_followup: verdict.recommended_followup,
        brief_markdown,
    })
    .into_response()
}
