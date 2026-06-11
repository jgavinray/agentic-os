use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::auth::check_auth;
use crate::state::AppState;

#[derive(Debug, serde::Deserialize)]
pub struct LowMarginExportQuery {
    pub limit: Option<i64>,
}

pub(crate) fn low_margin_export_limit(limit: Option<i64>) -> i64 {
    limit.unwrap_or(50).clamp(1, 500)
}

pub(crate) fn render_ndjson(
    rows: &[crate::request_classification_report::LowMarginExportRow],
) -> Result<String, serde_json::Error> {
    let mut out = String::new();
    for row in rows {
        out.push_str(&serde_json::to_string(row)?);
        out.push(char::from(10));
    }
    Ok(out)
}

#[tracing::instrument(
    name = "handler.classification_low_margin_export",
    skip(state, headers)
)]
pub async fn low_margin_export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<LowMarginExportQuery>,
) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let limit = low_margin_export_limit(query.limit);
    let rows = match crate::request_classification_report::low_margin_export_rows(
        &state.pool,
        limit,
    )
    .await
    {
        Ok(rows) => rows,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({
                    "error": "failed_to_export_low_margin_classifications",
                    "detail": e.to_string(),
                })),
            )
                .into_response();
        }
    };

    let body = match render_ndjson(&rows) {
        Ok(body) => body,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({
                    "error": "failed_to_render_low_margin_export",
                    "detail": e.to_string(),
                })),
            )
                .into_response();
        }
    };

    ([(header::CONTENT_TYPE, "application/x-ndjson")], body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_margin_export_limit_defaults_and_clamps() {
        assert_eq!(low_margin_export_limit(None), 50);
        assert_eq!(low_margin_export_limit(Some(0)), 1);
        assert_eq!(low_margin_export_limit(Some(501)), 500);
        assert_eq!(low_margin_export_limit(Some(25)), 25);
    }

    #[test]
    fn render_ndjson_outputs_one_json_object_per_line() {
        let rows = vec![crate::request_classification_report::LowMarginExportRow {
            text: "fix parser.rs".to_string(),
            predicted_intent: "implement".to_string(),
            weight: 78,
            margin: 3,
            runner_up: Some("debug".to_string()),
        }];
        let body = render_ndjson(&rows).unwrap();
        assert!(body.ends_with(char::from(10)));
        let lines: Vec<_> = body.lines().collect();
        assert_eq!(lines.len(), 1);
        let value: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(value["text"], "fix parser.rs");
        assert_eq!(value["predicted_intent"], "implement");
        assert_eq!(value["weight"], 78);
        assert_eq!(value["margin"], 3);
        assert_eq!(value["runner_up"], "debug");
    }
}
