use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::auth::check_auth;
use crate::state::AppState;
use crate::{db, telemetry};

#[derive(Debug, serde::Deserialize)]
pub struct CacheStatsQuery {
    pub repo: Option<String>,
    pub session_id: Option<String>,
}

#[tracing::instrument(name = "handler.cache_stats", skip(state, headers))]
pub async fn cache_stats(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<CacheStatsQuery>,
) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let vllm = db::get_vllm_cache_stats(
        &state.pool,
        query.repo.as_deref(),
        query.session_id.as_deref(),
    )
    .await
    .unwrap_or_else(|e| {
        tracing::warn!("failed to fetch vLLM cache stats: {e}");
        db::VllmCacheStats::default()
    });
    axum::Json(serde_json::json!({
        "context_cache": state.cache.stats(),
        "vllm_prefix_cache": vllm,
        "filters": {
            "repo": query.repo,
            "session_id": query.session_id,
        }
    }))
    .into_response()
}

#[tracing::instrument(name = "handler.metrics", skip(state, headers))]
pub async fn metrics(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    telemetry::record_pool_gauges(&state.pool);
    telemetry::record_process_metrics();
    (
        telemetry::prometheus_content_type(),
        state.prometheus.render(),
    )
        .into_response()
}

#[derive(Debug, serde::Deserialize)]
pub struct LiveStatusQuery {
    pub repo: Option<String>,
}

#[tracing::instrument(name = "handler.status_live", skip(state, headers))]
pub async fn status_live(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<LiveStatusQuery>,
) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }
    axum::Json(state.live_status.snapshot(query.repo.as_deref())).into_response()
}

#[tracing::instrument(name = "handler.events_stream", skip(state, headers))]
pub async fn events_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<LiveStatusQuery>,
) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let repo_filter = query.repo;
    let initial = state.live_status.snapshot(repo_filter.as_deref());
    let mut rx = state.live_status.subscribe();

    let stream = async_stream::stream! {
        if let Ok(json) = serde_json::to_string(&initial) {
            yield Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(format!(
                "event: snapshot\ndata: {json}\n\n"
            )));
        }
        let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(15));
        keepalive.tick().await;
        loop {
            tokio::select! {
                recv = rx.recv() => {
                    match recv {
                        Ok(event) => {
                            if repo_filter.as_deref().is_some_and(|r| event.repo != r) {
                                continue;
                            }
                            if let Ok(json) = serde_json::to_string(&event) {
                                yield Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(format!(
                                    "event: {}\ndata: {json}\n\n",
                                    event.kind
                                )));
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                            yield Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(format!(
                                ": agentic-os lagged skipped={skipped}\n\n"
                            )));
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = keepalive.tick() => {
                    yield Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(": keepalive\n\n"));
                }
            }
        }
    };

    (
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
            (axum::http::header::CONNECTION, "keep-alive"),
        ],
        axum::body::Body::from_stream(stream),
    )
        .into_response()
}

#[tracing::instrument(name = "handler.metrics_json", skip(state, headers))]
pub async fn metrics_json(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    axum::Json(state.metrics.snapshot()).into_response()
}
