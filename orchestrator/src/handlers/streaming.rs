use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::Value;

use crate::handlers_openai_upstream::dispatch_openai_streaming;
use crate::handlers_stream_persistence::{
    persist_stream_completion, StreamCompletionPersistence, StreamResponseFormat,
};
use crate::live_status::{
    format_openai_reasoning_status_chunk, format_sse_comment_heartbeat,
    openai_sse_chunk_has_model_token, openai_sse_chunk_is_done, ActiveRequestGuard,
    StreamFeedbackMeta,
};
use crate::proxy_support::UpstreamEndpoint;
use crate::sse::extract_token_usage_from_sse;
use crate::state::AppState;
use crate::telemetry;

pub(crate) use crate::handlers_anthropic_streaming::handle_streaming_anthropic;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_streaming(
    state: &AppState,
    endpoint: &UpstreamEndpoint,
    req: Value,
    repo: String,
    task: String,
    requested_model: String,
    namespace: String,
    correlation_id: Option<uuid::Uuid>,
    request_metadata: Option<Value>,
    session_id: Option<String>,
    trajectory: Option<crate::trajectory::TrajectoryContext>,
    request_event_id: Option<uuid::Uuid>,
    context_pack_id: Option<uuid::Uuid>,
    user_content: String,
    finalizer: crate::litellm::LiteLlmCallFinalizer,
    vllm_cache_before: Option<(String, crate::vllm_metrics::VllmCacheSnapshot)>,
    capture: crate::client_capture::RawHttpCapture,
    feedback_meta: StreamFeedbackMeta,
    mut live_guard: ActiveRequestGuard,
) -> Response {
    let dispatch = match dispatch_openai_streaming(state, endpoint, req, finalizer).await {
        Ok(dispatch) => dispatch,
        Err(response) => {
            live_guard.fail(Some("upstream_dispatch_error".to_string()));
            return response;
        }
    };
    let upstream = dispatch.response;
    let finalizer = dispatch.finalizer;
    let started = dispatch.started;

    let bytes_stream = upstream.bytes_stream();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<Vec<u8>>();
    let accumulated = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let acc_clone = accumulated.clone();
    let mut stream_finalizer = finalizer;
    let observation_attempt = stream_finalizer.attempt().clone();
    let heartbeat_interval_ms = state.stream_heartbeat_interval_ms;
    let stream_meta = feedback_meta.clone();

    let tapped = async_stream::stream! {
        tokio::pin!(bytes_stream);
        let mut stream_metrics = telemetry::StreamTracker::new("chat_completions", started);
        let mut tx_opt = Some(done_tx);
        let mut first_seen = false;
        let mut first_token_at = None;
        let mut finalized = false;
        let mut last_visible_progress_at = std::time::Instant::now();
        let visible_progress_interval = std::time::Duration::from_secs(10);
        let mut heartbeat = tokio::time::interval(std::time::Duration::from_millis(heartbeat_interval_ms));
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume the immediate first tick so the first heartbeat fires after one interval.
        heartbeat.tick().await;

        // Emit immediate routing status into `delta.reasoning_content` for `omp`, `pi`,
        // and `crush` so the TUI thinking drawer lights up right away while upstream prefills.
        yield Ok::<Bytes, std::io::Error>(format_sse_comment_heartbeat(
            "prefill",
            &stream_meta.backend_id,
            started.elapsed().as_millis() as u64,
        ));
        if stream_meta.emit_reasoning_status {
            yield Ok::<Bytes, std::io::Error>(format_openai_reasoning_status_chunk(
                &stream_meta.model,
                &stream_meta.status_line(),
            ));
        }

        loop {
            tokio::select! {
                next_chunk = bytes_stream.next() => {
                    match next_chunk {
                        Some(Ok(b)) => {
                            if !first_seen && openai_sse_chunk_has_model_token(&b) {
                                first_seen = true;
                                first_token_at = Some(std::time::Instant::now());
                                stream_finalizer.attempt_mut().first_token_at = first_token_at;
                                stream_metrics.first_token();
                                live_guard.mark_first_token();
                            }
                            if let Ok(mut g) = acc_clone.lock() { g.extend_from_slice(&b); }
                            let saw_done = openai_sse_chunk_is_done(&b);
                            if saw_done && !finalized {
                                // Finalize BEFORE yielding `[DONE]` because clients like `omp`
                                // close the HTTP stream immediately upon receiving `[DONE]`,
                                // dropping this generator before any post-yield code can run.
                                finalized = true;
                                stream_metrics.finish();
                                let data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
                                let raw = String::from_utf8_lossy(&data);
                                let counters = crate::litellm::provider_counters_from_sse(&raw);
                                let mut done_finalizer = stream_finalizer.clone();
                                done_finalizer.attempt_mut().first_token_at = first_token_at;
                                done_finalizer.attempt_mut().completed_at = Some(std::time::Instant::now());
                                done_finalizer
                                    .finalize(crate::litellm::TerminalStatus::Success, None, None, counters)
                                    .await;
                                live_guard.complete_ref(Some("ok".to_string()));
                                if let Some(tx) = tx_opt.take() {
                                    let _ = tx.send(data);
                                }
                                yield Ok::<Bytes, std::io::Error>(b);
                                break;
                            }
                            yield Ok::<Bytes, std::io::Error>(b);
                        }
                        Some(Err(e)) => {
                            if !finalized {
                                finalized = true;
                                stream_metrics.fail("upstream_error");
                                stream_finalizer
                                    .finalize(
                                        crate::litellm::TerminalStatus::StreamError,
                                        Some("upstream_error"),
                                        Some(&e.to_string()),
                                        crate::litellm::ProviderCacheCounters::default(),
                                    )
                                    .await;
                                live_guard.fail(Some(e.to_string()));
                            }
                            yield Err(std::io::Error::other(e));
                            return;
                        }
                        None => break,
                    }
                }
                _ = heartbeat.tick() => {
                    let phase = if first_seen { "streaming" } else { "prefill" };
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    live_guard.mark_prefill_heartbeat(phase, elapsed_ms);
                    yield Ok::<Bytes, std::io::Error>(format_sse_comment_heartbeat(
                        phase,
                        &stream_meta.backend_id,
                        elapsed_ms,
                    ));
                    if !first_seen
                        && stream_meta.emit_reasoning_status
                        && last_visible_progress_at.elapsed() >= visible_progress_interval
                    {
                        last_visible_progress_at = std::time::Instant::now();
                        let elapsed_secs = (elapsed_ms / 1000).max(1);
                        yield Ok::<Bytes, std::io::Error>(format_openai_reasoning_status_chunk(
                            &stream_meta.model,
                            &stream_meta.prefill_progress_line(elapsed_secs),
                        ));
                    }
                }
            }
        }
        if !finalized {
            stream_metrics.finish();
            let data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
            let raw = String::from_utf8_lossy(&data);
            let counters = crate::litellm::provider_counters_from_sse(&raw);
            let mut done_finalizer = stream_finalizer.clone();
            done_finalizer.attempt_mut().first_token_at = first_token_at;
            done_finalizer.attempt_mut().completed_at = Some(std::time::Instant::now());
            done_finalizer
                .finalize(crate::litellm::TerminalStatus::Success, None, None, counters)
                .await;
            live_guard.complete(Some("ok".to_string()));
            if let Some(tx) = tx_opt.take() {
                let _ = tx.send(data);
            }
        }
    };

    let state_bg = state.clone();
    tokio::spawn(async move {
        if let Ok(raw_bytes) = done_rx.await {
            let raw = String::from_utf8_lossy(&raw_bytes);
            let usage = extract_token_usage_from_sse(&raw);
            let provider_cache = crate::litellm::provider_counters_from_sse(&raw);
            crate::vllm_metrics::record_cache_observation(
                &state_bg,
                vllm_cache_before,
                session_id.as_deref(),
                &namespace,
                &repo,
                &task,
                &observation_attempt,
                &usage,
                provider_cache,
            )
            .await;
            persist_stream_completion(StreamCompletionPersistence {
                state: state_bg,
                raw_bytes,
                capture,
                response_format: StreamResponseFormat::ChatCompletions,
                requested_model,
                namespace,
                repo,
                task,
                user_content,
                correlation_id,
                request_metadata,
                session_id,
                trajectory,
                request_event_id,
                context_pack_id,
                started,
            })
            .await;
        }
    });

    let mut response = (
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
            (axum::http::header::CONNECTION, "keep-alive"),
        ],
        axum::body::Body::from_stream(tapped),
    )
        .into_response();
    feedback_meta.apply_headers(response.headers_mut());
    response
}
