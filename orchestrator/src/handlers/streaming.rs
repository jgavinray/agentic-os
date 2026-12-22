use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::Value;

use crate::handlers_openai_upstream::dispatch_openai_streaming;
use crate::handlers_stream_persistence::{
    persist_stream_completion, persist_stream_loop_event, StreamCompletionPersistence,
    StreamResponseFormat,
};
use crate::live_status::{
    format_openai_loop_abort_chunks, format_openai_reasoning_status_chunk,
    format_sse_comment_heartbeat, openai_sse_chunk_has_model_token, openai_sse_chunk_is_done,
    ActiveRequestGuard, StreamFeedbackMeta, AGENTIC_STATUS_PREFIX,
};
use crate::loop_guard::{StreamLoopAnomaly, StreamLoopWatchdog};
use crate::proxy_support::UpstreamEndpoint;
use crate::sse::extract_token_usage_from_sse;
use crate::state::AppState;
use crate::telemetry;

pub(crate) use crate::handlers_anthropic_streaming::handle_streaming_anthropic;

#[allow(clippy::too_many_arguments)]
async fn finalize_openai_stream_completion(
    state: &AppState,
    session_id: Option<&str>,
    repo: &str,
    trajectory: Option<crate::trajectory::TrajectoryContext>,
    request_event_id: Option<uuid::Uuid>,
    correlation_id: Option<uuid::Uuid>,
    watchdog: &StreamLoopWatchdog,
    stream_meta: &StreamFeedbackMeta,
    stream_metrics: &mut telemetry::StreamTracker,
    stream_finalizer: &crate::litellm::LiteLlmCallFinalizer,
    first_token_at: Option<std::time::Instant>,
    live_guard: &mut ActiveRequestGuard,
    data: &[u8],
) -> Option<StreamLoopAnomaly> {
    let raw = String::from_utf8_lossy(data);
    let counters = crate::litellm::provider_counters_from_sse(&raw);
    let stop_reason = crate::sse::optional_stop_reason_from_sse(&raw);
    let mut done_finalizer = stream_finalizer.clone();
    done_finalizer.attempt_mut().first_token_at = first_token_at;
    done_finalizer.attempt_mut().completed_at = Some(std::time::Instant::now());

    if watchdog.is_empty_length_truncation(stop_reason.as_deref()) {
        let reason = stop_reason.as_deref().unwrap_or("length");
        let anomaly = StreamLoopAnomaly {
            kind: "empty_length_truncation".to_string(),
            backend_id: stream_meta.backend_id.clone(),
            model: stream_meta.model.clone(),
            reason: reason.to_string(),
            signature: "empty_length_truncation".to_string(),
            detail: format!(
                "stream ended with stop_reason={reason} and 0 content/tool_call tokens after {} reasoning chars",
                watchdog.reasoning_chars()
            ),
            reasoning_chars: watchdog.reasoning_chars(),
            content_chars: watchdog.content_chars(),
        };
        tracing::warn!(
            backend_id = %anomaly.backend_id,
            model = %anomaly.model,
            reason = %anomaly.reason,
            reasoning_chars = anomaly.reasoning_chars,
            "detected empty length-truncated stream; recording loop escalation signal"
        );
        persist_stream_loop_event(
            state,
            session_id,
            repo,
            trajectory,
            request_event_id,
            correlation_id,
            &anomaly,
        )
        .await;
        stream_metrics.fail("empty_length_truncation");
        done_finalizer
            .finalize(
                crate::litellm::TerminalStatus::Cancelled,
                Some("empty_length_truncation"),
                Some(&anomaly.detail),
                counters,
            )
            .await;
        live_guard.fail_ref(Some("empty_length_truncation".to_string()));
        Some(anomaly)
    } else {
        stream_metrics.finish();
        done_finalizer
            .finalize(crate::litellm::TerminalStatus::Success, None, None, counters)
            .await;
        // Learn decode speed: generated tokens over generation time
        // (first token to completion). Feeds time-based routing scores.
        if let Some(first_at) = first_token_at {
            let gen_ms = first_at.elapsed().as_millis() as u64;
            let usage = crate::sse::extract_token_usage_from_sse(&raw);
            state.live_status.learn_decode_rate(
                &stream_meta.backend_id,
                usage.generated_tokens as usize,
                gen_ms,
            );
        }
        live_guard.complete_ref(Some("ok".to_string()));
        None
    }
}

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
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<(Vec<u8>, Option<StreamLoopAnomaly>)>();
    let accumulated = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let acc_clone = accumulated.clone();
    let mut stream_finalizer = finalizer;
    let observation_attempt = stream_finalizer.attempt().clone();
    let heartbeat_interval_ms = state.stream_heartbeat_interval_ms;
    let stream_meta = feedback_meta.clone();
    let stream_state = state.clone();
    let stream_session_id = session_id.clone();
    let stream_repo = repo.clone();
    let stream_trajectory = trajectory;
    let stream_request_event_id = request_event_id;
    let stream_correlation_id = correlation_id;

    let tapped = async_stream::stream! {
        tokio::pin!(bytes_stream);
        let mut stream_metrics = telemetry::StreamTracker::new("chat_completions", started);
        let mut watchdog = StreamLoopWatchdog::new();
        let mut tx_opt = Some(done_tx);
        let mut first_seen = false;
        // Running text-token count for the streaming decode drain (objective
        // item 3).
        let mut decode_tokens_seen = 0usize;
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
                            // Objective item 3: drain decode tokens from the
                            // queue ledger as they stream.
                            decode_tokens_seen += crate::live_status::openai_sse_chunk_text_tokens(&b);
                            live_guard.drain_decode_progress(decode_tokens_seen);
                            if let Some(detection) = watchdog.ingest_openai_sse_chunk(&b) {
                                finalized = true;
                                let anomaly = StreamLoopAnomaly {
                                    kind: "degenerate_loop".to_string(),
                                    backend_id: stream_meta.backend_id.clone(),
                                    model: stream_meta.model.clone(),
                                    reason: detection.reason.clone(),
                                    signature: detection.signature.clone(),
                                    detail: detection.detail.clone(),
                                    reasoning_chars: watchdog.reasoning_chars(),
                                    content_chars: watchdog.content_chars(),
                                };
                                tracing::warn!(
                                    backend_id = %anomaly.backend_id,
                                    model = %anomaly.model,
                                    reason = %anomaly.reason,
                                    signature = %anomaly.signature,
                                    detail = %anomaly.detail,
                                    "aborting stream on degenerate repetition loop"
                                );
                                persist_stream_loop_event(
                                    &stream_state,
                                    stream_session_id.as_deref(),
                                    &stream_repo,
                                    stream_trajectory,
                                    stream_request_event_id,
                                    stream_correlation_id,
                                    &anomaly,
                                )
                                .await;
                                stream_metrics.fail("degenerate_loop");
                                let data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
                                let raw = String::from_utf8_lossy(&data);
                                let counters = crate::litellm::provider_counters_from_sse(&raw);
                                let mut abort_finalizer = stream_finalizer.clone();
                                abort_finalizer.attempt_mut().first_token_at = first_token_at;
                                abort_finalizer.attempt_mut().completed_at = Some(std::time::Instant::now());
                                abort_finalizer
                                    .finalize(
                                        crate::litellm::TerminalStatus::Cancelled,
                                        Some("degenerate_loop"),
                                        Some(&anomaly.detail),
                                        counters,
                                    )
                                    .await;
                                live_guard.fail_ref(Some(format!("degenerate_loop:{}", anomaly.reason)));
                                if let Some(tx) = tx_opt.take() {
                                    let _ = tx.send((data, Some(anomaly.clone())));
                                }
                                let notice = format!(
                                    "\n\n{AGENTIC_STATUS_PREFIX} aborted degenerate {} loop on {} ({}); next turn will escalate off this backend.\n",
                                    detection.channel, stream_meta.backend_id, detection.reason
                                );
                                if stream_meta.emit_reasoning_status {
                                    yield Ok::<Bytes, std::io::Error>(format_openai_reasoning_status_chunk(
                                        &stream_meta.model,
                                        &format!(
                                            "{AGENTIC_STATUS_PREFIX} aborted degenerate {} loop on {} ({})\n",
                                            detection.channel, stream_meta.backend_id, detection.reason
                                        ),
                                    ));
                                }
                                yield Ok::<Bytes, std::io::Error>(format_openai_loop_abort_chunks(
                                    &stream_meta.model,
                                    &notice,
                                ));
                                break;
                            }
                            let saw_done = openai_sse_chunk_is_done(&b);
                            if saw_done && !finalized {
                                // Finalize BEFORE yielding `[DONE]` because clients like `omp`
                                // close the HTTP stream immediately upon receiving `[DONE]`,
                                // dropping this generator before any post-yield code can run.
                                finalized = true;
                                let data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
                                let anomaly = finalize_openai_stream_completion(
                                    &stream_state,
                                    stream_session_id.as_deref(),
                                    &stream_repo,
                                    stream_trajectory,
                                    stream_request_event_id,
                                    stream_correlation_id,
                                    &watchdog,
                                    &stream_meta,
                                    &mut stream_metrics,
                                    &stream_finalizer,
                                    first_token_at,
                                    &mut live_guard,
                                    &data,
                                )
                                .await;
                                if let Some(tx) = tx_opt.take() {
                                    let _ = tx.send((data, anomaly));
                                }
                                yield Ok::<Bytes, std::io::Error>(b);
                                break;
                            }
                            yield Ok::<Bytes, std::io::Error>(b);
                        }
                        Some(Err(e)) => {
                            if !finalized {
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
                            &stream_meta.prefill_progress_line(elapsed_secs, live_guard.prefill_rate()),
                        ));
                    }
                }
            }
        }
        if !finalized {
            let data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
            let anomaly = finalize_openai_stream_completion(
                &stream_state,
                stream_session_id.as_deref(),
                &stream_repo,
                stream_trajectory,
                stream_request_event_id,
                stream_correlation_id,
                &watchdog,
                &stream_meta,
                &mut stream_metrics,
                &stream_finalizer,
                first_token_at,
                &mut live_guard,
                &data,
            )
            .await;
            if let Some(tx) = tx_opt.take() {
                let _ = tx.send((data, anomaly));
            }
        }
    };

    let state_bg = state.clone();
    tokio::spawn(async move {
        if let Ok((raw_bytes, loop_anomaly)) = done_rx.await {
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
                loop_anomaly,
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
