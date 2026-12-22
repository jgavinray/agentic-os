use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::Value;

use crate::handlers_anthropic_upstream::dispatch_anthropic_streaming_with_retry;
use crate::handlers_stream_persistence::{
    persist_stream_completion, persist_stream_loop_event, StreamCompletionPersistence,
    StreamResponseFormat,
};
use crate::live_status::{
    anthropic_sse_chunk_has_model_token, anthropic_sse_chunk_is_done,
    anthropic_sse_chunk_text_tokens,
    format_anthropic_loop_abort_frames, format_anthropic_ping_heartbeat, ActiveRequestGuard,
    AnthropicStreamRewriter, StreamFeedbackMeta, AGENTIC_STATUS_PREFIX,
};
use crate::loop_guard::{StreamLoopAnomaly, StreamLoopWatchdog};
use crate::proxy_support::UpstreamEndpoint;
use crate::sse::{extract_token_usage_from_anthropic_sse, optional_stop_reason_from_sse};
use crate::state::AppState;
use crate::telemetry;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_streaming_anthropic(
    state: &AppState,
    endpoint: &UpstreamEndpoint,
    req: Value,
    user_content: String,
    repo: String,
    task: String,
    model: String,
    namespace: String,
    correlation_id: Option<uuid::Uuid>,
    request_metadata: Option<Value>,
    session_id: Option<String>,
    trajectory: Option<crate::trajectory::TrajectoryContext>,
    request_event_id: Option<uuid::Uuid>,
    context_pack_id: Option<uuid::Uuid>,
    mut finalizer: crate::litellm::LiteLlmCallFinalizer,
    vllm_cache_before: Option<(String, crate::vllm_metrics::VllmCacheSnapshot)>,
    capture: crate::client_capture::RawHttpCapture,
    feedback_meta: StreamFeedbackMeta,
    mut live_guard: ActiveRequestGuard,
) -> Response {
    let started = finalizer.attempt_mut().started_at;
    let dispatch = match dispatch_anthropic_streaming_with_retry(
        state,
        endpoint,
        req,
        finalizer,
        request_event_id,
        trajectory,
        context_pack_id,
        &namespace,
        &repo,
        &task,
        &model,
    )
    .await
    {
        Ok(dispatch) => dispatch,
        Err(response) => {
            live_guard.fail(Some("upstream_dispatch_error".to_string()));
            return response;
        }
    };
    let upstream = dispatch.response;
    let finalizer = dispatch.finalizer;

    let bytes_stream = upstream.bytes_stream();
    let (done_tx, done_rx) =
        tokio::sync::oneshot::channel::<(Vec<u8>, Option<StreamLoopAnomaly>)>();
    let accumulated = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let acc_clone = accumulated.clone();
    let mut stream_finalizer = finalizer;
    let observation_attempt = stream_finalizer.attempt().clone();
    let cache_state = state.clone();
    let cache_session_id = session_id.clone();
    let cache_namespace = namespace.clone();
    let cache_repo = repo.clone();
    let cache_task = task.clone();
    let stream_trajectory = trajectory;
    let stream_request_event_id = request_event_id;
    let stream_correlation_id = correlation_id;
    let heartbeat_interval_ms = state.stream_heartbeat_interval_ms;
    let stream_meta = feedback_meta.clone();

    let tapped = async_stream::stream! {
        tokio::pin!(bytes_stream);
        let mut stream_metrics = telemetry::StreamTracker::new("messages", started);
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
        heartbeat.tick().await;
        let mut rewriter = stream_meta
            .emit_reasoning_status
            .then(AnthropicStreamRewriter::new);

        // Emit immediate routing feedback into Claude Code / Anthropic clients:
        // when `emit_reasoning_status` is enabled, open a valid `thinking` block at
        // index 0 immediately so the UI shows routing status while upstream prefills.
        if let Some(rw) = rewriter.as_mut() {
            yield Ok::<Bytes, std::io::Error>(rw.emit_preamble(&stream_meta));
        }
        yield Ok::<Bytes, std::io::Error>(format_anthropic_ping_heartbeat(
            "prefill",
            &stream_meta.backend_id,
            started.elapsed().as_millis() as u64,
        ));

        loop {
            tokio::select! {
                next_chunk = bytes_stream.next() => {
                    match next_chunk {
                        Some(Ok(b)) => {
                            if !first_seen && anthropic_sse_chunk_has_model_token(&b) {
                                first_seen = true;
                                first_token_at = Some(std::time::Instant::now());
                                stream_finalizer.attempt_mut().first_token_at = first_token_at;
                                stream_metrics.first_token();
                                live_guard.mark_first_token();
                            }
                            let saw_done = anthropic_sse_chunk_is_done(&b);
                            // Preserve raw upstream bytes for usage/persistence accounting.
                            if let Ok(mut g) = acc_clone.lock() { g.extend_from_slice(&b); }
                            // Objective item 3: drain decode tokens from the
                            // queue ledger as they stream, so concurrent
                            // resolves see the queue shrinking.
                            decode_tokens_seen += anthropic_sse_chunk_text_tokens(&b);
                            live_guard.drain_decode_progress(decode_tokens_seen);
                            if let Some(detection) = watchdog.ingest_anthropic_sse_chunk(&b) {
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
                                    "aborting Anthropic stream on degenerate repetition loop"
                                );
                                persist_stream_loop_event(
                                    &cache_state,
                                    cache_session_id.as_deref(),
                                    &cache_repo,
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
                                let abort_frames = if let Some(rw) = rewriter.as_mut() {
                                    rw.emit_loop_abort(&notice)
                                } else {
                                    format_anthropic_loop_abort_frames(&notice)
                                };
                                for frame in abort_frames {
                                    yield Ok::<Bytes, std::io::Error>(frame);
                                }
                                break;
                            }
                            if let Some(rw) = rewriter.as_mut() {
                                for frame in rw.push_chunk(&b) {
                                    yield Ok::<Bytes, std::io::Error>(frame);
                                }
                            } else {
                                yield Ok::<Bytes, std::io::Error>(b);
                            }
                            if saw_done {
                                break;
                            }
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
                    yield Ok::<Bytes, std::io::Error>(format_anthropic_ping_heartbeat(
                        phase,
                        &stream_meta.backend_id,
                        elapsed_ms,
                    ));
                    if !first_seen && last_visible_progress_at.elapsed() >= visible_progress_interval {
                        if let Some(rw) = rewriter.as_ref() {
                            let elapsed_secs = (elapsed_ms / 1000).max(1);
                            if let Some(frame) = rw.emit_progress(&stream_meta.prefill_progress_line(elapsed_secs, live_guard.prefill_rate())) {
                                last_visible_progress_at = std::time::Instant::now();
                                yield Ok::<Bytes, std::io::Error>(frame);
                            }
                        }
                    }
                }
            }
        }
        if !finalized {
            if let Some(rw) = rewriter.as_mut() {
                for frame in rw.finish() {
                    yield Ok::<Bytes, std::io::Error>(frame);
                }
            }
            let mut data = acc_clone.lock().map(|g| g.clone()).unwrap_or_default();
            let raw = String::from_utf8_lossy(&data);
            let usage = extract_token_usage_from_anthropic_sse(&raw);
            let provider_cache = crate::litellm::provider_counters_from_sse(&raw);
            let stop_reason = optional_stop_reason_from_sse(&raw);
            let vllm_delta = crate::vllm_metrics::record_cache_observation(
                &cache_state,
                vllm_cache_before,
                cache_session_id.as_deref(),
                &cache_namespace,
                &cache_repo,
                &cache_task,
                &observation_attempt,
                &usage,
                provider_cache,
            )
            .await;
            let counters =
                crate::vllm_metrics::merge_provider_cache_from_delta(provider_cache, vllm_delta);
            let cache_usage_event = crate::vllm_metrics::anthropic_cache_usage_sse_event(counters);
            data.extend_from_slice(cache_usage_event.as_bytes());
            let mut done_finalizer = stream_finalizer.clone();
            done_finalizer.attempt_mut().first_token_at = first_token_at;
            done_finalizer.attempt_mut().completed_at = Some(std::time::Instant::now());
            let anomaly = if watchdog.is_empty_length_truncation(stop_reason.as_deref()) {
                let reason = stop_reason.as_deref().unwrap_or("max_tokens");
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
                    "detected empty length-truncated Anthropic stream; recording loop escalation signal"
                );
                persist_stream_loop_event(
                    &cache_state,
                    cache_session_id.as_deref(),
                    &cache_repo,
                    stream_trajectory,
                    stream_request_event_id,
                    stream_correlation_id,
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
                // Learn decode speed on the Anthropic streaming path (swarm
                // review item 4): generated tokens over generation time
                // (first token to completion).
                if let Some(first_at) = first_token_at {
                    let gen_ms = first_at.elapsed().as_millis() as u64;
                    cache_state.live_status.learn_decode_rate(
                        &stream_meta.backend_id,
                        usage.generated_tokens as usize,
                        gen_ms,
                    );
                }
                live_guard.complete_ref(Some("ok".to_string()));
                None
            };
            yield Ok::<Bytes, std::io::Error>(Bytes::from(cache_usage_event));
            if let Some(tx) = tx_opt.take() {
                let _ = tx.send((data, anomaly));
            }
        }
    };

    let state_bg = state.clone();
    tokio::spawn(async move {
        if let Ok((raw_bytes, loop_anomaly)) = done_rx.await {
            persist_stream_completion(StreamCompletionPersistence {
                state: state_bg,
                raw_bytes,
                capture,
                response_format: StreamResponseFormat::AnthropicMessages,
                requested_model: model,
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
