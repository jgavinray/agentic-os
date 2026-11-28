use axum::http::{HeaderMap, HeaderName, HeaderValue};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tokio::sync::broadcast;
use uuid::Uuid;

pub const AGENTIC_STATUS_PREFIX: &str = "[agentic-os]";
const BROADCAST_CAPACITY: usize = 512;
const RECENT_CAPACITY: usize = 64;

#[derive(Clone, Debug, Serialize)]
pub struct LiveEvent {
    pub timestamp: DateTime<Utc>,
    pub kind: String,
    pub request_id: Option<Uuid>,
    pub repo: String,
    pub task: String,
    pub endpoint: String,
    pub backend_id: Option<String>,
    pub model: Option<String>,
    pub role: Option<String>,
    pub effort: Option<String>,
    pub escalated: bool,
    pub estimated_prompt_tokens: Option<usize>,
    pub elapsed_ms: Option<u64>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug)]
struct ActiveRequestEntry {
    request_id: Uuid,
    repo: String,
    task: String,
    endpoint: String,
    phase: String,
    backend_id: Option<String>,
    model: Option<String>,
    role: Option<String>,
    effort: Option<String>,
    escalated: bool,
    estimated_prompt_tokens: Option<usize>,
    started_at: Instant,
    first_token_at: Option<Instant>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ActiveRequestView {
    pub request_id: Uuid,
    pub repo: String,
    pub task: String,
    pub endpoint: String,
    pub phase: String,
    pub backend_id: Option<String>,
    pub model: Option<String>,
    pub role: Option<String>,
    pub effort: Option<String>,
    pub escalated: bool,
    pub estimated_prompt_tokens: Option<usize>,
    pub elapsed_ms: u64,
    pub ttft_ms: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LiveStatusSnapshot {
    pub active_count: usize,
    pub active_requests: Vec<ActiveRequestView>,
    pub recent_events: Vec<LiveEvent>,
}

#[derive(Clone)]
pub struct LiveStatusHub {
    tx: broadcast::Sender<LiveEvent>,
    active: Arc<RwLock<HashMap<Uuid, ActiveRequestEntry>>>,
    recent: Arc<RwLock<VecDeque<LiveEvent>>>,
}

impl Default for LiveStatusHub {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveStatusHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            tx,
            active: Arc::new(RwLock::new(HashMap::new())),
            recent: Arc::new(RwLock::new(VecDeque::with_capacity(RECENT_CAPACITY))),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<LiveEvent> {
        self.tx.subscribe()
    }

    pub fn publish(&self, event: LiveEvent) {
        if let Ok(mut recent) = self.recent.write() {
            if recent.len() >= RECENT_CAPACITY {
                recent.pop_front();
            }
            recent.push_back(event.clone());
        }
        let _ = self.tx.send(event);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_request(
        &self,
        repo: &str,
        task: &str,
        endpoint: &str,
        backend_id: Option<String>,
        model: Option<String>,
        role: Option<String>,
        effort: Option<String>,
        escalated: bool,
        estimated_prompt_tokens: Option<usize>,
        detail: Option<String>,
    ) -> ActiveRequestGuard {
        let request_id = Uuid::new_v4();
        let entry = ActiveRequestEntry {
            request_id,
            repo: repo.to_string(),
            task: task.to_string(),
            endpoint: endpoint.to_string(),
            phase: "prefill".to_string(),
            backend_id: backend_id.clone(),
            model: model.clone(),
            role: role.clone(),
            effort: effort.clone(),
            escalated,
            estimated_prompt_tokens,
            started_at: Instant::now(),
            first_token_at: None,
        };
        if let Ok(mut active) = self.active.write() {
            active.insert(request_id, entry);
        }
        self.publish(LiveEvent {
            timestamp: Utc::now(),
            kind: "routed".to_string(),
            request_id: Some(request_id),
            repo: repo.to_string(),
            task: task.to_string(),
            endpoint: endpoint.to_string(),
            backend_id,
            model,
            role,
            effort,
            escalated,
            estimated_prompt_tokens,
            elapsed_ms: Some(0),
            detail,
        });
        ActiveRequestGuard {
            hub: self.clone(),
            request_id,
            finished: false,
        }
    }

    pub fn mark_prefill_heartbeat(&self, request_id: Uuid, phase: &str, elapsed_ms: u64) {
        let event = {
            let Ok(mut active) = self.active.write() else {
                return;
            };
            let Some(entry) = active.get_mut(&request_id) else {
                return;
            };
            entry.phase = phase.to_string();
            LiveEvent {
                timestamp: Utc::now(),
                kind: "prefill_waiting".to_string(),
                request_id: Some(request_id),
                repo: entry.repo.clone(),
                task: entry.task.clone(),
                endpoint: entry.endpoint.clone(),
                backend_id: entry.backend_id.clone(),
                model: entry.model.clone(),
                role: entry.role.clone(),
                effort: entry.effort.clone(),
                escalated: entry.escalated,
                estimated_prompt_tokens: entry.estimated_prompt_tokens,
                elapsed_ms: Some(elapsed_ms),
                detail: Some(format!("phase={phase}")),
            }
        };
        self.publish(event);
    }

    pub fn mark_first_token(&self, request_id: Uuid) {
        let event = {
            let Ok(mut active) = self.active.write() else {
                return;
            };
            let Some(entry) = active.get_mut(&request_id) else {
                return;
            };
            let now = Instant::now();
            entry.first_token_at = Some(now);
            entry.phase = "streaming".to_string();
            let ttft_ms = now.duration_since(entry.started_at).as_millis() as u64;
            LiveEvent {
                timestamp: Utc::now(),
                kind: "first_token".to_string(),
                request_id: Some(request_id),
                repo: entry.repo.clone(),
                task: entry.task.clone(),
                endpoint: entry.endpoint.clone(),
                backend_id: entry.backend_id.clone(),
                model: entry.model.clone(),
                role: entry.role.clone(),
                effort: entry.effort.clone(),
                escalated: entry.escalated,
                estimated_prompt_tokens: entry.estimated_prompt_tokens,
                elapsed_ms: Some(ttft_ms),
                detail: Some(format!("ttft_ms={ttft_ms}")),
            }
        };
        self.publish(event);
    }

    pub fn finish_request(&self, request_id: Uuid, kind: &str, detail: Option<String>) {
        let removed = self
            .active
            .write()
            .ok()
            .and_then(|mut active| active.remove(&request_id));
        if let Some(entry) = removed {
            let elapsed_ms = entry.started_at.elapsed().as_millis() as u64;
            self.publish(LiveEvent {
                timestamp: Utc::now(),
                kind: kind.to_string(),
                request_id: Some(request_id),
                repo: entry.repo,
                task: entry.task,
                endpoint: entry.endpoint,
                backend_id: entry.backend_id,
                model: entry.model,
                role: entry.role,
                effort: entry.effort,
                escalated: entry.escalated,
                estimated_prompt_tokens: entry.estimated_prompt_tokens,
                elapsed_ms: Some(elapsed_ms),
                detail,
            });
        }
    }

    pub fn snapshot(&self, repo_filter: Option<&str>) -> LiveStatusSnapshot {
        let now = Instant::now();
        let active_requests: Vec<ActiveRequestView> = self
            .active
            .read()
            .map(|active| {
                let mut list: Vec<ActiveRequestView> = active
                    .values()
                    .filter(|e| repo_filter.is_none_or(|r| e.repo == r))
                    .map(|e| ActiveRequestView {
                        request_id: e.request_id,
                        repo: e.repo.clone(),
                        task: e.task.clone(),
                        endpoint: e.endpoint.clone(),
                        phase: e.phase.clone(),
                        backend_id: e.backend_id.clone(),
                        model: e.model.clone(),
                        role: e.role.clone(),
                        effort: e.effort.clone(),
                        escalated: e.escalated,
                        estimated_prompt_tokens: e.estimated_prompt_tokens,
                        elapsed_ms: now.duration_since(e.started_at).as_millis() as u64,
                        ttft_ms: e
                            .first_token_at
                            .map(|t| t.duration_since(e.started_at).as_millis() as u64),
                    })
                    .collect();
                list.sort_by_key(|v| std::cmp::Reverse(v.elapsed_ms));
                list
            })
            .unwrap_or_default();

        let recent_events: Vec<LiveEvent> = self
            .recent
            .read()
            .map(|recent| {
                recent
                    .iter()
                    .filter(|e| repo_filter.is_none_or(|r| e.repo == r))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        LiveStatusSnapshot {
            active_count: active_requests.len(),
            active_requests,
            recent_events,
        }
    }
}

pub struct ActiveRequestGuard {
    hub: LiveStatusHub,
    request_id: Uuid,
    finished: bool,
}

impl ActiveRequestGuard {
    pub fn request_id(&self) -> Uuid {
        self.request_id
    }

    pub fn mark_prefill_heartbeat(&self, phase: &str, elapsed_ms: u64) {
        self.hub
            .mark_prefill_heartbeat(self.request_id, phase, elapsed_ms);
    }

    pub fn mark_first_token(&self) {
        self.hub.mark_first_token(self.request_id);
    }

    pub fn complete(mut self, detail: Option<String>) {
        self.finished = true;
        self.hub
            .finish_request(self.request_id, "completed", detail);
    }

    pub fn fail(mut self, detail: Option<String>) {
        self.finished = true;
        self.hub.finish_request(self.request_id, "failed", detail);
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.hub.finish_request(
                self.request_id,
                "aborted",
                Some("client_disconnected_or_dropped".to_string()),
            );
        }
    }
}

/// Metadata attached to HTTP response headers and optional in-stream progress frames.
#[derive(Clone, Debug, Default)]
pub struct StreamFeedbackMeta {
    pub backend_id: String,
    pub model: String,
    pub role: String,
    pub effort: String,
    pub prefix_mode: String,
    pub escalated: bool,
    pub escalation_reason: Option<String>,
    pub estimated_prompt_tokens: Option<usize>,
    pub emit_reasoning_status: bool,
}

impl StreamFeedbackMeta {
    pub fn apply_headers(&self, headers: &mut HeaderMap) {
        insert_header(headers, "x-agentic-backend", &self.backend_id);
        insert_header(headers, "x-agentic-model", &self.model);
        insert_header(headers, "x-agentic-role", &self.role);
        insert_header(headers, "x-agentic-effort", &self.effort);
        insert_header(headers, "x-agentic-prefix-mode", &self.prefix_mode);
        insert_header(
            headers,
            "x-agentic-escalated",
            if self.escalated { "true" } else { "false" },
        );
        if let Some(tokens) = self.estimated_prompt_tokens {
            insert_header(headers, "x-agentic-estimated-tokens", &tokens.to_string());
        }
    }

    pub fn status_line(&self) -> String {
        let tok_part = self
            .estimated_prompt_tokens
            .map(|t| format!(", ~{t} tok"))
            .unwrap_or_default();
        let esc_part = if self.escalated {
            match self.escalation_reason.as_deref() {
                Some(reason) => format!(", escalated:{reason}"),
                None => ", escalated".to_string(),
            }
        } else {
            String::new()
        };
        format!(
            "{AGENTIC_STATUS_PREFIX} routed -> {} ({}, effort={}{}{})\n",
            self.backend_id, self.role, self.effort, tok_part, esc_part
        )
    }
}

fn insert_header(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if value.is_empty() {
        return;
    }
    if let (Ok(hname), Ok(hval)) = (
        HeaderName::from_bytes(name.as_bytes()),
        HeaderValue::from_str(value),
    ) {
        headers.insert(hname, hval);
    }
}

/// Emit a single spec-compliant OpenAI SSE chunk carrying `delta.reasoning_content`.
/// `omp`, `pi` (`pi-ai`), and `crush` all render `reasoning_content` inside their
/// dimmed "Thinking..." TUI drawer immediately, without polluting `content` or tool calls.
pub fn format_openai_reasoning_status_chunk(model: &str, text: &str) -> Bytes {
    let created = Utc::now().timestamp();
    let payload = json!({
        "id": "chatcmpl-agentic-status",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "reasoning_content": text
            },
            "finish_reason": null
        }]
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

/// W3C SSE comment heartbeat — ignored by OpenAI/Anthropic SDK parsers in `omp`, `pi`,
/// and `crush`, while keeping sockets and reverse proxies alive during long prefills.
pub fn format_sse_comment_heartbeat(phase: &str, backend: &str, elapsed_ms: u64) -> Bytes {
    Bytes::from(format!(
        ": agentic-os phase={phase} backend={backend} elapsed_ms={elapsed_ms}\n\n"
    ))
}

/// Anthropic-spec `event: ping` + SSE comment heartbeat. Handled natively by
/// `pi-ai`, `omp`, `crush`, and Claude Code without touching `content_block_index`.
pub fn format_anthropic_ping_heartbeat(phase: &str, backend: &str, elapsed_ms: u64) -> Bytes {
    Bytes::from(format!(
        ": agentic-os phase={phase} backend={backend} elapsed_ms={elapsed_ms}\nevent: ping\ndata: {{\"type\":\"ping\"}}\n\n"
    ))
}

/// Strip previously emitted `[agentic-os] ...` status lines from incoming assistant
/// `reasoning_content` fields on subsequent turns so they never contaminate the
/// model's own context or vLLM's KV prefix cache.
pub fn strip_agentic_status_from_messages(req: &mut Value) {
    let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for msg in messages.iter_mut() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) else {
            continue;
        };
        if !rc.contains(AGENTIC_STATUS_PREFIX) {
            continue;
        }
        let cleaned: Vec<&str> = rc
            .lines()
            .filter(|line| !line.trim_start().starts_with(AGENTIC_STATUS_PREFIX))
            .collect();
        let joined = cleaned.join("\n");
        if joined.trim().is_empty() {
            if let Some(obj) = msg.as_object_mut() {
                obj.remove("reasoning_content");
            }
        } else {
            msg["reasoning_content"] = Value::String(joined);
        }
    }
}

/// Compact 1-line escalation note appended to the latest user turn (strict-prefix-safe)
/// so the receiving model knows why it was escalated without altering `system` or `tools`.
pub fn format_escalation_note(
    backend_id: &str,
    role: &str,
    effort: &str,
    reason: &str,
    last_failure: Option<&str>,
) -> String {
    match last_failure {
        Some(sig) if !sig.is_empty() => format!(
            "{AGENTIC_STATUS_PREFIX} control-plane escalated: backend={backend_id} role={role} effort={effort} reason={reason} last_failure={sig}"
        ),
        _ => format!(
            "{AGENTIC_STATUS_PREFIX} control-plane escalated: backend={backend_id} role={role} effort={effort} reason={reason}"
        ),
    }
}

/// Resolve whether to emit the initial `delta.reasoning_content` status chunk.
/// Header `x-agent-stream-status: on|off` overrides the server default.
pub fn should_emit_reasoning_status(headers: &HeaderMap, default_enabled: bool) -> bool {
    if let Some(val) = headers
        .get("x-agent-stream-status")
        .and_then(|v| v.to_str().ok())
    {
        return !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off" | "none"
        );
    }
    default_enabled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_agentic_status_removes_injected_preamble_preserving_real_reasoning() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {
                    "role": "assistant",
                    "reasoning_content": "[agentic-os] routed -> deepseek-v41-flash (coder, effort=high)\nFirst I will inspect the parser.",
                    "content": "Done"
                },
                {
                    "role": "assistant",
                    "reasoning_content": "[agentic-os] routed -> qwen38-flash (fast, effort=low)\n",
                    "content": "Summary"
                }
            ]
        });

        strip_agentic_status_from_messages(&mut req);

        assert_eq!(
            req["messages"][1]["reasoning_content"],
            "First I will inspect the parser."
        );
        assert!(req["messages"][2].get("reasoning_content").is_none());
    }

    #[test]
    fn openai_reasoning_status_chunk_is_valid_sse_json() {
        let bytes = format_openai_reasoning_status_chunk(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "[agentic-os] routed -> deepseek-v41-flash (coder, effort=high)\n",
        );
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.starts_with("data: "));
        assert!(text.ends_with("\n\n"));
        let json_str = text.trim_start_matches("data: ").trim();
        let parsed: Value = serde_json::from_str(json_str).unwrap();
        assert_eq!(parsed["object"], "chat.completion.chunk");
        assert!(parsed["choices"][0]["delta"]["reasoning_content"]
            .as_str()
            .unwrap()
            .starts_with(AGENTIC_STATUS_PREFIX));
        assert!(parsed["choices"][0]["delta"].get("content").is_none());
    }

    #[test]
    fn anthropic_ping_heartbeat_emits_comment_and_spec_ping() {
        let bytes = format_anthropic_ping_heartbeat("prefill", "glm53-flash", 4000);
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains(": agentic-os phase=prefill backend=glm53-flash elapsed_ms=4000"));
        assert!(text.contains("event: ping\ndata: {\"type\":\"ping\"}\n\n"));
    }

    #[test]
    fn live_status_hub_tracks_active_and_cleans_up_on_complete_or_drop() {
        let hub = LiveStatusHub::new();
        let mut rx = hub.subscribe();

        let guard = hub.begin_request(
            "agentic-os",
            "engineering",
            "chat_completions",
            Some("deepseek-v41-flash".to_string()),
            Some("deepseek-ai/DeepSeek-V4.1-Flash-1017".to_string()),
            Some("coder".to_string()),
            Some("high".to_string()),
            false,
            Some(12_000),
            None,
        );
        assert_eq!(hub.snapshot(None).active_count, 1);

        guard.mark_prefill_heartbeat("prefill", 2000);
        guard.mark_first_token();
        let snap = hub.snapshot(Some("agentic-os"));
        assert_eq!(snap.active_requests[0].phase, "streaming");
        assert!(snap.active_requests[0].ttft_ms.is_some());

        guard.complete(Some("ok".to_string()));
        assert_eq!(hub.snapshot(None).active_count, 0);

        let mut kinds = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            kinds.push(ev.kind);
        }
        assert_eq!(
            kinds,
            vec!["routed", "prefill_waiting", "first_token", "completed"]
        );

        // Verify Drop aborts cleanly when not explicitly completed.
        {
            let _dropped = hub.begin_request(
                "agentic-os",
                "engineering",
                "messages",
                None,
                None,
                None,
                None,
                false,
                None,
                None,
            );
            assert_eq!(hub.snapshot(None).active_count, 1);
        }
        assert_eq!(hub.snapshot(None).active_count, 0);
    }
}
