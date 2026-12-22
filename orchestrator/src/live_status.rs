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
    /// Queued (prefill, decode) tokens this request contributes to its
    /// backend's ledger; removed on finish (time-based routing, review
    /// items 2+5).
    queued: (f64, f64),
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
    /// Learned cold-prefill speed per backend (tokens/sec), used for progress/ETA estimates.
    prefill_rates: Arc<RwLock<HashMap<String, f64>>>,
    /// Learned decode speed per backend (tokens/sec), from output tokens over
    /// generation time. Seeded with a typical ~60 tok/s until measured.
    decode_rates: Arc<RwLock<HashMap<String, f64>>>,
    /// Queued work per backend in estimated tokens, split into prefill
    /// (uncached prompt) and decode (expected output). Added at dispatch,
    /// subtracted at completion — the time-based load signal for routing.
    queued_tokens: Arc<RwLock<HashMap<String, (f64, f64)>>>,
    /// Reservations held between routing resolve and begin_request: a slot
    /// claimed synchronously at resolve time so a simultaneous burst cannot
    /// all resolve against the same stale in-flight count and overshoot the
    /// per-backend cap (check-then-act gap). Released by begin_request
    /// (which takes over the slot) or by the reservation guard's Drop on
    /// early-return paths.
    reservations: Arc<RwLock<HashMap<Uuid, String>>>,
}

/// Typical decode speed until a backend's own is learned (tokens/sec).
const DEFAULT_DECODE_RATE: f64 = 60.0;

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
            prefill_rates: Arc::new(RwLock::new(HashMap::new())),
            decode_rates: Arc::new(RwLock::new(HashMap::new())),
            queued_tokens: Arc::new(RwLock::new(HashMap::new())),
            reservations: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Seed a backend's prefill speed from config if nothing has been learned yet.
    pub fn seed_prefill_rate(&self, backend_id: &str, tokens_per_sec: f64) {
        if tokens_per_sec <= 0.0 {
            return;
        }
        if let Ok(mut rates) = self.prefill_rates.write() {
            rates
                .entry(backend_id.to_string())
                .or_insert(tokens_per_sec);
        }
    }

    /// Seed decode speed from fleet.json (swarm review item 4): every
    /// backend can declare `decode_tokens_per_sec` so its score starts from
    /// a measured rate instead of the 60 tok/s default.
    pub fn seed_decode_rate(&self, backend_id: &str, tokens_per_sec: f64) {
        if tokens_per_sec <= 0.0 {
            return;
        }
        if let Ok(mut rates) = self.decode_rates.write() {
            rates
                .entry(backend_id.to_string())
                .or_insert(tokens_per_sec);
        }
    }

    /// Learn cold-prefill speed from a completed time-to-first-token. Small prompts and
    /// fast first tokens (likely prefix-cache hits) are ignored so they cannot inflate the rate.
    fn learn_prefill_rate(&self, backend_id: &str, prompt_tokens: usize, ttft_ms: u64) {
        if prompt_tokens < 20_000 || ttft_ms < 5_000 {
            return;
        }
        let sample = prompt_tokens as f64 / (ttft_ms as f64 / 1000.0);
        if let Ok(mut rates) = self.prefill_rates.write() {
            match rates.get_mut(backend_id) {
                Some(current) => {
                    if sample <= *current * 3.0 {
                        *current = *current * 0.7 + sample * 0.3;
                    }
                }
                None => {
                    rates.insert(backend_id.to_string(), sample);
                }
            }
        }
    }

    pub fn prefill_rate_for_request(&self, request_id: Uuid) -> Option<f64> {
        let backend_id = self
            .active
            .read()
            .ok()?
            .get(&request_id)
            .and_then(|e| e.backend_id.clone())?;
        self.prefill_rates.read().ok()?.get(&backend_id).copied()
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
        queued: (f64, f64),
        reservation: Option<&mut SlotReservation>,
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
            queued,
        };
        // Objective item 4: take over the reservation INSIDE begin_request
        // so the slot is never double-counted and never released early.
        // Removing the reservation and inserting the active entry happen
        // back-to-back here with no await between them — closing the
        // take_over/begin_request gap where a burst arriving between the two
        // saw one slot too many.
        if let Some(reservation) = reservation {
            reservation.take_over();
        }
        if let Ok(mut active) = self.active.write() {
            active.insert(request_id, entry);
        }
        // NOTE: the queued tokens were already ledgered at resolve time by
        // reserve_slot (so concurrent resolves see real load). begin_request
        // only stores them on the active entry for dequeue bookkeeping at
        // finish; it must NOT re-queue them.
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
            if let (Some(bid), Some(tokens)) =
                (entry.backend_id.as_deref(), entry.estimated_prompt_tokens)
            {
                self.learn_prefill_rate(bid, tokens, ttft_ms);
            }
            // Prefill is done: remove its tokens from the queue ledger so
            // the wait estimate for concurrent resolves reflects only the
            // remaining decode work (swarm review item 2).
            if entry.queued.0 > 0.0 {
                if let Some(bid) = entry.backend_id.as_deref() {
                    self.dequeue_tokens(bid, entry.queued.0 as usize, 0);
                    entry.queued.0 = 0.0;
                }
            }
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
            // Remove this request's contribution from the backend's queue
            // ledger (time-based scoring, review items 2+5).
            if entry.queued.0 > 0.0 || entry.queued.1 > 0.0 {
                if let Some(bid) = entry.backend_id.as_ref() {
                    self.dequeue_tokens(bid, entry.queued.0 as usize, entry.queued.1 as usize);
                }
            }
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

    /// Count currently active (prefill + streaming) requests per backend ID for busy-aware routing.
    pub fn in_flight_counts(&self) -> HashMap<String, usize> {
        let mut counts = HashMap::new();
        if let Ok(active) = self.active.read() {
            for entry in active.values() {
                if let Some(backend_id) = entry.backend_id.as_ref() {
                    *counts.entry(backend_id.clone()).or_insert(0) += 1;
                }
            }
        }
        // Reservations claimed at resolve time count as in-flight so a
        // simultaneous burst sees them and respects the cap.
        if let Ok(reservations) = self.reservations.read() {
            for backend_id in reservations.values() {
                *counts.entry(backend_id.clone()).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Claim a concurrency slot for `backend_id` at routing time, before any
    /// await between resolve and dispatch, and ledger this request's queued
    /// work (prefill + decode tokens) against the backend so concurrent
    /// resolves see real load in `load_snapshot()`. The returned guard
    /// releases the slot and dequeues the tokens on Drop unless
    /// `begin_request` takes it over (which transfers the tokens into the
    /// active entry for dequeue bookkeeping without re-queueing).
    pub fn reserve_slot(
        &self,
        backend_id: &str,
        queued: (f64, f64),
        max_in_flight: usize,
    ) -> Option<SlotReservation> {
        // Atomic check-and-claim (swarm review item 6): the snapshot was
        // taken before scoring, and other requests can resolve in between.
        // Holding the reservations write lock across the check and the
        // insert makes snapshot-check-claim one step — a concurrent burst
        // cannot all pass against the same stale count.
        let id = Uuid::new_v4();
        {
            let Ok(mut reservations) = self.reservations.write() else {
                return None;
            };
            // Count BOTH active entries and existing reservations: a request
            // that already took over its reservation is still in flight, and
            // ignoring it would let the burst overshoot the cap.
            let active_here = self
                .active
                .read()
                .map(|a| {
                    a.values()
                        .filter(|e| e.backend_id.as_deref() == Some(backend_id))
                        .count()
                })
                .unwrap_or(0);
            let reserved_here = reservations.values().filter(|b| *b == backend_id).count();
            if active_here + reserved_here >= max_in_flight {
                return None;
            }
            reservations.insert(id, backend_id.to_string());
        }
        if queued.0 > 0.0 || queued.1 > 0.0 {
            self.queue_tokens(backend_id, queued.0 as usize, queued.1 as usize);
        }
        Some(SlotReservation {
            hub: self.clone(),
            id,
            backend_id: backend_id.to_string(),
            queued,
            taken_over: false,
        })
    }

    /// Record a dispatch: add this request's estimated prefill (uncached
    /// prompt) and decode (expected output) tokens to the backend's queue.
    /// Called at routing time; subtracted when the request finishes.
    pub fn queue_tokens(&self, backend_id: &str, prefill_tokens: usize, decode_tokens: usize) {
        if let Ok(mut queued) = self.queued_tokens.write() {
            let entry = queued.entry(backend_id.to_string()).or_insert((0.0, 0.0));
            entry.0 += prefill_tokens as f64;
            entry.1 += decode_tokens as f64;
        }
    }

    /// Remove a finished request's tokens from the backend's queue.
    /// Objective item 3: non-streaming requests have no mid-flight signal,
    /// so schedule the prefill drain for when prefill should be done
    /// (prompt tokens / prefill rate). If the request finishes first,
    /// finish_request's dequeue already zeroed the entry and this no-ops.
    pub fn schedule_prefill_drain(&self, request_id: Uuid, prompt_tokens: usize) {
        let Some(entry) = self
            .active
            .read()
            .ok()
            .and_then(|a| a.get(&request_id).cloned())
        else {
            return;
        };
        let Some(bid) = entry.backend_id.clone() else {
            return;
        };
        let prefill_rate = self.prefill_rate(&bid).unwrap_or(crate::fleet::DEFAULT_PREFILL_RATE);
        let delay_ms = ((prompt_tokens as f64 / prefill_rate.max(1.0)) * 1000.0).ceil() as u64;
        let hub = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            let Ok(mut active) = hub.active.write() else {
                return;
            };
            let Some(entry) = active.get_mut(&request_id) else {
                return;
            };
            if entry.queued.0 > 0.0 {
                let drain = entry.queued.0 as usize;
                hub.dequeue_tokens(&bid, drain, 0);
                entry.queued.0 = 0.0;
            }
        });
    }

    /// Objective item 3: drain decode tokens from the queue ledger as they
    /// stream. Called from the streaming loop with the running token count;
    /// only the delta since the last call is dequeued.
    fn drain_decode_progress(&self, request_id: Uuid, tokens_seen: usize) {
        let Ok(mut active) = self.active.write() else {
            return;
        };
        let Some(entry) = active.get_mut(&request_id) else {
            return;
        };
        let Some(bid) = entry.backend_id.clone() else {
            return;
        };
        let remaining = entry.queued.1;
        let target = tokens_seen as f64;
        if remaining <= 0.0 || target <= 0.0 {
            return;
        }
        let drained = target.min(remaining);
        self.dequeue_tokens(&bid, 0, drained as usize);
        entry.queued.1 -= drained;
    }

    pub fn dequeue_tokens(&self, backend_id: &str, prefill_tokens: usize, decode_tokens: usize) {
        if let Ok(mut queued) = self.queued_tokens.write() {
            if let Some(entry) = queued.get_mut(backend_id) {
                entry.0 = (entry.0 - prefill_tokens as f64).max(0.0);
                entry.1 = (entry.1 - decode_tokens as f64).max(0.0);
            }
        }
    }

    /// Build the routing-time load snapshot: queued token ledger plus learned
    /// prefill/decode rates per backend (time-based scoring, review items 2+5).
    pub fn load_snapshot(
        &self,
        concurrency: HashMap<String, usize>,
    ) -> crate::fleet::LoadSnapshot {
        crate::fleet::LoadSnapshot {
            queued_tokens: self.queued_token_counts(),
            prefill_rates: self
                .prefill_rates
                .read()
                .map(|r| r.clone())
                .unwrap_or_default(),
            decode_rates: self
                .decode_rates
                .read()
                .map(|r| r.clone())
                .unwrap_or_default(),
            concurrency,
            // Objective item 3: slots actually busy = active requests +
            // reservations (in_flight_counts already sums both).
            busy_slots: self.in_flight_counts(),
        }
    }

    /// Snapshot of queued (prefill, decode) token pairs per backend.
    pub fn queued_token_counts(&self) -> HashMap<String, (f64, f64)> {
        self.queued_tokens.read().map(|q| q.clone()).unwrap_or_default()
    }

    /// Learned or seeded prefill rate for a backend (tokens/sec); None when
    /// nothing learned yet (callers fall back to the fleet default).
    pub fn prefill_rate(&self, backend_id: &str) -> Option<f64> {
        self.prefill_rates
            .read()
            .ok()?
            .get(backend_id)
            .copied()
    }

    /// Learned decode speed for a backend (tokens/sec), seeded at
    /// DEFAULT_DECODE_RATE until measured.
    pub fn decode_rate(&self, backend_id: &str) -> f64 {
        self.decode_rates
            .read()
            .ok()
            .and_then(|r| r.get(backend_id).copied())
            .unwrap_or(DEFAULT_DECODE_RATE)
    }

    /// Learn decode speed from a completed generation: output tokens over
    /// generation time (first token to completion). Same EMA as prefill.
    pub fn learn_decode_rate(&self, backend_id: &str, output_tokens: usize, gen_ms: u64) {
        if output_tokens < 50 || gen_ms < 1_000 {
            return;
        }
        let sample = output_tokens as f64 / (gen_ms as f64 / 1000.0);
        if let Ok(mut rates) = self.decode_rates.write() {
            match rates.get_mut(backend_id) {
                Some(current) => {
                    if sample <= *current * 3.0 {
                        *current = *current * 0.7 + sample * 0.3;
                    }
                }
                None => {
                    rates.insert(backend_id.to_string(), sample);
                }
            }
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

/// A concurrency slot claimed at routing time. Released on Drop unless
/// `begin_request` takes it over (which transfers the slot into the active
/// request entry).
pub struct SlotReservation {
    hub: LiveStatusHub,
    id: Uuid,
    backend_id: String,
    queued: (f64, f64),
    taken_over: bool,
}

impl SlotReservation {
    /// The tokens queued at reserve time, for begin_request to store on its
    /// active entry (dequeue bookkeeping without re-queueing).
    pub fn queued(&self) -> (f64, f64) {
        self.queued
    }

    /// Release the reservation because begin_request's active entry now
    /// counts as in-flight. Removes it from the map so it is not double
    /// counted, and marks it taken over so Drop does not remove it again.
    /// The queued tokens stay in the ledger — the active entry owns them now.
    pub fn take_over(&mut self) {
        if !self.taken_over {
            self.taken_over = true;
            if let Ok(mut reservations) = self.hub.reservations.write() {
                reservations.remove(&self.id);
            }
        }
    }
}

impl Drop for SlotReservation {
    fn drop(&mut self) {
        if !self.taken_over {
            if let Ok(mut reservations) = self.hub.reservations.write() {
                reservations.remove(&self.id);
            }
            // Early return before dispatch: undo the queued-token ledger
            // entry claimed at resolve time.
            if self.queued.0 > 0.0 || self.queued.1 > 0.0 {
                self.hub.dequeue_tokens(
                    &self.backend_id,
                    self.queued.0 as usize,
                    self.queued.1 as usize,
                );
            }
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

    /// Objective item 3: remove decode tokens from the queue ledger as they
    /// stream, not only at finish — concurrent resolves must see the queue
    /// shrinking while generation runs.
    pub fn drain_decode_progress(&self, tokens_seen: usize) {
        self.hub.drain_decode_progress(self.request_id, tokens_seen);
    }

    pub fn prefill_rate(&self) -> Option<f64> {
        self.hub.prefill_rate_for_request(self.request_id)
    }

    pub fn complete(mut self, detail: Option<String>) {
        self.complete_ref(detail);
    }

    pub fn complete_ref(&mut self, detail: Option<String>) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.hub
            .finish_request(self.request_id, "completed", detail);
    }

    pub fn fail(mut self, detail: Option<String>) {
        self.fail_ref(detail);
    }

    pub fn fail_ref(&mut self, detail: Option<String>) {
        if self.finished {
            return;
        }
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

    /// Progress line for long prefills. Backends expose no live prefill counter, so when a
    /// prefill speed is known (learned or seeded) this adds an *estimated* percent and ETA.
    pub fn prefill_progress_line(
        &self,
        elapsed_secs: u64,
        rate_tok_per_sec: Option<f64>,
    ) -> String {
        let tok_part = self
            .estimated_prompt_tokens
            .map(|t| format!(", ~{t} tok"))
            .unwrap_or_default();
        let est_part = match (self.estimated_prompt_tokens, rate_tok_per_sec) {
            (Some(tokens), Some(rate)) if rate > 0.0 && tokens > 0 => {
                let expected_secs = tokens as f64 / rate;
                if (elapsed_secs as f64) < expected_secs {
                    let pct = ((elapsed_secs as f64 / expected_secs) * 100.0)
                        .floor()
                        .min(99.0);
                    let left = (expected_secs - elapsed_secs as f64).ceil();
                    format!(", est ~{pct:.0}%, ~{left:.0}s left")
                } else {
                    ", est >100% (slower than usual, still prefilling)".to_string()
                }
            }
            _ => String::new(),
        };
        format!(
            "{AGENTIC_STATUS_PREFIX} prefilling on {} ({elapsed_secs}s elapsed{tok_part}{est_part})...\n",
            self.backend_id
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
                "role": "assistant",
                "reasoning_content": text
            },
            "finish_reason": null
        }]
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

/// Emit OpenAI SSE chunks closing out a stream after a mid-stream loop abort
/// with a visible `[agentic-os]` explanation in `delta.content`.
pub fn format_openai_loop_abort_chunks(model: &str, notice: &str) -> Bytes {
    let created = Utc::now().timestamp();
    let content_chunk = json!({
        "id": "chatcmpl-agentic-loop-abort",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "content": notice
            },
            "finish_reason": null
        }]
    });
    let stop_chunk = json!({
        "id": "chatcmpl-agentic-loop-abort",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }]
    });
    Bytes::from(format!(
        "data: {content_chunk}\n\ndata: {stop_chunk}\n\ndata: [DONE]\n\n"
    ))
}

/// Returns true only when an OpenAI SSE chunk carries an actual generated token
/// (`content`, `reasoning_content`, `reasoning`, or `tool_calls`) — ignoring
/// empty role-only header frames like `delta: {"role": "assistant"}` that
/// TensorFold/vLLM may flush while prompt prefill is still running.
/// Approximate text tokens carried by one OpenAI SSE chunk (objective
/// item 3: streaming decode drain). Same chars-per-token ratio as the
/// prompt estimator.
pub fn openai_sse_chunk_text_tokens(chunk: &[u8]) -> usize {
    let text = String::from_utf8_lossy(chunk);
    let mut chars = 0usize;
    for line in text.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let Some(choices) = val.get("choices").and_then(Value::as_array) else {
            continue;
        };
        for choice in choices {
            if let Some(t) = choice.pointer("/delta/content").and_then(Value::as_str) {
                chars += t.len();
            }
        }
    }
    chars.saturating_mul(2) / 7
}

pub fn openai_sse_chunk_has_model_token(chunk: &[u8]) -> bool {
    let text = String::from_utf8_lossy(chunk);
    for line in text.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let Some(choices) = val.get("choices").and_then(Value::as_array) else {
            continue;
        };
        for choice in choices {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                continue;
            };
            for field in ["content", "reasoning_content", "reasoning"] {
                if delta
                    .get(field)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    return true;
                }
            }
            if delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty())
            {
                return true;
            }
        }
    }
    false
}

/// Returns true when an OpenAI SSE chunk contains the terminal `data: [DONE]` marker.
pub fn openai_sse_chunk_is_done(chunk: &[u8]) -> bool {
    let text = String::from_utf8_lossy(chunk);
    text.lines().any(|line| {
        line.trim()
            .strip_prefix("data:")
            .is_some_and(|rest| rest.trim() == "[DONE]")
    })
}

/// Returns true when an Anthropic SSE chunk carries actual model output
/// (`content_block_delta` or a `tool_use` / non-empty `content_block_start`).
pub fn anthropic_sse_chunk_has_model_token(chunk: &[u8]) -> bool {
    let text = String::from_utf8_lossy(chunk);
    for line in text.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        match val.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => return true,
            Some("content_block_start") => {
                if val.pointer("/content_block/type").and_then(Value::as_str) == Some("tool_use") {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Approximate text tokens carried by one Anthropic SSE chunk (objective
/// item 3: streaming decode drain). Counts the delta text length / 3.5 —
/// the same chars-per-token ratio the prompt estimator uses.
pub fn anthropic_sse_chunk_text_tokens(chunk: &[u8]) -> usize {
    let text = String::from_utf8_lossy(chunk);
    let mut chars = 0usize;
    for line in text.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        if val.get("type").and_then(Value::as_str) == Some("content_block_delta") {
            if let Some(t) = val.pointer("/delta/text").and_then(Value::as_str) {
                chars += t.len();
            }
        }
    }
    chars.saturating_mul(2) / 7
}

/// Returns true when an Anthropic SSE chunk contains `message_stop`.
pub fn anthropic_sse_chunk_is_done(chunk: &[u8]) -> bool {
    let text = String::from_utf8_lossy(chunk);
    text.lines().any(|line| {
        let trimmed = line.trim();
        trimmed == "event: message_stop"
            || trimmed
                .strip_prefix("data:")
                .and_then(|rest| serde_json::from_str::<Value>(rest.trim()).ok())
                .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_string))
                .as_deref()
                == Some("message_stop")
    })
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
/// reasoning fields on subsequent turns so they never contaminate the model's own
/// context or vLLM's KV prefix cache.
///
/// Handles both:
/// - OpenAI-style `messages[*].reasoning_content` strings
/// - Anthropic-style `messages[*].content[*]` blocks with `type == "thinking"`
pub fn strip_agentic_status_from_messages(req: &mut Value) {
    let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for msg in messages.iter_mut() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        // 1. OpenAI `reasoning_content`
        if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
            if rc.contains(AGENTIC_STATUS_PREFIX) {
                let cleaned = strip_status_lines(rc);
                if cleaned.trim().is_empty() {
                    if let Some(obj) = msg.as_object_mut() {
                        obj.remove("reasoning_content");
                    }
                } else {
                    msg["reasoning_content"] = Value::String(cleaned);
                }
            }
        }
        // 2. Anthropic `content` array `thinking` blocks
        if let Some(blocks) = msg.get_mut("content").and_then(Value::as_array_mut) {
            blocks.retain_mut(|block| {
                if block.get("type").and_then(Value::as_str) != Some("thinking") {
                    return true;
                }
                let Some(thinking) = block.get("thinking").and_then(Value::as_str) else {
                    return true;
                };
                if !thinking.contains(AGENTIC_STATUS_PREFIX) {
                    return true;
                }
                let cleaned = strip_status_lines(thinking);
                if cleaned.trim().is_empty() {
                    false
                } else {
                    block["thinking"] = Value::String(cleaned);
                    true
                }
            });
        }
    }
}

fn strip_status_lines(text: &str) -> String {
    text.lines()
        .filter(|line| !line.trim_start().starts_with(AGENTIC_STATUS_PREFIX))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Stateful SSE frame rewriter for Anthropic `/v1/messages` streams.
///
/// Allows `agentic-os` to open a valid `message_start` + `thinking` block at `index: 0`
/// immediately at `t = 0` (so Claude Code, `omp`, `pi`, and `crush` show live routing
/// feedback right away while vLLM prefills), and then seamlessly splice the real upstream
/// Anthropic SSE stream onto it:
/// - Absorbs upstream's duplicate `message_start`.
/// - If upstream's first content block is `thinking`, merges its deltas directly into
///   block `0` (index offset `0`) for one seamless thinking block.
/// - If upstream's first content block is `text` / `tool_use` / other, closes block `0`
///   with `content_block_stop` and shifts all upstream block indices by `+1`.
pub struct AnthropicStreamRewriter {
    buffer: Vec<u8>,
    preamble_block_open: bool,
    saw_first_upstream_block: bool,
    index_offset: u64,
    open_block_index: Option<u64>,
    next_block_index: u64,
}

impl Default for AnthropicStreamRewriter {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicStreamRewriter {
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            preamble_block_open: false,
            saw_first_upstream_block: false,
            index_offset: 0,
            open_block_index: None,
            next_block_index: 0,
        }
    }

    /// Emit the initial Anthropic `message_start` + `content_block_start(thinking, 0)`
    /// + `content_block_delta(thinking_delta, 0)` frames immediately on stream open.
    pub fn emit_preamble(&mut self, meta: &StreamFeedbackMeta) -> Bytes {
        self.preamble_block_open = true;
        self.open_block_index = Some(0);
        self.next_block_index = 1;
        let msg_id = format!("msg_agentic_{}", Uuid::new_v4().simple());
        let input_tokens = meta.estimated_prompt_tokens.unwrap_or(0);
        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": meta.model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 0
                }
            }
        });
        let block_start = json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "thinking",
                "thinking": ""
            }
        });
        let block_delta = json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "thinking_delta",
                "thinking": meta.status_line()
            }
        });
        let out = format!(
            "event: message_start\ndata: {msg_start}\n\nevent: content_block_start\ndata: {block_start}\n\nevent: content_block_delta\ndata: {block_delta}\n\n"
        );
        Bytes::from(out)
    }

    /// Emit a visible progress update into the still-open preamble `thinking` block 0
    /// while upstream prompt prefill is in progress (before any upstream block arrives).
    pub fn emit_progress(&self, text: &str) -> Option<Bytes> {
        if !self.preamble_block_open || self.saw_first_upstream_block {
            return None;
        }
        let block_delta = json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "thinking_delta",
                "thinking": text
            }
        });
        Some(Bytes::from(format!(
            "event: content_block_delta\ndata: {block_delta}\n\n"
        )))
    }

    /// Push raw upstream bytes and return rewritten complete SSE frames ready to yield.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Vec<Bytes> {
        self.buffer.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some((end_idx, sep_len)) = find_sse_frame_boundary(&self.buffer) {
            let frame_bytes: Vec<u8> = self.buffer.drain(..end_idx + sep_len).collect();
            let frame = String::from_utf8_lossy(&frame_bytes[..end_idx]);
            if let Some(rewritten) = self.rewrite_frame(&frame) {
                if !rewritten.is_empty() {
                    out.push(Bytes::from(rewritten));
                }
            }
        }
        out
    }

    /// Flush any remaining buffered bytes at EOF and close block `0` if still open.
    pub fn finish(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if !self.buffer.is_empty() {
            let leftover = std::mem::take(&mut self.buffer);
            let frame = String::from_utf8_lossy(&leftover);
            if let Some(rewritten) = self.rewrite_frame(frame.trim_end()) {
                if !rewritten.is_empty() {
                    out.push(Bytes::from(rewritten));
                }
            }
        }
        if self.preamble_block_open {
            self.preamble_block_open = false;
            self.open_block_index = None;
            out.push(Bytes::from(
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            ));
        }
        out
    }

    /// Close any open block, emit a visible `text` block carrying `notice`,
    /// and cleanly terminate the Anthropic SSE stream after a mid-stream loop abort.
    pub fn emit_loop_abort(&mut self, notice: &str) -> Vec<Bytes> {
        let mut out = String::new();
        if self.preamble_block_open {
            self.preamble_block_open = false;
            self.open_block_index = None;
            out.push_str(
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            );
        } else if let Some(idx) = self.open_block_index.take() {
            let stop = json!({"type": "content_block_stop", "index": idx});
            out.push_str(&format!("event: content_block_stop\ndata: {stop}\n\n"));
        }

        let text_idx = self.next_block_index;
        self.next_block_index = self.next_block_index.saturating_add(1);
        out.push_str(&format_anthropic_abort_text_and_stop(text_idx, notice));
        vec![Bytes::from(out)]
    }

    fn rewrite_frame(&mut self, frame: &str) -> Option<String> {
        let trimmed = frame.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Pass through SSE comments untouched.
        if trimmed.lines().all(|line| line.starts_with(':')) {
            return Some(format!("{trimmed}\n\n"));
        }

        let mut event_name: Option<&str> = None;
        let mut data_lines: Vec<&str> = Vec::new();
        for line in trimmed.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event_name = Some(rest.trim());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if data_lines.is_empty() {
            return Some(format!("{trimmed}\n\n"));
        }
        let data_raw = data_lines.join("\n");
        let Ok(mut val) = serde_json::from_str::<Value>(&data_raw) else {
            return Some(format!("{trimmed}\n\n"));
        };
        let ev_type = val
            .get("type")
            .and_then(Value::as_str)
            .or(event_name)
            .unwrap_or("");

        match ev_type {
            "message_start" => {
                // Already emitted our synthetic `message_start`; absorb upstream's to
                // avoid duplicating the SSE message lifecycle.
                None
            }
            "content_block_start" => {
                let mut prefix = String::new();
                if !self.saw_first_upstream_block {
                    self.saw_first_upstream_block = true;
                    let block_type = val
                        .pointer("/content_block/type")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if self.preamble_block_open && block_type == "thinking" {
                        // Seamlessly merge upstream's thinking block into our open block 0.
                        // Emit any initial text carried inside `content_block.thinking`, if non-empty.
                        self.index_offset = 0;
                        let initial = val
                            .pointer("/content_block/thinking")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !initial.is_empty() {
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "thinking_delta", "thinking": initial}
                            });
                            return Some(format!("event: content_block_delta\ndata: {delta}\n\n"));
                        }
                        return None;
                    } else if self.preamble_block_open {
                        // Upstream starts with text/tool_use: close our thinking block 0 first
                        // and shift all upstream content block indices by +1.
                        self.preamble_block_open = false;
                        self.open_block_index = None;
                        self.index_offset = 1;
                        prefix.push_str(
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                        );
                    }
                }
                if self.index_offset > 0 {
                    if let Some(idx) = val.get("index").and_then(Value::as_u64) {
                        val["index"] = json!(idx + self.index_offset);
                    }
                }
                if let Some(effective_idx) = val.get("index").and_then(Value::as_u64) {
                    self.open_block_index = Some(effective_idx);
                    self.next_block_index = self.next_block_index.max(effective_idx + 1);
                }
                Some(format!(
                    "{prefix}event: content_block_start\ndata: {val}\n\n"
                ))
            }
            "content_block_delta" => {
                if self.index_offset > 0 {
                    if let Some(idx) = val.get("index").and_then(Value::as_u64) {
                        val["index"] = json!(idx + self.index_offset);
                    }
                }
                Some(format!("event: content_block_delta\ndata: {val}\n\n"))
            }
            "content_block_stop" => {
                if let Some(idx) = val.get("index").and_then(Value::as_u64) {
                    if self.index_offset == 0 && idx == 0 {
                        self.preamble_block_open = false;
                    }
                    let effective_idx = idx + self.index_offset;
                    if self.index_offset > 0 {
                        val["index"] = json!(effective_idx);
                    }
                    if self.open_block_index == Some(effective_idx) {
                        self.open_block_index = None;
                    }
                    self.next_block_index = self.next_block_index.max(effective_idx + 1);
                }
                Some(format!("event: content_block_stop\ndata: {val}\n\n"))
            }
            "message_delta" | "message_stop" => {
                let mut prefix = String::new();
                if self.preamble_block_open {
                    self.preamble_block_open = false;
                    self.open_block_index = None;
                    prefix.push_str(
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                    );
                }
                Some(format!("{prefix}event: {ev_type}\ndata: {val}\n\n"))
            }
            _ => {
                let name = event_name.unwrap_or(ev_type);
                if name.is_empty() {
                    Some(format!("data: {val}\n\n"))
                } else {
                    Some(format!("event: {name}\ndata: {val}\n\n"))
                }
            }
        }
    }
}

fn format_anthropic_abort_text_and_stop(text_idx: u64, notice: &str) -> String {
    let block_start = json!({
        "type": "content_block_start",
        "index": text_idx,
        "content_block": {"type": "text", "text": ""}
    });
    let block_delta = json!({
        "type": "content_block_delta",
        "index": text_idx,
        "delta": {"type": "text_delta", "text": notice}
    });
    let block_stop = json!({"type": "content_block_stop", "index": text_idx});
    let msg_delta = json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": null},
        "usage": {"output_tokens": 0}
    });
    format!(
        "event: content_block_start\ndata: {block_start}\n\nevent: content_block_delta\ndata: {block_delta}\n\nevent: content_block_stop\ndata: {block_stop}\n\nevent: message_delta\ndata: {msg_delta}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

/// Emit standalone Anthropic SSE text + stop frames after a mid-stream loop abort
/// when `AnthropicStreamRewriter` is disabled.
pub fn format_anthropic_loop_abort_frames(notice: &str) -> Vec<Bytes> {
    vec![Bytes::from(format_anthropic_abort_text_and_stop(0, notice))]
}

fn find_sse_frame_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] == b'\n' && buf[i + 1] == b'\n' {
            return Some((i, 2));
        }
        if i + 3 < buf.len()
            && buf[i] == b'\r'
            && buf[i + 1] == b'\n'
            && buf[i + 2] == b'\r'
            && buf[i + 3] == b'\n'
        {
            return Some((i, 4));
        }
        i += 1;
    }
    None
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
    let base = match last_failure {
        Some(sig) if !sig.is_empty() => format!(
            "{AGENTIC_STATUS_PREFIX} control-plane escalated: backend={backend_id} role={role} effort={effort} reason={reason} last_failure={sig}"
        ),
        _ => format!(
            "{AGENTIC_STATUS_PREFIX} control-plane escalated: backend={backend_id} role={role} effort={effort} reason={reason}"
        ),
    };
    if reason.contains("degenerate_loop") || reason.contains("repeated_tool_call") {
        format!(
            "{base}\n{AGENTIC_STATUS_PREFIX} The previous attempt looped; take a fresh, concise approach and do not repeat earlier reasoning or identical tool calls."
        )
    } else {
        base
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
    fn reservations_count_as_in_flight_and_release_on_drop() {
        // Check-then-act fix: a slot reserved at resolve time must be visible
        // to other requests' in_flight_counts before begin_request runs, and
        // the queued-token ledger must reflect the reservation's tokens so
        // concurrent resolves see real load (not just the count cap).
        let hub = LiveStatusHub::new();
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), None);
        assert_eq!(hub.load_snapshot(Default::default()).queued_tokens.get("backend-a").copied(), None);

        let reservation = hub
            .reserve_slot("backend-a", (100.0, 200.0), 3)
            .expect("slot available");
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), Some(1));
        // Tokens ledgered at resolve time: concurrent resolves see them.
        assert_eq!(
            hub.load_snapshot(Default::default()).queued_tokens.get("backend-a").copied(),
            Some((100.0, 200.0))
        );

        // A second reservation on the same backend stacks (burst visibility).
        let second = hub
            .reserve_slot("backend-a", (50.0, 100.0), 3)
            .expect("slot available");
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), Some(2));
        assert_eq!(
            hub.load_snapshot(Default::default()).queued_tokens.get("backend-a").copied(),
            Some((150.0, 300.0))
        );

        // Atomic check-and-claim (swarm review item 6): with two slots
        // already reserved and cap 3, a third fits and a fourth is refused —
        // the burst cannot overshoot the cap.
        let third = hub
            .reserve_slot("backend-a", (0.0, 0.0), 3)
            .expect("third slot available");
        assert!(hub.reserve_slot("backend-a", (0.0, 0.0), 3).is_none());

        // Take-over (begin_request) removes the reservation from the map —
        // the active entry replaces it, no double count. The tokens stay in
        // the ledger (the active entry owns them now).
        let mut second = second;
        second.take_over();
        // take_over removes second's reservation (begin_request inserts the
        // active entry that replaces it; the test calls take_over directly,
        // so no active entry here): first + third remain = 2.
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), Some(2));
        // Dropping third releases its slot: down to 1 (first).
        drop(third);
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), Some(1));
        assert_eq!(
            hub.load_snapshot(Default::default()).queued_tokens.get("backend-a").copied(),
            Some((150.0, 300.0))
        );

        // Dropping the first reservation releases its slot AND dequeues its
        // tokens (100, 200): the ledger drops to second's (50, 100).
        drop(reservation);
        assert_eq!(hub.in_flight_counts().get("backend-a").copied(), None);
        assert_eq!(
            hub.load_snapshot(Default::default()).queued_tokens.get("backend-a").copied(),
            Some((50.0, 100.0))
        );
    }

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
    fn strip_agentic_status_cleans_anthropic_thinking_blocks() {
        let mut req = json!({
            "messages": [
                {"role": "user", "content": "fix bug"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "[agentic-os] routed -> glm53-flash (agent, effort=high)\nChecking tests first."
                        },
                        {"type": "text", "text": "Done"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "[agentic-os] routed -> qwen38-flash (fast, effort=low)\n"
                        },
                        {"type": "text", "text": "Summary"}
                    ]
                }
            ]
        });

        strip_agentic_status_from_messages(&mut req);

        assert_eq!(
            req["messages"][1]["content"][0]["thinking"],
            "Checking tests first."
        );
        // Second assistant message had ONLY the synthetic status block, so that block is removed.
        let blocks = req["messages"][2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");
    }

    #[test]
    fn anthropic_rewriter_merges_seamlessly_when_upstream_starts_with_thinking() {
        let meta = StreamFeedbackMeta {
            backend_id: "glm53-flash".to_string(),
            model: "zai-org/GLM-5.3-Flash".to_string(),
            role: "agent".to_string(),
            effort: "high".to_string(),
            prefix_mode: "strict".to_string(),
            escalated: false,
            escalation_reason: None,
            estimated_prompt_tokens: Some(4200),
            emit_reasoning_status: true,
        };
        let mut rw = AnthropicStreamRewriter::new();
        let mut collected = String::new();
        collected.push_str(&String::from_utf8(rw.emit_preamble(&meta).to_vec()).unwrap());

        // Fragment upstream events across arbitrary byte boundaries.
        let upstream = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_up\"}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"real thought\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        for chunk in upstream.as_bytes().chunks(19) {
            for frame in rw.push_chunk(chunk) {
                collected.push_str(&String::from_utf8(frame.to_vec()).unwrap());
            }
        }
        for frame in rw.finish() {
            collected.push_str(&String::from_utf8(frame.to_vec()).unwrap());
        }

        // Only ONE message_start, ONE thinking content_block_start(0), and text stays at index 1.
        assert_eq!(collected.matches("event: message_start").count(), 1);
        assert_eq!(collected.matches("\"type\":\"thinking\"").count(), 1);
        assert!(collected.contains("[agentic-os] routed -> glm53-flash"));
        assert!(collected.contains("real thought"));
        let events: Vec<Value> = collected
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|raw| serde_json::from_str::<Value>(raw).ok())
            .collect();
        let text_start = events
            .iter()
            .find(|v| v["type"] == "content_block_start" && v["content_block"]["type"] == "text")
            .expect("text content_block_start present");
        assert_eq!(text_start["index"], 1);
    }

    #[test]
    fn anthropic_rewriter_closes_block_zero_and_shifts_indices_when_upstream_starts_with_text() {
        let meta = StreamFeedbackMeta {
            backend_id: "qwen38-flash".to_string(),
            model: "Qwen/Qwen3.8-Flash-Next".to_string(),
            role: "fast".to_string(),
            effort: "low".to_string(),
            prefix_mode: "strict".to_string(),
            escalated: false,
            escalation_reason: None,
            estimated_prompt_tokens: Some(500),
            emit_reasoning_status: true,
        };
        let mut rw = AnthropicStreamRewriter::new();
        let mut collected = String::new();
        collected.push_str(&String::from_utf8(rw.emit_preamble(&meta).to_vec()).unwrap());

        let upstream = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_up\"}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"direct answer\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        for frame in rw.push_chunk(upstream.as_bytes()) {
            collected.push_str(&String::from_utf8(frame.to_vec()).unwrap());
        }
        for frame in rw.finish() {
            collected.push_str(&String::from_utf8(frame.to_vec()).unwrap());
        }

        assert_eq!(collected.matches("event: message_start").count(), 1);
        assert!(collected.contains("{\"type\":\"content_block_stop\",\"index\":0}"));
        assert!(collected.contains("\"index\":1") && collected.contains("direct answer"));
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
            (0.0, 0.0),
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
                (0.0, 0.0),
            None,
            );
            assert_eq!(hub.snapshot(None).active_count, 1);
        }
        assert_eq!(hub.snapshot(None).active_count, 0);
    }

    #[test]
    fn openai_first_token_ignores_empty_role_only_chunk_and_detects_done() {
        let role_only = br#"data: {"id":"c1","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#;
        assert!(!openai_sse_chunk_has_model_token(role_only));
        assert!(!openai_sse_chunk_is_done(role_only));

        let reasoning = br#"data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning_content":"Let"},"finish_reason":null}]}"#;
        assert!(openai_sse_chunk_has_model_token(reasoning));

        let content = br#"data: {"id":"c1","choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null}]}"#;
        assert!(openai_sse_chunk_has_model_token(content));

        let done = b"data: [DONE]\n\n";
        assert!(!openai_sse_chunk_has_model_token(done));
        assert!(openai_sse_chunk_is_done(done));
    }

    #[test]
    fn prefill_progress_line_adds_estimated_percent_and_eta_when_rate_known() {
        let meta = StreamFeedbackMeta {
            backend_id: "tensorfold-glm205".to_string(),
            estimated_prompt_tokens: Some(240_000),
            ..Default::default()
        };
        // 240K tok at 2400 tok/s = 100s expected; at 40s => 40%, 60s left.
        let line = meta.prefill_progress_line(40, Some(2400.0));
        assert!(
            line.contains("40s elapsed, ~240000 tok, est ~40%, ~60s left"),
            "{line}"
        );
        // Past the expected time we say so instead of showing 100%+.
        let slow = meta.prefill_progress_line(130, Some(2400.0));
        assert!(slow.contains("slower than usual"), "{slow}");
        // No rate known => no estimate.
        let none = meta.prefill_progress_line(40, None);
        assert!(!none.contains("est"), "{none}");
    }

    #[test]
    fn hub_learns_prefill_rate_only_from_large_slow_cold_prefills() {
        let hub = LiveStatusHub::new();
        hub.seed_prefill_rate("b", 2400.0);
        // Cache-hit-like sample (fast TTFT) must not change the rate.
        hub.learn_prefill_rate("b", 300_000, 2_000);
        assert_eq!(
            hub.prefill_rates.read().unwrap().get("b").copied(),
            Some(2400.0)
        );
        // Small prompt ignored.
        hub.learn_prefill_rate("b", 5_000, 10_000);
        assert_eq!(
            hub.prefill_rates.read().unwrap().get("b").copied(),
            Some(2400.0)
        );
        // Real cold sample (300K in 125s = 2400 tok/s) keeps rate near 2400.
        hub.learn_prefill_rate("b", 300_000, 125_000);
        let r = hub.prefill_rates.read().unwrap().get("b").copied().unwrap();
        assert!((r - 2400.0).abs() < 1.0, "{r}");
    }

    #[test]
    fn anthropic_rewriter_emits_prefill_progress_until_first_upstream_block() {
        let meta = StreamFeedbackMeta {
            backend_id: "tensorfold-glm205".to_string(),
            model: "GLM-5.3-Flash".to_string(),
            role: "fast".to_string(),
            effort: "high".to_string(),
            prefix_mode: "strict".to_string(),
            escalated: false,
            escalation_reason: None,
            estimated_prompt_tokens: Some(270_000),
            emit_reasoning_status: true,
        };
        let mut rw = AnthropicStreamRewriter::new();
        let _ = rw.emit_preamble(&meta);

        let progress = rw
            .emit_progress(&meta.prefill_progress_line(20, None))
            .expect("progress frame while prefilling");
        let text = String::from_utf8(progress.to_vec()).unwrap();
        assert!(text.contains(
            "[agentic-os] prefilling on tensorfold-glm205 (20s elapsed, ~270000 tok)..."
        ));

        // Once upstream starts a content block, progress ticks stop.
        let _ = rw.push_chunk(
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        );
        assert!(rw.emit_progress("should not emit").is_none());
    }
}
