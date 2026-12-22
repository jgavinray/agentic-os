# Spec: Cross-Family Heavy Escalation & Dwell Threshold

**Status:** Deferred (focusing on lean stack / PR #18 bounded-unblock; ready to implement if a second Heavy lineage is added)  
**Base commit:** `36bd546` (predates PR #18 `9a1c8ed`–`ee8bc37` and PR #19 `71b854c`–`4e08422`)  
**Scope:**
- `orchestrator/src/fleet/config.rs`
- `orchestrator/src/db/trajectory_queries.rs`
- `orchestrator/src/fleet/escalation.rs`
- `orchestrator/src/fleet/router.rs`
- `orchestrator/src/live_status.rs` (optional handoff note phrasing)
- `orchestrator/src/fleet/tests.rs`
- `fleet.json` / `fleet.example.json`

---

## 1. Motivation & Live Evidence

During Terminal-Bench 2.0 `hard` (`n=1`, `jobs/tb2-hard-auto-n1-part2`), two distinct failure patterns surfaced once tier-eviction was fixed (`3c73126`, `1245455`):

1. **Single-family blind spot (`make-mips-interpreter`, Steps 87–124):**  
   `GLM-5.3-EXL3` stayed stuck in the same incomplete heredoc continuation prompt for **37 consecutive turns** until hitting the 4-hour cap. Because both `GLM-5.3-Flash` and `GLM-5.3-EXL3` belong to the GLM-5.3 lineage and `tensorfold-glm53` is the sole `Heavy` backend, the orchestrator had no second frontier model family (e.g. **DeepSeek 1214**) to break the local minimum.
2. **Why simply adding a second `Heavy` backend today is NOT enough (KV-thrash trap):**  
   In `router.rs:595-615` (`3c73126`), whenever `break_sticky_affinity == true`, Pass A (`primary_allow_prev = false`) immediately filters out `previous_sticky` (`&b.id != prev`). If two `Heavy` backends (`tensorfold-glm53` and `tensorfold-deepseek-1214`) are both enabled:
   - Turn 1 (stalled): routes to `GLM-5.3-EXL3`
   - Turn 2 (still stalled): Pass A evicts `GLM-5.3-EXL3` → routes to `DeepSeek-1214` (cold prefill!)
   - Turn 3 (still stalled): Pass A evicts `DeepSeek-1214` → routes back to `GLM-5.3-EXL3` (cold prefill!)  
   That creates a **1-for-1 Heavy↔Heavy ping-pong** that thrashes both KV caches and prevents either frontier model from executing a 2–3 step recovery plan.

---

## 2. Design Goals & Invariants

1. **Escalate upward cleanly:** A lower-tier backend (`Fast`/`Coder`/`Agent`) that stalls still breaks sticky affinity immediately to enter `Heavy`.
2. **Prefer a different lineage when entering `Heavy` if available:** If `GLM-5.3-Flash` (lineage `"glm"`) is what stalled and two `Heavy` backends are idle (`GLM-5.3-EXL3` = `"glm"`, `DeepSeek-1214` = `"deepseek"`), prefer `"deepseek"` or let `time_score` pick with a cross-lineage tiebreak (configurable; see §4.4).
3. **Heavy dwell window before lateral swap (no 1-turn Heavy ping-pong):** Once a conversation is already on a `Heavy` backend, **stay on that same `Heavy` backend** while `stalls_on_current_backend < HEAVY_CROSS_FAMILY_SWAP_STALLS` (default: `3`). This preserves warm KV prefix cache and gives the model 2–3 consecutive turns to carry out a multi-step recovery.
4. **Cross-family lateral handoff when `Heavy` #1 itself stalls:** Once `stalls_on_current_backend >= HEAVY_CROSS_FAMILY_SWAP_STALLS` on the current `Heavy` backend, **swap laterally to a `Heavy` backend from a different model lineage** (`b.effective_lineage() != prev_lineage`), e.g. `"glm"` → `"deepseek"`, or vice versa.
5. **Automatic counter reset on swap:** Because the counter counts trailing stalled turns on the **same `judged_backend_id`**, switching to `DeepSeek-1214` resets `stalls_on_current_backend` to `0`, giving `DeepSeek-1214` its own clean `N`-turn warm-KV window before ever swapping back.
6. **Never downgrade to escape a `Heavy` backend:** If the other `Heavy` family is busy (`max_in_flight` reached), unhealthy, KV-incompatible, or endpoint-incompatible (e.g., Anthropic `/v1/messages` with `supports_anthropic_messages: false`), stay on the current `Heavy` backend rather than downgrading to `Flash`/`Coder`. Only fall back below `Heavy` if **no** `Heavy` backend is usable.
7. **Immediate release back to fast tiers when the stall clears:** When the judge stops signaling a stall/escalation, `evaluate_escalation` drops back to the base role (`Fast`/`Coder`/`Agent`) immediately so single-threaded `Heavy` backends (`max_in_flight: 1`) stay free.

---

## 3. Config-Driven Lineage (`orchestrator/src/fleet/config.rs`)

Do **not** hardcode new model names into the `ModelFamily` Rust enum. Adding or swapping frontier models should be a `fleet.json`-only change with zero code edits.

### 3.1 Add Optional `lineage: Option<String>` to `BackendConfig`

In `orchestrator/src/fleet/config.rs` (`BackendConfig`):

- Add an optional freeform field:
  ```rust
  /// Optional provider/model lineage tag used for cross-family escalation
  /// (e.g. "glm", "deepseek", "qwen", "kimi"). Case-insensitive.
  /// If omitted, derived automatically from `family` or the leading vendor
  /// token of `model`, falling back to `id`.
  #[serde(default)]
  pub lineage: Option<String>,
  ```
- Add `BackendConfig::effective_lineage(&self) -> String`:
  1. If `self.lineage` is `Some(s)` and non-empty after trimming -> `s.trim().to_ascii_lowercase()`.
  2. Else if `self.family` is set and not `Generic` -> normalize the leading alphabetic prefix of `family.as_str()` (e.g. `"glm53_flash"` / `"glm53"` -> `"glm"`, `"deepseek_v41_flash"` -> `"deepseek"`, `"qwen4"` -> `"qwen"`).
  3. Else -> extract the leading alphabetic prefix of the last path segment of `self.model` (e.g. `"deepseek-ai/DeepSeek-1214"` -> `"deepseek"`, `"zai-org/GLM-5.3"` -> `"glm"`), falling back to `self.id.to_ascii_lowercase()` if none exists.

This guarantees:
- Zero Rust enum churn when adding any future model (`DeepSeek-1214`, `Qwen-5`, `Kimi`, etc.).
- Operators can explicitly override lineage in `fleet.json` whenever two backends share weights/priors or should be treated as distinct.

### 3.2 Environment Tunable

Add an env-overridable threshold (read alongside `FleetTuning` or in `escalation.rs`):
- **`HEAVY_CROSS_FAMILY_SWAP_STALLS`** (default: `3`, clamped to `>= 1`) — number of consecutive trailing `stalled`/`errored` post-turn judgments on the **same `Heavy` backend** before triggering a cross-family `Heavy` swap.

### 3.3 `fleet.json` Example Entry

```json
{
  "id": "tensorfold-ds1214",
  "kind": "tensorfold",
  "base_url": "http://<host>:<port>/v1",
  "api_key": "local",
  "model": "DeepSeek-1214",
  "aliases": ["ds1214", "deepseek-1214"],
  "lineage": "deepseek",
  "roles": ["heavy"],
  "prefix_mode": "strict",
  "max_model_len": 262144,
  "max_prompt_len_fraction": 0.75,
  "max_in_flight": 1,
  "supports_anthropic_messages": false,
  "enabled": true
}
```

---

## 4. Detailed Orchestrator Changes

### 4.1 Per-Backend Trailing Stall Counter (`orchestrator/src/db/trajectory_queries.rs`)

In `parse_trajectory_signals(events: &[(String, serde_json::Value)])` (`trajectory_queries.rs:265-430`), `events` are ordered **newest-first**.

Add two fields to `TrajectorySignals` (`fleet/escalation.rs`):
```rust
/// Trailing consecutive `stalled` or `errored` post-turn judgments on the
/// most recently judged backend (`last_judged_backend_id`). Resets to 0 on
/// any healthy/progressed turn or when the backend changes.
#[serde(default)]
pub stalls_on_current_backend: u32,
/// Backend ID from the most recent `typesafe_post_turn_judgment` event.
#[serde(default)]
pub last_judged_backend_id: Option<String>,
```

Populate them inside the existing `if event_type == "typesafe_post_turn_judgment"` block (`trajectory_queries.rs:311-368`):
- Track `backend_stall_streak_open = true` and `streak_backend_id: Option<String> = None`.
- On each `typesafe_post_turn_judgment` while `backend_stall_streak_open`:
  - Read `backend_id` from `metadata.get("judged_backend_id").or_else(|| metadata.pointer("/payload/judged_backend_id"))`.
  - Read `outcome` from `turn_outcome`.
  - Ignore `intermediate_tool_hop` (do not increment and do not break the streak).
  - Record `last_judged_backend_id` from the first non-empty `backend_id` seen.
  - If `matches!(outcome, "stalled" | "errored")`:
    - If `streak_backend_id` is `None`, set it to `backend_id` and increment `stalls_on_current_backend`.
    - Else if `streak_backend_id == backend_id`, increment `stalls_on_current_backend`.
    - Else (`backend_id` changed — a previous handoff happened), close `backend_stall_streak_open = false`.
  - Else (`progressed`, `completed_task`, `answered_question`, etc.), close `backend_stall_streak_open = false`.

> **Compatibility note:** Existing `failed_escalation` stays intact for lower-tier escalations (e.g. `Fast`/`Coder` -> `Heavy`).

### 4.2 Escalation Policy (`orchestrator/src/fleet/escalation.rs`)

Add two explicit fields to `EscalationDecision`:
```rust
/// True when the current Heavy backend has stalled for at least
/// `HEAVY_CROSS_FAMILY_SWAP_STALLS` consecutive turns and the router should
/// swap laterally to a Heavy backend from a different model lineage.
pub prefer_different_family: bool,
/// True when escalation is staying at the same tier (already Heavy) and
/// within the dwell window — router should KEEP `previous_sticky` if it
/// already satisfies `role` (preserving KV cache) instead of evicting it.
pub preserve_same_tier_sticky: bool,
```

In `evaluate_escalation(...)`:
- Compute `swap_threshold = heavy_cross_family_swap_stalls()` (default `3`).
- When `role == FleetRole::Heavy && escalated`:
  - If `signals.stalls_on_current_backend >= swap_threshold`:
    - `prefer_different_family = true`
    - `preserve_same_tier_sticky = false`
    - `break_sticky_affinity = true`
    - Append `"heavy_cross_family_swap"` to `reasons`.
  - Else:
    - `prefer_different_family = false`
    - `preserve_same_tier_sticky = true` (if `previous_sticky` is **already** a `Heavy` backend, keep it warm; if `previous_sticky` is a **lower-tier** backend like `Flash`, `tier_rank` floor still moves it up to `Heavy`!).

### 4.3 Router Selection (`orchestrator/src/fleet/router.rs`)

In `FleetRouter::resolve(...)` (`router.rs:530-636`):

Look up `prev_backend: Option<&BackendConfig>` for `previous_sticky` (when `sticky[tid]` exists).

When selecting within the primary tier-floor loop (`role.tier_rank() >= escalation.role.tier_rank()`):

1. **Case 1 — Cross-family swap (`escalation.prefer_different_family == true`):**
   Run ordered candidate preference passes while holding `role.tier_rank() >= tier_floor`:
   - **Pass 1 (distinct lineage):** `b.effective_lineage() != prev_lineage` (e.g., `"glm"` → `"deepseek"`).
   - **Pass 2 (different backend, same lineage):** `&b.id != prev_id` (if another Heavy backend exists in the same lineage).
   - **Pass 3 (retain `previous_sticky` at `Heavy`):** allow `prev_id` — **never** downgrade below `Heavy` just because the sibling Heavy backend is busy/unhealthy/endpoint-incompatible.
2. **Case 2 — Heavy dwell (`escalation.preserve_same_tier_sticky == true`):**
   - If `prev_backend` already satisfies the current `role` (`prev_backend.roles.contains(role)` and is healthy, endpoint-compatible, KV-fit, and not at capacity), **keep `candidates` unfiltered** so `time_score` naturally prefers the warm `Heavy` backend (`cached_prefix_tokens > 0`) instead of evicting it after 1 turn!
   - If `prev_backend` does **not** advertise `role` (e.g., `prev_backend` is `Flash` and `role` is `Heavy`), `candidates` naturally excludes `Flash` anyway and routes upward to `Heavy`.
3. **Case 3 — Non-Heavy escalation (existing behavior unchanged):**
   - Keep the existing `primary_allow_prev in [false, true]` two-pass loop from `3c73126`.

#### 4.4 Optional Tiebreak on Initial Entry to `Heavy`
When escalating upward from a lower tier (e.g., `GLM-5.3-Flash`, lineage `"glm"`) to `Heavy` with two idle `Heavy` backends (`"glm"` and `"deepseek"`):
- Preferring `b.effective_lineage() != prev_lineage` on initial entry to `Heavy` immediately introduces a fresh family on the first escalation (and if the second Heavy backend later stalls for `N` turns, Pass 1 swaps cleanly to the first).
- If the cross-lineage Heavy backend is busy (`max_in_flight: 1`), it naturally falls through to the other Heavy backend with zero wait.

### 4.5 Handoff Note (`handlers/chat_completions.rs` & `handlers/anthropic_messages.rs`)

`chat_completions.rs:409-419` already injects a strict-prefix-safe 1-line escalation note into the latest user turn via `crate::live_status::format_escalation_note(...)` when `target.escalation.escalated && target.escalation.break_sticky_affinity`:
- When `target.escalation.prefer_different_family` is `true` (and `target.backend.id != prev_id`), include a concise cross-family cue in `format_escalation_note`, e.g.:
  `"[agentic-os] Cross-family handoff after repeated stalls on prior model; step back and try a different recovery approach."`
- Since the receiving `Heavy` backend's KV cache is cold on a swap anyway, appending this 1-line tail to the latest user turn has zero KV-cache penalty and reduces the chance of the new family imitating the stuck pattern in prior assistant turns.
- When staying on the same `Heavy` backend during dwell (`preserve_same_tier_sticky` and `&target.backend.id == prev_id`), **do not** mutate prior turns (only emit the note on actual backend switches or initial escalation).

---

## 5. Companion Prerequisite (Non-Native-Tool Harnesses)

Separately from cross-family Heavy routing, our Postgres audit after `61d3cb9` showed that **68% (`158/233`)** of normal `terminus-2` turns were scored `turn_outcome = "stalled"` by the post-turn judge because `terminus-2` encodes shell commands as plain JSON text rather than native OpenAI `tool_calls` (so the judge did not classify them as `intermediate_tool_hop`).

- **Impact on this spec:** On native tool-calling harnesses (`claude-code`, `opencode`, `tau2-bench`), `intermediate_tool_hop` is already excluded from `stalls_on_current_backend`, so this spec works cleanly out of the box.
- **For text-encoded command harnesses (`terminus-2`):** Consider a small follow-up in `typesafe_judge/state_builder.rs` (or `post_turn_questions`) so assistant responses containing structured pending commands with `"task_complete": false` are recognized as in-progress hops rather than terminal `stalled` turns — otherwise any multi-step `terminus-2` run will hit `stalls_on_current_backend >= 3` even when making steady forward progress.

---

## 6. Required Unit Tests

### In `orchestrator/src/db/trajectory_queries.rs`:
1. **`counts_consecutive_stalls_on_same_backend`** — 3 trailing `stalled` judgments with `judged_backend_id = "tensorfold-glm53"` -> `stalls_on_current_backend == 3`, `last_judged_backend_id == Some("tensorfold-glm53")`.
2. **`resets_backend_stall_count_on_backend_change`** — newest 1 `stalled` on `tensorfold-ds1214` followed by 3 `stalled` on `tensorfold-glm53` -> `stalls_on_current_backend == 1`.
3. **`resets_backend_stall_count_on_progressed_turn`** — newest `progressed` on `tensorfold-glm53` followed by 3 `stalled` -> `stalls_on_current_backend == 0`.
4. **`ignores_intermediate_tool_hop_in_backend_stall_count`** — `stalled`, `intermediate_tool_hop`, `stalled` on `tensorfold-glm53` -> `stalls_on_current_backend == 2`.

### In `orchestrator/src/fleet/tests.rs`:
5. **`heavy_dwell_keeps_warm_heavy_backend_below_swap_threshold`** — Fleet has `Flash` (`glm`), `GLM-5.3-EXL3` (`glm`, Heavy), `DeepSeek-1214` (`deepseek`, Heavy). Once on `GLM-5.3-EXL3`, stalls `1` and `2` **stay on `GLM-5.3-EXL3`** (no 1-for-1 ping-pong; `cached_prefix_tokens > 0`).
6. **`heavy_swaps_cross_family_at_swap_threshold`** — On stall `3` on `GLM-5.3-EXL3` (`stalls_on_current_backend == 3`), routes laterally to `DeepSeek-1214` (`reason` contains `"heavy_cross_family_swap"`).
7. **`heavy_swaps_back_after_second_family_stalls_threshold`** — After `DeepSeek-1214` itself logs `3` stalls, swaps laterally back to `GLM-5.3-EXL3`.
8. **`heavy_swap_stays_on_current_heavy_if_other_family_busy_or_unhealthy`** — At stall `3`, `DeepSeek-1214` has `in_flight == 1` (`max_in_flight: 1`) or open circuit -> stays on `GLM-5.3-EXL3`, **does NOT downgrade to `Flash`**.
9. **`heavy_releases_immediately_when_stall_clears`** — Next turn has `assistant_stalled = false` and `stalls_on_current_backend == 0` -> drops straight back to `Flash`/`Coder`.
10. **`initial_escalation_from_glm_flash_prefers_cross_lineage_heavy`** — Starting sticky on `GLM-5.3-Flash` (`"glm"`), when both a `"glm"` Heavy backend and a `"deepseek"` Heavy backend are idle, initial escalation prefers `"deepseek"`.
11. **`effective_lineage_uses_config_override_or_inferred_prefix`** — Explicit `lineage: Some("custom")` wins; omitted `lineage` derives `"glm"` from `GLM-5.3-Flash`/`glm53` and `"deepseek"` from `deepseek-ai/DeepSeek-1214` without any enum variant.

---

## 7. Verification Plan

1. Run unit test suite:
   ```bash
   cargo test --manifest-path /archive/agentic-os/orchestrator/Cargo.toml --lib
   ```
2. Add the second `Heavy` backend to `/archive/agentic-os/fleet.json` and rebuild:
   ```bash
   cd /archive/agentic-os && docker compose up -d --build orchestrator
   ```
3. Re-run `make-mips-interpreter` and `extract-moves-from-video` from `/archive/dev/benchmarks` and confirm in `trajectory.json` + `agentstack_capture`:
   - Heavy turns dwell for 3 turns on one family (preserving KV cache) instead of thrashing every turn.
   - Persistent stalls hand off cleanly between `GLM-5.3-EXL3` and `DeepSeek-1214`.
   - Resolved stalls immediately drop back to `GLM-5.3-Flash` / `Qwen4-35B-FP8`.
