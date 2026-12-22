# Spec: Prevent Tier Downgrade on Repeated Escalation (`break_sticky_affinity` Tier-Eviction Bug)

**Status:** Implemented (`3c73126`, `1245455`; extended by PR #18 bounded-unblock escalation `9a1c8ed`–`ee8bc37`)  
**Scope:** `orchestrator/src/fleet/router.rs`, `orchestrator/src/fleet/tests.rs`  
**Observed in:** Terminal-Bench 2.0 Hard (`n=1`, `jobs/tb2-hard-auto-n1/extract-moves-from-video__swnzp8s`, Steps 101–109, 2026-12-21)

---

## 1. Problem Statement

When a trajectory stays in an escalated state across consecutive turns (for example, both TypeSafe Jev and OpenJev continuously vote `assistant_stalled = true` -> `escalate_stalled`), the fleet router **ping-pongs 1-for-1 between the sole `Heavy` backend and a weaker `Agent`/`Coder`/`Fast` backend on every turn** instead of keeping the `Heavy` backend on the problem until the stall clears.

### Live Evidence (`extract-moves-from-video`, Steps 101–109)

In `agentstack_capture.typesafe_judgments` (`22:15:22`–`22:28:42` UTC), **both `typesafe` and `openjev` voted `escalate_stalled` (`assistant_stalled = true`) on every turn**. Neither judge requested a downgrade. Despite that, routing alternated every single turn:

```text
Step 101: GLM-5.3-EXL3  (Heavy) -> C-c + printf quit
Step 102: GLM-5.3-Flash (Fast)  -> C-c
Step 103: GLM-5.3-EXL3  (Heavy) -> C-z
Step 104: GLM-5.3-Flash (Fast)  -> C-c
Step 105: GLM-5.3-EXL3  (Heavy) -> C-c\n
Step 106: GLM-5.3-Flash (Fast)  -> C-d
Step 107: GLM-5.3-EXL3  (Heavy) -> C-\  (SIGQUIT)
Step 108: GLM-5.3-Flash (Fast)  -> []   (no-op)
Step 109: GLM-5.3-EXL3  (Heavy) -> C-c
```

### Impact
1. **Broken multi-step recovery:** The `Heavy` model (`GLM-5.3-EXL3`) never gets two consecutive turns to follow through on a recovery strategy (e.g., `C-z` followed by `kill -9 %1`).
2. **Regression on every even turn:** The weaker tier immediately reverts to the same failed action that triggered the stall.
3. **KV-cache thrashing:** Every turn hops between `tensorfold-glm53` and `tensorfold-glm205`, invalidating prefix cache continuity and paying full prefill latency (~2.5 min per `EXL3` turn).

---

## 2. Root Cause

In `orchestrator/src/fleet/escalation.rs` (`evaluate_escalation`), active stall/loop signals (`assistant_stalled`, `degenerate_loops`, `repeated_tool_calls`, `consecutive_tool_errors`, `failed_escalation`, `not_accomplished_streak >= 2`) set:
- `role = FleetRole::Heavy` (escalated from `Agent`/`Coder`), and
- `break_sticky_affinity = true`.

In `orchestrator/src/fleet/router.rs`:

1. **Lines 530–534:** `previous_sticky` is loaded whenever `escalation.break_sticky_affinity` is `true`.
2. **Lines 546–592 (primary tier-floor loop):**
   - On **Turn N** (`previous_sticky = tensorfold-glm205` / Flash), `role = Heavy` matches `tensorfold-glm53` (`!= previous_sticky`), selects `tensorfold-glm53`, and writes `sticky[tid] = tensorfold-glm53`.
   - On **Turn N+1** (still `assistant_stalled = true`), `previous_sticky` is now `tensorfold-glm53` — the **only** backend advertising `FleetRole::Heavy`.
   - At lines 582–592, filtering `&b.id != prev` makes `non_prev` empty. The loop executes `continue` expecting a higher tier in `fallback_order()`, finds none (`Heavy` has `tier_rank() == 3`, the maximum), and exits with `chosen = None`.
3. **Lines 638–669 (first fallback loop):**
   ```rust
   for require_non_prev in [true, false] {
       for role in escalation.role.fallback_order() {
           ...
           && (!require_non_prev
               || previous_sticky.as_ref().is_none_or(|prev| &backend.id != prev))
       }
   }
   ```
   Because `require_non_prev` is the **outer** loop and `Heavy::fallback_order()` is `&[Heavy, Agent, Coder, Fast]`:
   - Pass 1 (`require_non_prev = true`, `role = Heavy`) skips `tensorfold-glm53` again.
   - Pass 1 (`require_non_prev = true`, `role = Agent`) matches `tensorfold-glm205` (`GLM-5.3-Flash`) and **returns immediately** — downgrading from rank 3 (`Heavy`) to rank 2/1/0 (`Flash`) solely to avoid `previous_sticky`.
   - Pass 2 (`require_non_prev = false`) is never reached.
4. On **Turn N+2**, `previous_sticky` is `tensorfold-glm205` again, so the primary loop escalates back to `tensorfold-glm53` — locking into an indefinite 1-for-1 ping-pong.

---

## 3. Desired Behavior & Invariants

`break_sticky_affinity` should escape a stuck backend **upward or laterally**, never **downward**:

1. **Escalate up when possible:** When `previous_sticky` is at a lower tier (e.g., `Flash`/`Coder`/`Agent`), escalation moves off `previous_sticky` onto a higher tier (`Heavy`).
2. **Move laterally if a sibling exists at `>= escalation.role.tier_rank()`:** If multiple healthy, endpoint-compatible, non-saturated backends exist at `tier >= escalation.role.tier_rank()`, prefer one that is `!= previous_sticky` (preserves stuck-backend escape across sibling backends).
3. **Never downgrade solely to evict `previous_sticky`:** If no `!= previous_sticky` backend is available at `tier >= escalation.role.tier_rank()`, **retain `previous_sticky` at `tier >= escalation.role.tier_rank()`** (preserving its warm KV cache and `time_score` selection) instead of dropping to a lower tier.
4. **Still fall back when `Heavy` is genuinely unavailable:** If `tensorfold-glm53` is unhealthy (circuit open), at capacity (`max_in_flight: 1` occupied by another request), fails KV prompt fit, or does not support the endpoint (e.g., Anthropic `/v1/messages` with `supports_anthropic_messages: false`), fallback to lower tiers MUST continue to work as before.
5. **Immediate return to fast tiers once the stall resolves (protecting single-threaded `Heavy`):** When the judge/signals clear (`assistant_stalled = false`, no active escalation), `evaluate_escalation` returns the normal base role (`Fast`/`Coder`/`Agent`), immediately releasing the single-threaded `Heavy` backend (`tensorfold-glm53`, `max_in_flight: 1`).

### Non-Goals
- **No unconditional Heavy cooldown/pinning:** Do not force turns onto `Heavy` after the judge clears the stall, to avoid queueing on single-threaded `tensorfold-glm53`.
- **No changes to `evaluate_escalation` thresholds or judge prompts:** TypeSafe Jev and OpenJev already agree accurately on stall detection.

---

## 4. Proposed Implementation (`orchestrator/src/fleet/router.rs`)

### Precedence Order in `resolve()`

When `escalation.break_sticky_affinity && escalation.escalated`, evaluate candidate selection in strict priority order:

1. **Pass A — Tier floor (`role.tier_rank() >= escalation.role.tier_rank()`), endpoint-compatible, `backend.id != previous_sticky`** (existing primary loop behavior).
2. **Pass B — Tier floor (`role.tier_rank() >= escalation.role.tier_rank()`), endpoint-compatible, allowing `previous_sticky`** *(NEW — prevents downgrading when `previous_sticky` is the sole available backend at the escalated tier, e.g., `tensorfold-glm53`)*. Use the same `time_score` selection and record `selected_score_seconds` cleanly.
3. **Pass C — Relaxed tier floor (`role.tier_rank() < escalation.role.tier_rank()`), endpoint-compatible** (only reached when NO backend at `>= escalation.role.tier_rank()` is healthy/compatible/under capacity). Prefer `non_prev` per role (`for role in fallback_order() { prefer non_prev, else allow prev }`) so a tier downgrade is never preferred over staying at a higher fallback tier.
4. **Pass D — Endpoint-relaxed fallback** (existing final fallback, unchanged).

### Minimal Code Structure

Refactor the primary loop (`router.rs:546-635`) into a small helper or two-pass loop over `allow_prev in [false, true]` **while still enforcing `role.tier_rank() >= escalation.role.tier_rank()`**:

```rust
let allow_prev_passes: &[bool] = if previous_sticky.is_some() {
    &[false, true]
} else {
    &[true]
};

'primary: for &allow_prev in allow_prev_passes {
    for role in escalation.role.fallback_order() {
        if escalation.break_sticky_affinity
            && escalation.escalated
            && role.tier_rank() < escalation.role.tier_rank()
        {
            continue;
        }
        let candidates: Vec<&BackendConfig> = /* existing health/endpoint/kv/capacity filter */;
        if candidates.is_empty() {
            continue;
        }
        let pool: Vec<&BackendConfig> = if !allow_prev {
            if let Some(ref prev) = previous_sticky {
                let non_prev: Vec<&BackendConfig> = candidates
                    .iter()
                    .copied()
                    .filter(|b| &b.id != prev)
                    .collect();
                if non_prev.is_empty() {
                    continue;
                }
                non_prev
            } else {
                candidates
            }
        } else {
            candidates
        };

        // Existing time_score selection -> chosen = Some(selected); break 'primary;
    }
}
```

And in the first relaxed-tier fallback (`router.rs:638-669`), flip loop nesting so **role priority beats `require_non_prev`** (matching Pass D at lines 671–699):

```rust
for role in escalation.role.fallback_order() {
    let candidates = /* healthy, endpoint-compatible, kv-fit, !at_capacity */;
    if candidates.is_empty() {
        continue;
    }
    let pool = match previous_sticky.as_ref() {
        Some(prev) => {
            let non_prev: Vec<_> = candidates.iter().copied().filter(|b| &b.id != prev).collect();
            if non_prev.is_empty() { candidates } else { non_prev }
        }
        None => candidates,
    };
    if let Some(best) = pool.into_iter().min_by_key(|b| in_flight.get(&b.id).copied().unwrap_or(0)) {
        return Some(best);
    }
}
```

Also ensure `capacity_blocked` and `unhealthy_or_unfit` do not accumulate duplicate entries across the two `allow_prev` passes (already guarded by `!vec.contains(&backend.id)`).

### Selection Reason / Observability
- Keep `selection_reason` clear: if Pass B keeps `previous_sticky` at the escalated tier, `sticky_preserved` or `role_match` (with `escalation.escalated == true` and `escalation.reason` preserved) makes it obvious in routing logs and `agentstack_capture` that the conversation stayed on `Heavy` rather than bouncing.

---

## 5. Required Unit Tests (`orchestrator/src/fleet/tests.rs`)

Add targeted unit tests covering:

1. **`test_repeated_stall_escalation_stays_on_sole_heavy_backend`**
   - Fleet: `Flash` (`Fast`/`Coder`/`Agent`) + sole `Heavy` (`tensorfold-glm53`).
   - Turn 1: sticky on `Flash`, `assistant_stalled = true` -> routes to `Heavy`.
   - Turn 2: sticky now on `Heavy`, `assistant_stalled = true` -> **MUST stay on `Heavy`** (must NOT downgrade to `Flash`), and `cached_prefix_tokens > 0` (KV cache preserved).
   - Turn 3: `assistant_stalled = false` (stall cleared) -> drops back to `Flash`/`Coder` immediately.
2. **`test_repeated_escalation_switches_between_sibling_heavy_backends`**
   - Fleet: `Flash` + two `Heavy` backends (`heavy-a`, `heavy-b`).
   - Turn 1: escalates `Flash` -> `heavy-a`.
   - Turn 2: still stalled -> switches laterally to `heavy-b` (`!= previous_sticky`) without downgrading.
3. **`test_repeated_escalation_falls_back_when_sole_heavy_is_busy_or_unhealthy`**
   - Fleet: `Flash` + sole `Heavy` (`max_in_flight: 1`).
   - Turn 2: `Heavy` has `in_flight == 1` (or circuit open) -> falls back cleanly to `Agent`/`Coder`/`Flash` instead of returning 429/error.
4. **`test_repeated_escalation_anthropic_endpoint_skips_openai_only_heavy`**
   - Fleet: `Flash` (`supports_anthropic_messages: true`) + `Heavy` (`supports_anthropic_messages: false`).
   - Anthropic `/v1/messages` request with `assistant_stalled = true` -> does not pick incompatible `Heavy` backend; falls back cleanly to endpoint-compatible tier.

---

## 6. Verification Plan

1. Run Rust unit tests:
   ```bash
   cargo test --manifest-path /archive/agentic-os/orchestrator/Cargo.toml --lib
   ```
2. Rebuild and restart `agentic-os-orchestrator` (after current baseline benchmark finishes, to keep before/after runs cleanly separated):
   ```bash
   cd /archive/agentic-os && docker compose up -d --build orchestrator
   ```
3. Re-run `extract-moves-from-video` (and/or full `configs/terminus2-hard-n1.yaml`) from `/archive/dev/benchmarks` and verify in `trajectory.json` + `agentstack_capture.typesafe_judgments`:
   - Consecutive `escalate_stalled` turns stay on `GLM-5.3-EXL3` with high KV-cache hit rate.
   - Immediately following a non-stalled turn, routing returns to `GLM-5.3-Flash` / `Qwen4-35B-FP8`.
