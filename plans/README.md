# Plans & Roadmap Index

Current status of design plans and specs in `/archive/agentic-os/plans/`.

## Active Priorities (Lean-Stack Swarm Direction)

The ultimate goal of `agentic-os` is **fire-and-forget orchestration of autonomous coding swarms** on a shared local GPU fleet — proving that judge-guided routing, peer switching, and honesty guardrails outperform solo models both single-threaded (`n=1`) and under multi-worker swarm concurrency (`n=2..4+`).

1. **Frozen-commit single-stream baseline (`n=1`)** (in `/archive/dev/benchmarks`):
   - **Terminal-Bench 2.0 `hard` (30 tasks, `n=1`, 2h/task):** validate PR #18 bounded-unblock escalation + PR #19 closed-loop scope-creep nudges on `4e08422`.
   - **Native-tool harness (`omp`) & ablations:** run `omp` (native `tool_calls`, `--no-pty`) on TB2 `hard`, **SWE-bench Verified**, and **τ²-bench** (`telecom`/`airline`/`retail`), comparing `auto` against solo `GLM-5.3-Flash` and solo `Qwen4-35B-FP8` to measure the real sum-of-its-parts delta.
2. **Swarm concurrency validation (`n=2..4+`):**
   - Once the `n=1` baseline is established, step up concurrent workers (`-n 2`, `-n 4`) to validate swarm session isolation (`x-agent-id` / `x-conversation-id`), time-based peer load balancing (`GLM-5.3-Flash` + `Qwen4-35B-FP8`), bounded Heavy sharing (`max_in_flight: 1`), and `429 Retry-After` admission without cross-worker starvation or accuracy degradation.
3. **OpenJev calibration & fallback promotion:**
   - Use paired `typesafe` vs `openjev` rows in `agentstack_capture.typesafe_judgments` to promote local OpenJev as a live fallback when hosted TypeSafe Jev times out/errors — and eventually primary local judge for high-concurrency swarms.
4. **Non-native-tool harness compatibility & tool hygiene:**
   - Ensure text-encoded command harnesses (e.g., `terminus-2`) aren't falsely marked `stalled` on normal mid-task hops by the post-turn judge.
   - Harden `tool_mediation/shell.rs` + harness hooks against wasteful bash `sleep` polling and non-canonical `cat`/`sed`/`grep` fallbacks.
5. **Scope-drift parity on non-streaming completions:**
   - `ScopeDriftWatchdog` (`spawn_scope_drift_persistence`) currently runs on streaming completions; mirror onto non-streaming paths if needed.

---

## Plan & Spec Inventory

| File | Status | Notes |
| --- | --- | --- |
| [fix-escalation-tier-eviction.md](fix-escalation-tier-eviction.md) | **Shipped** (`3c73126`, `1245455`, extended by PR #18 `9a1c8ed`–`ee8bc37`) | Fixed Heavy↔Flash ping-pong; PR #18 layered +1 tier cap, same-tier peer switching (`glm205 ↔ qwen4-35b`), 1-turn Heavy dwell + 2-turn cooldown, and 2-stall Critic cap on top. |
| [cross-family-heavy-escalation.md](cross-family-heavy-escalation.md) | **Deferred (On Hold)** | Config-driven `lineage` lateral swap across multiple `Heavy` backends. Deferred while focusing on the lean fast fleet (`Flash` + `Qwen4`); ready to pick up if a second Heavy backend is added later. |
| [context-optimization.md](context-optimization.md) | **Historical / Shipped** | Early Phase 1–3 context caching, RRF time decay, and summary hierarchy (completed; Qdrant/summarizer are now optional outside the lean Compose stack). |
| [next-phases.md](next-phases.md) | **Historical / Mostly Shipped** | Early Phase 4–6 layered memory policy, evidence promotion, and metrics (Phases 4–5 and core metrics shipped; kept for historical reference). |
