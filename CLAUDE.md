# Project: agentic-os

A lean, local-first Rust control plane built to **manage autonomous multi-agent coding swarms** on a shared local LLM fleet (`fleet.json`). Sits between coding harnesses and swarm workers (`omp`, Claude Code, `opencode`, `terminus-2`) and local inference backends so concurrent agents stay isolated, fast peers carry normal throughput, scarce Heavy/Critic specialists act as bounded unblocks, and independent judges (`TypeSafe Jev` + local `OpenJev` shadow) + closed-loop guardrails keep unattended workers honest.

## Architecture

```text
Swarm Workers & Harnesses (omp / Claude Code / opencode / terminus-2)
  -> Rust Orchestrator (:8088, host network)
     -> Direct Fleet Backends (fleet.json: fast peers + bounded Heavy/Critic specialists)
     -> Postgres (:5432: agentstack memory/trajectories + agentstack_capture raw HTTP/judgments)
     -> Optional TypeSafe Jev + parallel local OpenJev shadow (:3000)
     -> Optional Qdrant / LiteLLM / Summarizer (not in default compose.yaml)
```

The orchestrator is the "brain stem." Models are interchangeable compute units.

## Code Layout

`orchestrator/src/` — Modular Rust crate layout:

| Module | Responsibility |
|--------|---------------|
| `main.rs`, `app_router.rs`, `startup/` | Entry point, Axum router, env/config/runtime init, single-writer lock |
| `fleet/` | Direct multi-backend router (`router.rs`, `config.rs`, `escalation.rs`, `adapter.rs`, `tests.rs`) — role tiers, time-based load & KV-affinity scoring, bounded-unblock escalation (+1 tier cap, same-tier peer switch before Heavy, 1-turn Heavy dwell + 2-turn cooldown, Critic cap after 2 stalled Heavy turns), circuit breakers, KV guards |
| `handlers/` | Model proxy endpoints (`chat_completions.rs`, `anthropic_messages.rs`), streaming & non-streaming dispatch, SSE persistence, closed-loop tail nudges (validation gate, escalation handoff, scope-creep correction) |
| `routes/` | Control-plane & observability routes (`health.rs`, `observability.rs`, `tools.rs`, `validations.rs`, `sessions.rs`, `checkpoints.rs`, `search.rs`) |
| `live_status.rs` | Live status SSE hub (`/status/live`, `/events/stream`), prefill progress & ETA ticks in reasoning streams |
| `loop_guard.rs` | Mid-stream CoT/text repetition watchdog, empty length-truncation detection, message-history loop signals |
| `history_compaction.rs` | Head+tail clamping of old tool results in message histories (`history-compaction-v1`) |
| `scope_drift.rs` | Mid-stream scope-drift watchdog detecting off-scope file path references (feeds closed-loop scope-creep tail nudge) |
| `health_signals.rs` | Per-lane freshness registry for `/health/signals` (lane traffic, TypeSafe/OpenJev judge lanes) |
| `typesafe_judge/` | Opt-in TypeSafe System One (`Jev`) pre-route & post-turn evaluator (`decision.rs`, `questions.rs`, `state_builder.rs`, `store.rs`) + parallel OpenJev FIFO shadow engine (`openjev_shadow.rs`) |
| `db/` | Postgres schema, migrations, queries, `parse_trajectory_signals` & `parse_routing_state`, context pack builder |
| `context_packing/`, `context_search/`, `context_artifacts/` | Layered context compilation, RRF hybrid recall (Postgres FTS + optional Qdrant), durable artifact promotion |
| `request_classification/`, `orchestration_policy/`, `tool_mediation/` | Deterministic pre-LLM intent/risk classifier, operating envelope derivation, tool shaping & `/tools/authorize` |
| `event_capture/`, `client_capture/`, `execution_feedback/`, `sampling/` | Raw wire capture (`agentstack_capture`), execution events, failure signatures, sampling capture |
| `summarizer/`, `vllm/`, `state/`, `logging.rs` | Optional background session summarizer (disabled in lean stack), vLLM/TensorFold metrics snapshots, app state, JSON logging |

## Running

`compose.yaml` IS the lean direct-fleet stack (Postgres + Orchestrator only, `network_mode: host`). `compose.lean.yaml`, `compose.total-recall.yaml`, and `compose.tracing.yaml` have been removed.

```bash
docker compose up -d --build                           # Build and start lean stack (postgres + orchestrator)
curl -fsS http://localhost:8088/health/ready           # Readiness check
cargo test --manifest-path orchestrator/Cargo.toml --lib  # Run unit tests
```

## Headless Clients Through Orchestrator

Use a clean namespace key (`sk-agent-clean-002` or `sk-agent-clean-001`) for implementation and benchmark runs. Do not use `sk-local-orchestrator`; that namespace contains legacy trajectories.

For **dynamic fleet routing** (recommended — lets the judge and bounded-unblock router select across fast peers and Heavy/Critic), request model `auto` and pass per-session identity headers (`x-agent-repo`, `x-agent-id`, `x-conversation-id`).

For **headless Claude Code** pinned to the orchestrator's Anthropic endpoint:

```bash
ANTHROPIC_BASE_URL=http://localhost:8088 \
ANTHROPIC_AUTH_TOKEN=sk-agent-clean-002 \
ANTHROPIC_API_KEY=sk-agent-clean-002 \
claude -p --model auto --dangerously-skip-permissions \
  --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
  -- 'your prompt here'
```

*(Use `--model opus` only when intentionally pinning the `Heavy` tier; do not set `ANTHROPIC_DEFAULT_*_MODEL` overrides or `--allowedTools` when testing orchestrator tool mediation. Keep `--strict-mcp-config --mcp-config '{"mcpServers":{}}'` unless MCP tools are part of the test, and keep the `--` separator before the prompt.)*

## Tool Mediation Validation Requirement

When validating intent-to-tool mediation, do not prove correctness by forcing `tool_choice` to a specific tool. The orchestrator must classify request intent and expose the narrowed tool menu through the normal `/v1/messages` or `/v1/chat/completions` path. Runtime evidence must come from live orchestrator requests with a broad client-provided tool menu and no forced `tool_choice`, verified against the captured `tool_mediation_decisions` row.

## Key Patterns

- **Auth**: Constant-time Bearer token comparison via `subtle` crate. `API_KEYS=token,ns;token2,ns2` format.
- **Swarm & benchmark isolation**: `x-agent-id` / `x-agent-task`, `x-agent-repo`, and `x-conversation-id` isolate concurrent agents sharing an API key across sessions, sticky KV affinity, and escalation streaks.
- **Two HTTP clients**: `http` (configurable timeout, 900s in `compose.yaml`) and `http_stream` (no timeout for SSE streaming).
- **Prefix modes**: `PREFIX_MODE=strict` (default with `fleet.json`) preserves `system` and `tools` byte-for-byte for backend KV cache hits; dynamic nudges (validation gate, escalation handoff, scope-creep correction) append strictly to the latest user turn. `legacy` enables prompt/context/tool rewriting.
- **Bounded-unblock escalation**: +1 tier/turn cap (except `degenerate_loops >= 2` or operator risk-profile floors), same-tier peer switch (`Coder`/`Agent`) before Heavy, 1 clean Heavy turn steps down with a 2-turn cooldown, and 2 stalled Heavy turns route 1 turn to `Critic` instead of bouncing to Flash.
- **Closed-loop scope-creep guard**: post-turn `flag_scope_creep` + `scope_drift_detected` (`drifted_paths`, capped at 5) inject a 1-line tail nudge on the current tier without escalating, auto-clearing on the next clean turn.
- **Persistence**: `agentstack` (memory/trajectories/routing) + `agentstack_capture` (raw HTTP & paired TypeSafe/OpenJev judgments) in Postgres; migrations in `orchestrator/migrations/` are forward-only and immutable once applied (never edit an existing `V*` migration).
- **Loop guard & live ticks**: Mid-stream `StreamLoopWatchdog` aborts runaway CoT/text loops early; `[agentic-os]` prefill/ETA ticks in reasoning streams are stripped automatically on re-entry.
- **History compaction**: `HISTORY_COMPACTION_ENABLED=true` clamps old oversized tool results head+tail before forwarding.

## Conventions

- **Naming**: `snake_case`
- **Errors**: `anyhow::Error` for opaque, `Result` for propagation
- **Tests**: Inline `#[cfg(test)]` modules with unit tests
- **Commits**: conventional commits only (`feat:`, `fix:`, `chore:`, etc.)
- **Migrations**: forward-only `V<N>__short_name.sql`, never edit applied baselines
- **Proof artifacts**: PR screenshots belong in PR comments (via `pr-proof-assets` prerelease), never committed into the git tree
- **Docker**: `rust:latest` builder + `debian:trixie-slim` runtime (`orchestrator/Dockerfile`)
