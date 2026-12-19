# Project: agentic-os

A local-first agent operating environment — a Rust orchestrator that sits between coding agents (Claude Code, opencode) and local LLM inference backends. Provides persistent memory, semantic recall, and automated context packing.

## Architecture

```
Clients -> Orchestrator -> [PGSQL state + capture, optional Qdrant, direct Fleet backends (TensorFold/vLLM/OpenAI) or LiteLLM] [+ optional TypeSafe Jev / local OpenJev shadow]
```

The orchestrator is the "brain stem." Models are interchangeable compute units.

## Code Layout

`orchestrator/src/` — Modular Rust crate layout:

| Module | Responsibility |
|--------|---------------|
| `main.rs`, `app_router.rs`, `startup/` | Entry point, Axum router, env/config/runtime init, single-writer lock |
| `fleet/` | Direct multi-backend router (`router.rs`, `config.rs`, `escalation.rs`, `adapter.rs`, `tests.rs`) — role tiers, busy-aware sharing, per-conversation affinity, circuit breakers, KV guards |
| `handlers/` | Model proxy endpoints (`chat_completions.rs`, `anthropic_messages.rs`), streaming/non-streaming dispatch, SSE stream persistence |
| `routes/` | Control-plane & observability routes (`health.rs`, `observability.rs`, `tools.rs`, `validations.rs`, `sessions.rs`, `checkpoints.rs`, `search.rs`) |
| `live_status.rs` | Live status SSE hub (`/status/live`, `/events/stream`), prefill progress & ETA ticks in reasoning streams |
| `loop_guard.rs` | Mid-stream CoT/text repetition watchdog, empty length-truncation detection, message-history loop signals |
| `history_compaction.rs` | Head+tail clamping of old tool results in message histories (`history-compaction-v1`) |
| `scope_drift.rs` | Scope-drift watchdog on streaming response content |
| `health_signals.rs` | Per-lane freshness registry for `/health/signals` (lane traffic, judge lanes) |
| `typesafe_judge/` | Opt-in TypeSafe System One (`Jev`) pre-route & post-turn evaluator (`decision.rs`, `questions.rs`, `state_builder.rs`, `store.rs`) + parallel OpenJev FIFO shadow engine (`openjev_shadow.rs`)|
| `db/` | Postgres schema, queries, trajectory queries, context pack builder |
| `context_packing/`, `context_search/`, `context_artifacts/` | Layered context compilation, RRF hybrid recall (Qdrant + Postgres FTS), durable artifact promotion |
| `request_classification/`, `orchestration_policy/`, `tool_mediation/` | Deterministic pre-LLM intent/risk classifier, operating envelope derivation, tool shaping & `/tools/authorize` |
| `event_capture/`, `client_capture/`, `execution_feedback/`, `sampling/` | Raw wire capture (`agentstack_capture`), execution events, failure signatures, sampling capture |
| `summarizer/`, `vllm/`, `state/`, `logging.rs` | Optional background session summarizer, vLLM/TensorFold metrics snapshots, app state, JSON logging |

## Running

```bash
./setup-models.sh                                      # Download embedding/summarizer models (full stack)
docker compose up -d                                   # Start full stack (postgres, qdrant, embedding, litellm, orchestrator)
docker compose -f compose.lean.yaml up -d --build      # Start lean direct-fleet stack (postgres + orchestrator only)
cargo test --manifest-path orchestrator/Cargo.toml --lib  # Run unit tests
```

## Headless Claude Through Orchestrator

Use the clean namespace key when driving Claude Code through the local
orchestrator. Do not use `sk-local-orchestrator` for implementation runs; that
namespace is polluted by prior failed trajectories.

```bash
ANTHROPIC_BASE_URL=http://localhost:8088 \
ANTHROPIC_AUTH_TOKEN=sk-agent-clean-002 \
ANTHROPIC_API_KEY=sk-agent-clean-002 \
claude -p --model opus --dangerously-skip-permissions \
  --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
  -- 'your prompt here'
```

Model selection should be done with `--model opus`. Do not add
`ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, or
`ANTHROPIC_DEFAULT_HAIKU_MODEL` for this path. Do not add `--allowedTools`;
tool availability should be mediated by the orchestrator policy path. Keep
`--strict-mcp-config --mcp-config '{"mcpServers":{}}'` unless MCP tools are
explicitly part of the test; otherwise plugin MCP servers such as ECC GitHub
search become part of the effective tool surface. The `--` separator is
required because `--mcp-config` accepts multiple values and will otherwise
consume the prompt.

## Tool Mediation Validation Requirement

When validating intent-to-tool mediation, do not prove correctness by forcing
`tool_choice` to a specific tool. The requirement is that the orchestrator
classifies the request intent and then exposes the correct narrowed tool menu
to the LLM for that intent through the normal `/v1/messages` or
`/v1/chat/completions` path. Runtime evidence must come from live orchestrator
requests with a broad client-provided tool menu and no forced tool choice, then
querying the captured `tool_mediation_decisions` row to verify intent,
allowed tools, hidden tools, and missing implementation capabilities.

If validating that the LLM can use a tool, use natural prompts that make that
tool appropriate for the request intent, without overriding mediation with
forced `tool_choice`. Forced tool probes only prove provider/tool-call
plumbing and are not evidence that intent mediation is correct.

## Key Patterns

- **Auth**: Constant-time Bearer token comparison via `subtle` crate. `API_KEYS=token,ns;token2,ns2` format.
- **Two HTTP clients**: `http` (configurable timeout, default 5 min / 900s in lean Compose) and `http_stream` (no timeout for SSE streaming)
- **Memory namespaces**: Key-derived, fully isolated per namespace
- **Prefix modes**: `PREFIX_MODE=strict` (default when `fleet.json` is set) preserves prompt/tools byte-for-byte for backend KV cache hits; `legacy` enables prompt/context/tool rewriting
- **Persistence**: Events stored to Postgres + best-effort Qdrant; optional raw wire/judgment capture stored in `agentstack_capture`
- **Summarizer**: Background loop (enabled when `SUMMARIZER_BASE_URL` is configured, disabled cleanly in lean mode)
- **Loop guard & live ticks**: Mid-stream `StreamLoopWatchdog` aborts runaway CoT/text loops early; `[agentic-os]` prefill/ETA ticks in reasoning streams are stripped automatically on re-entry
- **Fleet routing extras**: KV-affinity bonus in role-based backend selection, fleet signal freshness checks (`/health/signals`), closed-loop post-escalation outcome check
- **History compaction**: `HISTORY_COMPACTION_ENABLED` clamps old tool results head+tail before forwarding (lean stack enables it)

## Conventions

- **Naming**: snake_case
- **Errors**: `anyhow::Error` for opaque, `Result` for propagation
- **Tests**: Inline `#[cfg(test)]` modules with unit tests
- **Commits**: conventional commits only (`feat:`, `fix:`, `chore:`, etc.)
- **Docker**: `rust:latest` builder + `debian:trixie-slim` runtime (`orchestrator/Dockerfile`)
