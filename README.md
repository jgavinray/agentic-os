# agentic-os

A lean, local-first Rust control plane built to **manage autonomous multi-agent coding swarms** on a shared local LLM fleet — turning fast self-hosted models into a reliable, fire-and-forget engineering backend.

It sits between coding harnesses and swarm workers (`omp`, Claude Code, `opencode`, Terminal-Bench / `terminus-2`, `curl`) and direct local inference servers (`TensorFold`, `vLLM`, OpenAI-compatible endpoints) via `fleet.json`. It isolates concurrent workers, schedules them across peers by live queue/KV-cache cost, keeps unattended agents honest via independent System One judging (`TypeSafe Jev` + parallel local `OpenJev` shadow), bounds access to scarce Heavy/Critic specialists so one worker never starves the swarm, enforces closed-loop scope-creep and verification nudges, and records durable Postgres trajectory/capture lineage.

## What This Solves

Running a single local LLM unattended is hard; running a **swarm of concurrent coding agents** on finite local GPUs fails in four compounding ways:
- **Heavy-box starvation & stampedes:** without queue-aware scheduling and bounded escalation, a handful of stuck workers pile onto a single-threaded Heavy model (`max_in_flight: 1`) and stall the entire swarm.
- **Cross-worker contamination:** concurrent agents sharing one API key collide in session state, KV affinity, and failure streaks — one worker's error escalates or poisons its siblings.
- **Silent drift and dishonesty at scale:** you cannot manually babysit 4–8 parallel workers; unattended agents wander into unrelated files, claim fixes are verified without running checks, or spin in CoT/tool loops.
- **Missing swarm lineage:** without durable capture of every worker's asks, routes, judgments, and payloads, you cannot prove whether the orchestrated fleet outperforms solo models or tune concurrency safely.

`agentic-os` treats local models as interchangeable compute units behind one deterministic control plane. Fast peer models (`GLM-5.3-Flash`, `Qwen4-35B-FP8`) carry parallel swarm throughput at high tok/s while independent judges and deterministic guardrails catch stalls, scope creep, and unverified completion claims — borrowing Heavy (`GLM-5.3-EXL3`) or Critic (`dsv41`) only as bounded unblocks so scarce specialists stay available across the whole swarm.

## Architecture (Lean Direct-Fleet Swarm Control Plane)

```text
Coding Swarms & Harnesses (omp / Claude Code / opencode / terminus-2)
  │  Concurrent workers isolated via x-agent-id / x-conversation-id / x-agent-repo
  │  OpenAI (/v1/chat/completions) or Anthropic (/v1/messages)
  ▼
Rust Orchestrator (:8088, host network)
  ├── Swarm-Aware Fleet Router (fleet.json) ──► Fast/Coder/Agent peers (GLM-5.3-Flash, Qwen4-35B-FP8)
  │   (time-based load + KV-affinity +       ──► Bounded Heavy specialist (GLM-5.3-EXL3, max_in_flight: 1)
  │    atomic admission / Retry-After)       ──► Critic specialist (dsv41)
  ├── Independent Judges ────────────────────► TypeSafe System One (Jev) + local OpenJev shadow (:3000)
  ├── Closed-Loop Honesty Guardrails ────────► Loop watchdog, scope-drift watchdog, scope-creep & verification
  │                                            tail nudges, history compaction, deterministic tool mediation
  ├── Live Swarm Telemetry ──────────────────► /status/live, /events/stream, /health/signals, /metrics
  └── Durable Storage ───────────────────────► Postgres (:5432): agentstack (memory/trajectories) + agentstack_capture
```

Optional integrations (Qdrant vector recall, LiteLLM passthrough, background summarizer) remain supported via environment variables when configured, but the default `compose.yaml` runs **only Postgres + Orchestrator** with zero sidecar bloat.

### Core Control-Plane Capabilities

- **Bounded-Unblock Escalation (`fleet/escalation.rs`, `fleet/router.rs`):**
  - **+1 tier/turn cap:** multiple failure signals in one turn bump `ReasoningEffort` rather than stacking straight to Heavy (except `degenerate_loops >= 2` or explicit operator risk-profile floors).
  - **Same-tier peer switch before Heavy:** the first stall on a lower-tier backend (`Coder`/`Agent`) switches laterally to a healthy same-tier peer (`GLM-5.3-Flash ↔ Qwen4-35B-FP8`) before touching Heavy, and resets automatically once the streak resolves.
  - **Heavy as a bounded unblock with hysteresis:** 1 clean Heavy turn (`progressed` / `completed_task` / `answered_question` and not `not_accomplished`) steps back down to the task's base role with a 2-turn re-escalation cooldown; 2 stalled Heavy turns route 1 turn to `Critic` (`heavy_retry_cap_critic`) instead of spinning on Heavy or bouncing down to Flash.
  - **Time-based load & KV-affinity scoring:** selects backends by estimated completion time (queued wait + uncached prefill + decode) with circuit breakers, KV guards, and per-conversation stickiness.
- **Closed-Loop Honesty Guardrails:**
  - **Scope-creep stopper:** combines post-turn `flag_scope_creep` (judge) and `scope_drift_detected` (`ScopeDriftWatchdog` off-scope paths) into a 1-line strict-prefix-safe tail nudge on the *current* tier (no Heavy escalation), auto-clearing on the next clean turn.
  - **Unverified-completion & validation gates:** flags claims of completion lacking passing tool evidence and injects bounded corrective nudges.
  - **Mid-stream loop watchdog:** aborts runaway CoT/text repetition or empty length-truncations early.
- **Strict Prefix Preservation & History Compaction:**
  - `PREFIX_MODE=strict` (default with `fleet.json`) keeps `system` and `tools` byte-for-byte stable for backend KV prefix caching; dynamic nudges append only to the latest user turn.
  - `HISTORY_COMPACTION_ENABLED=true` head+tail clamps oversized historical tool outputs while keeping recent turns intact.
- **Swarm Identity, Isolation & Live Fleet Supervision:**
  - Per-request `x-agent-repo`, `x-agent-task`, `x-agent-id`, and `x-conversation-id` headers isolate concurrent swarm workers sharing one API key across sessions, sticky KV affinity, escalation streaks, and trajectories — one worker's failure never escalates or cuts a sibling's trajectory.
  - Time-based queue/KV scoring + atomic concurrency admission (`max_in_flight` + `429 Retry-After`) balances parallel swarm traffic across idle peers and protects single-threaded specialists.
  - `/status/live` and `/events/stream` provide a live SSE/JSON control-plane view of every active worker, backend assignment, prefill ETA, escalation, and watchdog trip.
- **Durable Lineage & Observability:**
  - `agentstack` stores sessions, trajectories, routing metadata (`selection_reason`, `same_tier_peer_switch`, `heavy_step_down`, `stepdown_cooldown_active`, `heavy_retry_cap_critic`, `scope_creep_nudge_injected`), validations, and token usage.
  - `agentstack_capture` stores raw/forwarded HTTP payloads (`raw_http_exchanges`) and paired `typesafe` + `openjev` judgments (`typesafe_judgments`) for offline evaluation and OpenJev calibration.

## Quick Start

```bash
cp .env.example .env
cp fleet.example.json fleet.json
# Edit fleet.json with your local backend URLs/models.
# Optional: set TYPESAFE_API_KEY and/or OPENJEV_SHADOW_URL in .env.

docker compose up -d --build
curl -fsS http://localhost:8088/health/ready
curl -fsS -H "Authorization: Bearer sk-agent-clean-002" http://localhost:8088/health/signals
```

| Service (`compose.yaml`) | Role | Port |
| --- | --- | --- |
| `orchestrator` (`agentic-os-orchestrator`) | Authenticated OpenAI/Anthropic proxy, fleet router, judges, guardrails, memory/capture API (`network_mode: host`) | `8088` |
| `postgres` (`agent-postgres`) | Durable `agentstack` (memory/trajectories) and `agentstack_capture` (raw HTTP/judgments) persisted at `./data/postgres` | `127.0.0.1:5432` |

### Pointing a Client at `auto` Routing

Use a clean namespace key (avoid `sk-local-orchestrator` if that namespace contains legacy test trajectories) and request model `auto`:

```bash
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H "Authorization: Bearer sk-agent-clean-002" \
  -H "Content-Type: application/json" \
  -H "x-agent-repo: my-project" \
  -H "x-conversation-id: $(uuidgen)" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":32}'
```

## API Endpoints

All endpoints except `/health`, `/health/live`, and `/health/ready` require `Authorization: Bearer <key>`.

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health`, `/health/live` | GET | Process liveness. |
| `/health/ready` | GET | Readiness for Postgres, enabled fleet backends (or LiteLLM), and Qdrant (when configured). |
| `/health/signals` | GET | Per-lane freshness of decision signals (`lane_traffic`, `judge_typesafe`, `judge_openjev_shadow`). |
| `/v1/models` | GET | Lists enabled fleet models, roles, context lengths, and health when `fleet.json` is active. |
| `/v1/chat/completions` | POST | OpenAI-compatible chat completions (streaming & non-streaming) with fleet routing, bounded escalation, loop/scope guardrails, compaction, and strict prefix preservation. |
| `/v1/messages` | POST | Anthropic-compatible messages endpoint with native Anthropic dispatch (`supports_anthropic_messages: true`) or OpenAI translation, live status ticks, and guardrails. |
| `/v1/messages/count_tokens` | POST | Anthropic-compatible token count estimation for Claude Code clients. |
| `/v1/validations` | POST | Submit structured validation/test results for deterministic execution feedback. |
| `/tools/authorize` | POST | Pre-execution tool authorization returning canonical-tool guidance when denied. |
| `/events/stream` | GET | Live SSE stream of routing, prefill progress, escalation, and loop-guard events (`?repo=`). |
| `/status/live` | GET | JSON snapshot of active requests and recent live status events (`?repo=`). |
| `/sessions/start`, `/events/append`, `/summaries/checkpoint` | POST | Explicit session, event, and checkpoint persistence. |
| `/context/pack`, `/context/artifacts`, `/search` | POST / GET | Layered context compilation, artifacts, and Postgres FTS (+ optional Qdrant) recall. |
| `/cache/stats`, `/metrics`, `/metrics/json` | GET | Context/vLLM cache stats and Prometheus/JSON metrics. |

## Namespaces & Identity Headers

`API_KEYS` is semicolon-delimited `token,namespace` pairs:

```bash
API_KEYS=sk-agent-clean-001,agent-os-clean-001;sk-agent-clean-002,agent-os-clean-002
```

Optional per-request headers isolate concurrent work sharing an API key:
- `x-agent-repo`: overrides the default namespace/repo label.
- `x-agent-id` / `x-agent-task`: isolates sessions, escalation streaks, and trajectories per agent/trial.
- `x-conversation-id`: sticky KV-cache affinity key (UUID or any non-empty string).

## Operations & Testing

Detailed procedures live in [docs/OPERATIONS.md](docs/OPERATIONS.md) and architecture deep-dives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```bash
# Run unit tests
cargo test --manifest-path orchestrator/Cargo.toml --lib

# Format & lint
cd orchestrator && cargo fmt --check && cargo clippy -- -D warnings

# Backup / restore Postgres (dumps both agentstack and agentstack_capture)
./scripts/backup.sh
./scripts/restore.sh
```

- **Single-writer rule:** Exactly one orchestrator process may own a Postgres database.
- **Migrations:** Forward-only embedded SQL in `orchestrator/migrations/V<N>__short_name.sql`. Never modify an already-applied migration (refinery enforces checksums).
- **Plans & roadmap:** See [plans/README.md](plans/README.md) for shipped specs, deferred ideas, and active benchmarking/tuning priorities.

## Security Model

`agentic-os` assumes a single-user local node (localhost, LAN, or Tailscale). Set `ALLOWED_ORIGINS` before exposing `:8088` beyond localhost. Rate limiting applies per API key on `/v1/chat/completions` and `/v1/messages`; health, metrics, and memory routes are not rate limited.

## Key Environment Variables (`compose.yaml` Defaults)

| Variable | `compose.yaml` Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://agent:agentpass@127.0.0.1:5432/agentstack` | Primary Postgres DB (sessions, events, trajectories, routing state). |
| `CAPTURE_DATABASE_URL` | `postgresql://agent:agentpass@127.0.0.1:5432/agentstack_capture` | Capture DB (`raw_http_exchanges`, `typesafe_judgments`). |
| `FLEET_CONFIG_PATH` | `/etc/agentic-os/fleet.json` | Direct fleet routing config (`FLEET_CONFIG_JSON` inline alternative). |
| `PREFIX_MODE` | `strict` | `strict` preserves system/tools for KV cache hits; `legacy` enables prompt/tool rewriting. |
| `HISTORY_COMPACTION_ENABLED` | `true` | Head+tail clamps old oversized tool outputs (`HISTORY_KEEP_RECENT_TURNS=3`, `HISTORY_CLAMP_BYTES=1500`). |
| `DEFAULT_MODEL` | `GLM-5.3-Flash` | Default model when none is requested (`auto` triggers dynamic fleet routing). |
| `DEFAULT_MAX_TOKENS` / `MAX_MAX_TOKENS` | `32768` | Default and upper clamp for completion token budgets. |
| `LITELLM_REQUEST_TIMEOUT_SECS` | `900` | Upstream non-streaming HTTP request timeout in seconds. |
| `STREAM_HEARTBEAT_INTERVAL_MS` | `2000` | SSE heartbeat / prefill-progress interval (ms). |
| `STREAM_STATUS_IN_REASONING` | `true` | Emits `[agentic-os]` routing & ETA ticks in reasoning streams (stripped on re-entry). |
| `API_KEYS` | `sk-local-orchestrator,...;sk-agent-clean-002,...` | Semicolon-delimited `token,namespace` auth entries. |
| `TYPESAFE_API_KEY` / `TYPESAFE_MODEL` | unset / `jev-latest` | Opt-in TypeSafe System One pre-route & post-turn judge (`TYPESAFE_TIMEOUT_MS=800`, fails open). |
| `TYPESAFE_PRE_ROUTE_ENABLED` / `TYPESAFE_POST_TURN_ENABLED` | `true` / `true` | Enable pre-route & async post-turn judging. |
| `OPENJEV_SHADOW_URL` / `OPENJEV_SHADOW_MODEL` | `http://127.0.0.1:3000` / `openjev` | Local non-blocking OpenJev shadow lane (`OPENJEV_SHADOW_TIMEOUT_MS=30000`). |
| `STARTUP_BACKFILL_BLOCKING` | `false` | Runs startup backfills in background so `:8088` binds immediately. |
| `SUMMARIZER_ENABLED` | `false` | Background summarizer loop (disabled cleanly in lean stack). |
| `TOOL_MEDIATION_ENABLED` | `true` | Deterministic tool-menu shaping and `/tools/authorize`. |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_BURST` | `120` / `60` | Per-key inference rate limit. |
| `ALLOWED_ORIGINS` | `http://localhost:8088,...` | CORS allowlist. |

Optional non-default integrations (`QDRANT_URL`, `EMBED_MODEL_PATH`, `LITELLM_URL`, `OTEL_EXPORTER_OTLP_ENDPOINT`) are documented in `.env.example` and [docs/OPERATIONS.md](docs/OPERATIONS.md).

## License

GPL v2
