# agentic-os

A local-first agent observability and orchestration substrate for LLM clients. It provides OpenAI-compatible and Anthropic-compatible proxy endpoints, direct multi-backend TensorFold/vLLM/OpenAI fleet routing (or LiteLLM passthrough), persistent engineering memory, semantic and full-text recall, automated context packing, deterministic pre-LLM request classification and orchestration policy, deterministic tool mediation, live streaming status/heartbeats, mid-stream repetition loop guards, history compaction, fleet signal health checks, summarization, and optional TypeSafe System One (`Jev`) + parallel local OpenJev shadow evaluation.

## What This Solves

LLM coding clients generate valuable engineering evidence while they work: user intent, retrieved context, model responses, tool calls, validation failures, patches, retry attempts, token usage, and final outcomes. Without durable lineage, that evidence is scattered across transient logs and chat history. You can ask what happened, but not reliably which user intent it belonged to, which context informed a response, which validation caused a retry, or how much model work was spent before success, abandonment, or rollback.

agentic-os makes that workflow observable. It records structured engineering memory locally and ties related events into deterministic trajectories, so future context packing, debugging, eval replay, policy experiments, and useful-deliverables-per-token measurement can build on raw facts rather than guesswork.

## Why It Is Useful

- It helps agents resume work with relevant prior decisions, failures, and remediations instead of starting cold every turn.
- It preserves validation outcomes, failure signatures, patches, retries, sampling parameters, and token usage as queryable memory.
- It reconstructs the lifecycle of a user intent from request through context, request classification, model calls, tools, validations, patches, and final result.
- It mediates client-provided tools so the model sees safer canonical choices, and clients can ask agentic-os to authorize tool calls before execution.
- It stays local-first with deterministic Rust routing/escalation truth tables, while supporting optional opt-in System One classification (`TypeSafe Jev` + parallel local OpenJev shadow capture).

```
Full stack (compose.yaml):
Claude Code / opencode / omp / curl -> Rust orchestrator -> Postgres, Qdrant, LiteLLM, llama.cpp summarizer

Lean direct-fleet stack (compose.lean.yaml):
Claude Code / opencode / omp / curl -> Rust orchestrator -> Postgres + direct backends (fleet.json) [+ local OpenJev shadow / TypeSafe Jev]
```

## Quick Start

### Full Stack (Postgres + Qdrant + LiteLLM + Summarizer)

```bash
cp .env.example .env
# Edit .env: set LITELLM_SALT_KEY.
# Compose provides a default orchestrator API key; change compose.yaml if you want a different key.

./setup-models.sh
docker compose up -d
curl localhost:8088/health/ready
```

### Lean Direct-Fleet Stack (Postgres + Orchestrator)

```bash
cp .env.example .env
cp fleet.example.json fleet.json
# Edit fleet.json with your backend URLs/models (optional: set TYPESAFE_API_KEY in .env).

docker compose -f compose.lean.yaml up -d --build
curl localhost:8088/health/ready
```

## Architecture

The orchestrator is a single-node control plane. It also captures deterministic engineering outcomes such as tool results, test runs, lint failures, patch outcomes, remediations, and inline failure signatures as first-class memory events; see [docs/EXECUTION_FEEDBACK.md](docs/EXECUTION_FEEDBACK.md). It extracts compact operational feature rows and injects bounded corrective guardrails as Operational Constraints; see [docs/FEATURE_EXTRACTION.md](docs/FEATURE_EXTRACTION.md). It classifies request events before model dispatch into bounded intent, domain, risk, complexity, route, and response-contract labels; see [docs/RequestClassification/README.md](docs/RequestClassification/README.md). It mediates client-provided tools through deterministic menu shaping and pre-execution authorization; see [docs/TOOL_MEDIATION.md](docs/TOOL_MEDIATION.md). It classifies harness failure traces and quarantines poisoned benchmark artifacts from future context memory while preserving them in the audit log; see [docs/HARNESS_FEEDBACK.md](docs/HARNESS_FEEDBACK.md). It captures chat sampling parameters for future outcome-aware routing; see [docs/SAMPLING_PARAMETERS.md](docs/SAMPLING_PARAMETERS.md). It groups request, context, model, tool, validation, patch, remediation, and result events into deterministic trajectories; see [docs/TRAJECTORIES.md](docs/TRAJECTORIES.md). Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the endpoint surface, memory model, retrieval pipeline, summarizer loop, cache behavior, and startup order.

| Component | Role | Port |
| --- | --- | --- |
| Rust Orchestrator | Authenticated API frontend, context compiler, memory coordinator, tool mediator, LiteLLM proxy | 8088 |
| PostgreSQL | Durable sessions, events, summaries, errors, token usage, migration history | 5432 |
| Qdrant | Vector memory for semantic recall | 6333-6334 |
| LiteLLM | Model routing and OpenAI/Anthropic-compatible upstream API | 4000 |
| llama.cpp Summarizer | Local OpenAI-compatible CPU summarization sidecar | 8089 |
| Local ONNX Embedder | In-process embeddings for Qdrant indexing and search | n/a |

## API Endpoints

All endpoints except health checks require `Authorization: Bearer <key>`.

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health`, `/health/live` | GET | Process liveness. |
| `/health/ready` | GET | Readiness for Postgres, enabled fleet backends (or LiteLLM), and Qdrant (when configured). |
| `/v1/models` | GET | Lists enabled fleet models/metadata when `fleet.json` is active, otherwise proxies LiteLLM. |
| `/v1/chat/completions` | POST | OpenAI-compatible chat completions, streaming or non-streaming, with policy, fleet routing/escalation, loop guard, and context injection (`legacy` mode) or strict prefix preservation (`strict` mode). |
| `/v1/messages` | POST | Anthropic-compatible messages passthrough with native Anthropic or translated dispatch, thinking preamble status ticks, and loop guard. |
| `/v1/messages/count_tokens` | POST | Anthropic-compatible token count estimation for Claude Code clients. |
| `/v1/validations` | POST | Submit a structured validation report for deterministic execution feedback. |
| `/tools/authorize` | POST | Authorize a pending tool call before execution and return canonical-tool guidance when denied. |
| `/sessions/start` | POST | Create an explicit memory session. |
| `/events/append` | POST | Store a memory event and best-effort vector index it. |
| `/events/stream` | GET | Live SSE stream of orchestrator routing, prefill progress, escalation, and loop-guard events (filterable by `?repo=`). |
| `/status/live` | GET | JSON snapshot of active requests and recent live status events (filterable by `?repo=`). |
| `/health/signals` | GET | Per-lane freshness of decision signals (lane traffic, TypeSafe/OpenJev judge rows) with per-lane budgets; registry-shaped so new lanes are one row. |
| `/context/pack` | POST | Return a layered context pack for a repo/task. |
| `/context/artifacts` | GET, POST | List or register compiled context artifacts (`?repo=` / `?session_id=`). |
| `/cache/stats` | GET | Return context cache size, TTL, and `vllm_cache_observations` stats. |
| `/metrics` | GET | Prometheus exposition format. |
| `/metrics/json` | GET | Legacy JSON metrics snapshot. |
| `/summaries/checkpoint` | POST | Store a checkpoint event with next actions/open questions. |
| `/search` | POST | Semantic Qdrant + Postgres FTS search over memory. |

## Memory Namespaces

`API_KEYS` is semicolon-delimited:

```bash
API_KEYS=sk-work,work;sk-project,project-alpha
```

`Bearer sk-work` routes to the `work` namespace. `x-agent-repo` and `x-agent-task` can override the repo/task per request.

## Tool Authorization

Set `TOOL_MEDIATION_ENABLED=true` to enable deterministic tool-menu shaping on proxied model requests and the `/tools/authorize` pre-execution hook endpoint. Clients that support tool hooks should call the endpoint before executing a pending tool call, using the same bearer API key as the model proxy. See [docs/TOOL_MEDIATION.md](docs/TOOL_MEDIATION.md) for the request schema, response contract, and adapter responsibilities.

## Operations

Operational procedures live in [docs/OPERATIONS.md](docs/OPERATIONS.md). Highlights:

- Exactly one orchestrator process may own a Postgres database.
- Lean single-node deployments (`compose.lean.yaml`) run Postgres + Orchestrator only with `network_mode: host`, persisting both `agentstack` and `agentstack_capture` to physical disk under `./data/postgres`.
- Schema migrations are embedded in `orchestrator/migrations/`.
- Request classification backfill runs automatically as a startup gate before feature extraction and traffic serving.
- Feature extraction bootstrap and feature-record rebuild run automatically as a startup gate before traffic.
- Signature backfill runs with `orchestrator-maint backfill-signatures`.
- Feature extraction backfill can also be run manually with `orchestrator-maint extract-features` for dry-runs or scoped repair.
- Harness feedback quarantine can be repaired with `orchestrator-maint classify-harness-feedback`.
- Request classification can be inserted with `orchestrator-maint classify-requests` and repaired with `orchestrator-maint classify-requests --repair`; route/risk summaries are available with `orchestrator-maint request-classification-report`.
- Backups run with `scripts/backup.sh` (pass `COMPOSE="docker compose -f compose.lean.yaml"` for lean stacks; dumps both `agentstack` and `agentstack_capture`); restores run with `scripts/restore.sh`.
- Metrics are documented in [docs/METRICS.md](docs/METRICS.md), with a dashboard at [docs/grafana/agentic-os.json](docs/grafana/agentic-os.json).

### Adding A Migration

Create a new file named `orchestrator/migrations/V<N>__short_name.sql`, where `N` is the next integer version. Write forward-only SQL, never edit an already-applied migration, then run:

```bash
cd orchestrator
cargo fmt --check
cargo clippy -- -D warnings
cargo test
```

## Security Model

agentic-os assumes a single-user local node, typically reachable only from localhost or a private network such as Tailscale. The orchestrator listens on `0.0.0.0:8088` in Docker Compose, and by default CORS allows any origin to preserve local-tool compatibility. Set `ALLOWED_ORIGINS` to a comma-separated origin list before exposing the API to a LAN, tunnel, or browser-accessible shared network.

Rate limiting applies per API key to `/v1/chat/completions` and `/v1/messages`. Health, metrics, and memory endpoints are not rate limited.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | required | Postgres connection string (`agentstack`). |
| `CAPTURE_DATABASE_URL` | unset (`agentstack_capture` in Compose) | Isolated Postgres DB for raw HTTP capture (`raw_http_exchanges`) and System One judgments (`typesafe_judgments`). |
| `QDRANT_URL` | unset (`http://qdrant:6333` in full Compose) | Qdrant base URL. Omit in lean mode for Postgres FTS only. |
| `LITELLM_URL` | unset (`http://litellm:4000/v1` in full Compose) | LiteLLM base URL including `/v1` (optional when `FLEET_CONFIG_PATH` / `FLEET_CONFIG_JSON` is set). |
| `LITELLM_KEY` | empty | LiteLLM API key. |
| `LITELLM_SALT_KEY` | unset | LiteLLM salt key (required when running the LiteLLM container). |
| `FLEET_CONFIG_PATH` | unset (`./fleet.json` in `.env.example`, `/etc/agentic-os/fleet.json` in `compose.lean.yaml`) | Path to JSON fleet config for direct TensorFold/vLLM/OpenAI routing. |
| `FLEET_CONFIG_JSON` | unset | Inline JSON alternative to `FLEET_CONFIG_PATH`. |
| `PREFIX_MODE` | `strict` (with fleet) / `legacy` | `strict` preserves incoming system/prompt/tools byte-for-byte for KV cache hits; `legacy` enables prompt/tool rewriting. |
| `STARTUP_BACKFILL_BLOCKING` | `false` | Runs startup harness/classification/feature backfills in background so `:8088` binds immediately. |
| `STREAM_HEARTBEAT_INTERVAL_MS` | `2000` | SSE keepalive / prefill-progress tick interval in ms (minimum `250`). |
| `STREAM_STATUS_IN_REASONING` | `true` (with fleet) / `false` | Injects `[agentic-os]` routing & ETA ticks into reasoning/thinking streams (stripped on re-entry). |
| `LITELLM_REQUEST_TIMEOUT_SECS` | `300` (`900` in `compose.lean.yaml`) | Non-streaming upstream HTTP timeout in seconds. |
| `API_KEYS` | `agent-os,agentic-os` | Semicolon-delimited `token,namespace` entries. |
| `DEFAULT_MODEL` | `qwen36-35b-heretic` (`GLM-5.3-Flash` in `.env.example` / `compose.lean.yaml`) | Canonical fallback model name. |
| `DEFAULT_TASK` | `engineering` | Task label when no header is present. |
| `EMBED_MODEL_PATH` | unset (`/data/models/embed` in full Compose) | Local ONNX embedder path (optional when Qdrant vector recall is disabled). |
| `SENTIMENT_MODEL_PATH` | unset | Optional local sentiment model path for negative feedback detection. |
| `SENTIMENT_THRESHOLD` | `0.70` | Negative feedback classifier threshold when the sentiment model is loaded. |
| `SUMMARIZER_ENABLED` | `true` when `SUMMARIZER_BASE_URL` is set, else `false` | Enables the background summarizer loop. |
| `SUMMARIZER_BASE_URL` | `http://summarizer:8080/v1` in Compose, otherwise `LITELLM_URL` | OpenAI-compatible summarizer endpoint. Compose points this at the local llama.cpp sidecar. |
| `SUMMARIZER_MODEL` | `DEFAULT_MODEL` outside Compose, `qwen2.5-3b-instruct-q4_k_m` in Compose | Model name sent to the summarizer endpoint. |
| `SUMMARIZER_KEY` | unset | Optional bearer token for the summarizer endpoint. Not used by the local llama.cpp sidecar. |
| `SUMMARIZER_MAX_TOKENS` | `384` | Max summary output tokens requested by the orchestrator. |
| `SUMMARIZER_PORT` | `8089` | Host port for the Compose llama.cpp summarizer service. |
| `SUMMARIZER_MODEL_PATH` | `/models/qwen2.5-3b-instruct-q4_k_m.gguf` | Model path inside the llama.cpp summarizer container. |
| `SUMMARIZER_PREDICT_TOKENS` | `384` | llama.cpp generation cap for the summarizer service. |
| `SUMMARIZER_THREADS` | `16` | CPU threads used by the llama.cpp summarizer service. |
| `SUMMARIZER_THREADS_BATCH` | `16` | CPU batch threads used by the llama.cpp summarizer service. |
| `SUMMARIZER_CTX_SIZE` | `4096` | Context window for the llama.cpp summarizer service. |
| `SUMMARIZER_GPU_LAYERS` | `0` | GPU layers for the llama.cpp summarizer service. Set higher when running a GPU image/runtime. |
| `SUMMARIZER_PARALLEL` | `1` | Concurrent llama.cpp slots for the summarizer service. Keep low to protect foreground work. |
| `VLLM_METRICS_URL` | unset | Prometheus `/metrics` URL for vLLM/TensorFold prefix-cache observations. |
| `TYPESAFE_API_KEY` | unset | Opt-in API key enabling TypeSafe System One (`Jev`) pre-route & post-turn judgments. |
| `TYPESAFE_BASE_URL` | `https://api.typesafe.ai` | Base URL for TypeSafe `/v1/systemone`. |
| `TYPESAFE_MODEL` | `jev-latest` | Model identifier sent to TypeSafe System One. |
| `TYPESAFE_TIMEOUT_MS` | `800` | Pre-route request timeout in ms (minimum `100`; fails open on error). |
| `TYPESAFE_PRE_ROUTE_ENABLED` | `true` | Enables pre-route Jev calls on user turns, error/loop warnings, and every 6th tool hop. |
| `TYPESAFE_POST_TURN_ENABLED` | `true` | Enables async post-turn flywheel & scope/accomplishment shadow labeling. |
| `TYPESAFE_PRE_ROUTE_SHADOW_ONLY` | `false` | Records pre-route Jev judgments without affecting routing decisions. |
| `TYPESAFE_REPO_ALLOWLIST` | unset | Optional comma-separated repo filter for TypeSafe evaluations. |
| `OPENJEV_SHADOW_URL` | unset (`http://127.0.0.1:3000` in `compose.lean.yaml`) | Base URL for non-blocking parallel OpenJev (`/v1/systemone`) shadow evaluation against a local openjev-server (Jev-compatible). |
| `OPENJEV_SHADOW_TIMEOUT_MS` | `30000` | Active per-call timeout in ms for background OpenJev evaluations (excludes FIFO wait). |
| `OPENJEV_SHADOW_MODEL` | `openjev` | Model name reported in shadow capture rows. |
| `OPENJEV_SHADOW_TOKEN` | unset | Optional bearer token for the openjev-server endpoint. |
| `HISTORY_COMPACTION_ENABLED` | `false` (`true` in `compose.lean.yaml`) | Enables head+tail clamping of old tool results in message histories before forwarding. |
| `HISTORY_KEEP_RECENT_TURNS` | `3` | Assistant turns kept intact at the tail of the history. |
| `HISTORY_CLAMP_BYTES` | `1500` | Tool results larger than this many bytes get head+tail clamped. |
| `AGENTIC_STRONG_PREFIX_CANARY_API_BASE` | `http://host.docker.internal:8001/v1` | OpenAI-compatible backend base URL for the disabled-by-default prefix-cache canary LiteLLM alias. |
| `AGENTIC_STRONG_PREFIX_CANARY_API_KEY` | `local-key` | API key for the prefix-cache canary backend. |
| `PREFIX_CACHE_CANARY_ENABLED` | `false` | Enables namespace-allowlisted routing from `agentic/strong` to `agentic/strong-prefix-canary`. |
| `PREFIX_CACHE_CANARY_NAMESPACE_ALLOWLIST` | unset | Comma-separated namespaces eligible for canary routing. |
| `CONTEXT_CACHE_TTL_MS` | `300000` | Context cache TTL. |
| `CONTEXT_DECAY_RATE` | `0.006` | Hybrid retrieval age decay. |
| `EXECUTION_FEEDBACK_ENABLED` | `true` | Enables execution artifact capture and Failure History context. |
| `TRAJECTORY_CAPTURE_ENABLED` | `true` | Enables deterministic trajectory lineage metadata, context-pack lineage events, trajectory results, and the idle sweep. |
| `TRAJECTORY_IDLE_TIMEOUT_SEC` | `600` | Idle duration after which an open trajectory is finalized as unresolved. |
| `FAILURE_HISTORY_TOKEN_BUDGET` | `1000` | Token budget for Failure History context. |
| `FEATURE_EXTRACTION_ENABLED` | `true` | Enables deterministic feature extraction and Operational Constraints context. |
| `REQUEST_CLASSIFICATION_STARTUP_BACKFILL_ENABLED` | `true` | Runs request classification backfill as a startup gate before feature extraction and traffic. |
| `REQUEST_CLASSIFICATION_STARTUP_BACKFILL_BATCH_SIZE` | `500` | Batch size for startup request classification backfill. |
| `REQUEST_CLASSIFICATION_LIVE_POLICY_ENABLED` | `false` | Enables narrow live enforcement for high-confidence deterministic request policy cases. Disabled by default; shadow classification still runs. |
| `REQUEST_CLASSIFICATION_POLICY_VERSION` | `v1` | Live request policy version. Unsupported versions bypass live enforcement. |
| `BACKGROUND_WORK_CONCURRENCY` | `4` | Max concurrent best-effort derived background jobs such as cache refresh, feature extraction, and Qdrant indexing. |
| `FEATURE_STARTUP_BACKFILL_ENABLED` | `true` | Runs feature bootstrap tagging and feature-record rebuild as a startup gate before serving traffic. |
| `FEATURE_STARTUP_BACKFILL_BATCH_SIZE` | `500` | Batch size for startup bootstrap metadata updates. |
| `FEATURE_STARTUP_SKIP_BOOTSTRAP_TAGGING` | `false` | Skips startup historical tag writes and only rebuilds feature records. |
| `HARNESS_FEEDBACK_STARTUP_BACKFILL_ENABLED` | `true` | Runs best-effort startup harness feedback classification before serving traffic. |
| `HARNESS_FEEDBACK_STARTUP_BACKFILL_BATCH_SIZE` | `500` | Batch size for startup harness feedback metadata repair. |
| `HARNESS_FEEDBACK_BACKGROUND_REPAIR_ENABLED` | `true` | Runs conservative periodic harness feedback repair in the background. |
| `HARNESS_FEEDBACK_REPAIR_INTERVAL_SEC` | `300` | Interval for periodic harness feedback repair. |
| `HARNESS_FEEDBACK_REPAIR_LOOKBACK_SEC` | `2 * interval`, minimum `60` | Recent event window scanned by periodic harness feedback repair. |
| `HARNESS_FEEDBACK_REPAIR_BATCH_SIZE` | `500` | Batch size for periodic harness feedback repair. |
| `FEATURE_WINDOW_SEC` | `3600` | Session fallback grouping window when trajectory lineage is absent. |
| `CONSTRAINT_FRESHNESS_WINDOW_SEC` | `1800` | Maximum age of detections and recoveries used for active constraints. |
| `MAX_OPERATIONAL_CONSTRAINTS` | `5` | Maximum constraints emitted by the deterministic builder. |
| `OPERATIONAL_CONSTRAINTS_TOKEN_BUDGET` | `300` | Token budget for Operational Constraints context. |
| `SAMPLING_CAPTURE_ENABLED` | `true` | Captures requested and forwarded chat sampling parameters in event metadata. |
| `SAMPLING_OVERRIDE_ENABLED` | `false` | Enables the sampling override hook. Requires sampling capture to stay enabled. |
| `TOOL_MEDIATION_ENABLED` | `true` | Enables deterministic tool menu shaping and `/tools/authorize` decisions for client-provided tools. |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-key inference refill rate. |
| `RATE_LIMIT_BURST` | `30` | Per-key inference burst. |
| `ALLOWED_ORIGINS` | `*` | CORS origin policy. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | Enables OTLP tracing when built with `tracing-otlp`. |

## License

GPL v2
