# Architecture

agentic-os is a single-node Rust orchestrator that fronts direct multi-backend TensorFold/vLLM/OpenAI fleets (`fleet.json`) or LiteLLM-compatible model APIs, adding durable engineering memory, optional vector recall, trajectory observability, deterministic tool mediation, live streaming status/loop guards, history compaction, fleet signal health checks, and optional System One (`TypeSafe Jev` + parallel local OpenJev) judgment capture.

## Public Endpoints

All endpoints except `/health`, `/health/live`, and `/health/ready` require `Authorization: Bearer <api-key>`.

| Endpoint | Method | Behavior |
| --- | --- | --- |
| `/health` | GET | Liveness check for the HTTP process. |
| `/health/live` | GET | Liveness check alias used by container health checks. |
| `/health/ready` | GET | Checks Postgres, enabled fleet backends (or LiteLLM), and Qdrant (when `QDRANT_URL` is set). |
| `/v1/models` | GET | Returns enabled fleet models with role/context metadata when `fleet.json` is active, otherwise proxies LiteLLM `/models`. |
| `/v1/chat/completions` | POST | OpenAI-compatible chat endpoint. Derives namespace/task, classifies request, derives policy, selects fleet backend & effort, runs loop guard/live status ticks, preserves prompt/tools in `strict` mode or injects policy/context in `legacy` mode, streams/forwards, and persists exchanges. |
| `/v1/messages` | POST | Anthropic-compatible messages endpoint supporting native Anthropic dispatch (`supports_anthropic_messages: true`) or OpenAI translation, live thinking preamble ticks, loop guard, and persistence. |
| `/v1/messages/count_tokens` | POST | Estimates input token count for Anthropic-format requests (for Claude Code compatibility). |
| `/v1/validations` | POST | Captures structured validation, patch, remediation, and failure feedback as execution events. |
| `/tools/authorize` | POST | Authorizes a pending client tool call before execution. Denials return a bounded reason and canonical preferred tool guidance. |
| `/sessions/start` | POST | Creates an explicit agent session for a repo/task/actor. |
| `/events/append` | POST | Inserts a memory event in Postgres and best-effort indexes it in Qdrant. |
| `/events/stream` | GET | Live SSE stream of routing, prefill ETA, escalation, and loop-guard events (filterable by `?repo=`). |
| `/status/live` | GET | JSON snapshot of active requests and recent live status events (filterable by `?repo=`). |
| `/harness/guardrail` | POST | Evaluates deterministic harness/runtime guardrail metadata before or around tool execution. |
| `/harness/outcomes` | POST | Captures append-only accepted-output outcome labels for adversarial harness evals. |
| `/harness/litellm-callbacks` | POST | Captures raw LiteLLM callback payload JSON and normalizes known ledger fields opportunistically. |
| `/context/pack` | POST | Builds or returns a cached layered context pack for a repo/task. |
| `/context/artifacts` | GET, POST | Lists or registers compiled context artifacts for a repo/session. |
| `/cache/stats` | GET | Returns in-process context cache stats plus persisted vLLM prefix-cache observations when `VLLM_METRICS_URL` is configured. |
| `/metrics` | GET | Returns Prometheus text exposition. |
| `/metrics/json` | GET | Returns the legacy JSON metrics snapshot. |
| `/summaries/checkpoint` | POST | Persists an operator checkpoint event with next actions and open questions. |
| `/search` | POST | Runs hybrid Qdrant + Postgres FTS search over memory. |

## Namespace Model

`API_KEYS` is a semicolon-delimited list of `token,namespace` entries. Authentication uses constant-time token comparison. The token selects a default memory namespace; `x-agent-repo` can override the namespace per request, and `x-agent-task` can override the task label. Namespaces isolate sessions, events, context packs, and recall.

## Memory Storage

Postgres owns durable structured memory:

- `agent_sessions` tracks work sessions by repo/task/actor.
- `agent_events` stores raw events, summaries, checkpoints, promotion state, and trajectory lineage columns (`trajectory_id`, `attempt_index`, `event_role`).
- `agent_feature_records` stores rebuildable operational feature aggregates and bounded constraint recommendations derived from `agent_events`.
- `error_index` aggregates repeated failures by repo/task/type/description.
- `token_usage` records model token accounting.

Qdrant stores vectors for events in the `agent_events` collection. Qdrant indexing is best-effort: a Postgres write can succeed even if vector indexing fails.

## Trajectory Lineage

Trajectory capture groups one user intent and its downstream context pack, model response, tools, validations, patches, remediations, failures, and final result using the existing event log. A request starts a new `trajectory_id`; follow-on events inherit it. Context packs are written before the model response they inform, and the model response stores the `context_pack_id` back-reference.

Completion writes one idempotent `trajectory_result` event with bounded statuses: `succeeded`, `abandoned`, `unresolved`, or `reverted`. `TRAJECTORY_CAPTURE_ENABLED=false` disables trajectory metadata, result emission, the idle sweep, and trajectory metrics. See [TRAJECTORIES.md](TRAJECTORIES.md).

## Orchestration Policy

Request classification produces bounded labels such as intent, domain,
artifact type, risk, complexity, route, response contract, and bounded
composite/decomposition feature metadata. Orchestration policy turns those
labels into an explicit operating envelope for the request: eligible context
sources, allowed/required/blocked tool capabilities, edit scope, validation
posture, git behavior, runtime behavior, prompt-refinement mode, and risk
overlays.

Implementation requests use a dedicated `implement` intent. In proxy mode that
intent exposes read/search/edit/create surfaces while blocking generic shell,
publishing, deletion-oriented or unknown broad tools, deployment, restart, and
runtime mutation.

The policy is derived before request forwarding and is persisted after the
request or tool-authorization event exists. Policy metadata is attached to
trajectory events for local inspection, while normalized policy rows are
appended to `agent_orchestration_policies` for analytics and future classifier
improvement. See [ORCHESTRATION_POLICY.md](ORCHESTRATION_POLICY.md).

For model requests, the live pre-dispatch path is authentication, namespace
selection, live-policy guardrails, request classification, orchestration policy
derivation, optional classification-driven model override, policy-aware
tool-menu shaping, operating-envelope injection, validation-gate evaluation,
execution-plan guidance, runtime prompt intervention, context packing, and then
LiteLLM forwarding. These stages are deterministic except for the eventual
model call.

## Tool Mediation

Tool mediation is deterministic infrastructure between request classification and eventual full orchestration. In the current proxy mode, the client still owns tool execution and supplies the tool menu. When `TOOL_MEDIATION_ENABLED=true`, agentic-os maps those tool names into bounded capabilities, detects simple tool intent, applies the active orchestration policy, and shapes the OpenAI or Anthropic `tools` array before forwarding the request. For example, if a request is a file-read intent and the client supplied both `Read` and `Bash`, the orchestrator hides `Bash` for that model call so the model sees the canonical read capability. For implementation intent, a broad coding-client menu is narrowed to read/search/edit/write style tools.

Runtime enforcement uses `/tools/authorize`, which is mounted by the same orchestrator process and protected by the same bearer API keys as other non-health endpoints. Clients with pre-tool hooks can submit a pending tool call before execution. If a shell command is a canonical-tool fallback, such as `cat README.md` while `Read` is available, agentic-os returns `decision=deny`, `reason=prefer_canonical_tool`, and replacement guidance. The client still decides how to feed that denial back into its tool loop unless agentic-os later runs in broker or full orchestrator mode. See [TOOL_MEDIATION.md](TOOL_MEDIATION.md).

## Retrieval Pipeline

Context construction combines semantic and lexical recall:

1. Recent and promoted memories are read from Postgres by layer.
2. Semantic hits come from Qdrant using the local ONNX embedder.
3. Lexical hits come from Postgres full-text search over summaries and evidence.
4. Semantic and FTS hits are merged with reciprocal rank fusion.
5. Scores are decayed by age so stale events are demoted but still retrievable.
6. Duplicate summaries are removed and section budgets are enforced.

## Memory Layers

Raw events start at L0. The summarizer promotes memory through L1, L2, and L3 when enough source material and promotion signals exist.

| Layer | Meaning | Typical Use |
| --- | --- | --- |
| L0 | Recent raw events | Immediate local context. |
| L1 | Session summaries | Relevant prior task context. |
| L2 | Repo-level summaries | Reusable repo conventions and decisions. |
| L3 | Project-level memory | Durable architecture truths. |

The context policy changes layer weights by task category: narrow/debug work favors fresh L0/L1 plus failures, while architecture work favors L2/L3. Live request classification can narrow the task category and orchestration policy can further restrict eligible context sources before the compiler builds artifacts or performs semantic recall.

Operational Constraints are assembled from deterministic feature records and placed immediately above Failure History. They are capped by count and token budget and contain only compact corrective text, never raw events or metadata. See [FEATURE_EXTRACTION.md](FEATURE_EXTRACTION.md).

## Summarizer Loop

A single background loop ticks every 60 seconds. It finds sessions with enough unsummarized messages, takes a Postgres advisory lock for each session/target level, asks the configured OpenAI-compatible summarizer endpoint for a concise summary, inserts a new `summary` event, and marks source events summarized.

In Compose, that endpoint is a dedicated llama.cpp sidecar (`http://summarizer:8080/v1`) running a small GGUF model mounted from `models/summarizer`. Outside Compose, `SUMMARIZER_BASE_URL` falls back to `LITELLM_URL` for compatibility unless explicitly configured.

## Context Cache

Context packs are cached in process. Model requests use stale-while-revalidate semantics: the orchestrator injects the newest cached pack for the repo/task/session scope, or a minimal fallback when no cache exists, then refreshes the full pack in a coalesced background task. This keeps context computation, semantic retrieval, and constraint lookup off the first-token path. The explicit `/context/pack` endpoint still builds synchronously because callers use it to fetch the pack itself.

Stored cache keys use `repo:task:event_count`, with optional limit and policy
shape folded into the task portion. `CONTEXT_CACHE_TTL_MS` controls expiration
for exact cache hits. Memory writes do not delete existing cache entries.
Instead, request-time lookup can use the newest pack for the repo/task/policy
prefix while a coalesced background refresh builds the current event-count
version. When a refreshed pack is stored, older versions for that same prefix
are replaced.

Request events are durably inserted into Postgres before forwarding, but their Qdrant indexing is background best-effort work so vector embedding does not block request setup.

## Direct Fleet Router & Prefix Modes

When `FLEET_CONFIG_PATH` or `FLEET_CONFIG_JSON` is configured (`orchestrator/src/fleet/`), requests route directly to TensorFold, vLLM, or OpenAI-compatible backends without requiring LiteLLM:

- **Role tiers & workload sharing:** Backends declare roles (`fast`, `subagent`, `coder`, `agent`, `critic`, `heavy`). In `fleet.example.json`, `GLM-5.3-Flash` serves `fast` / `subagent` / `coder` (with busy-aware coder sharing), `dsv41` serves `coder` / `agent` / `critic` with anti-loop defaults (`default_top_p: 0.95`, `default_presence_penalty: 0.15`, `max_output_tokens: 16384`, `high_context_effort_threshold_tokens: 150000`), and `GLM-5.3-EXL3` serves `heavy`.
- **Affinity, circuit breaking, and KV guard:** Per-conversation (`trajectory_id`) sticky affinity keeps KV prefixes hot across turns, a per-backend failure circuit breaker trips after 3 consecutive errors for 30 s, and a KV guard (`max_model_len * max_prompt_len_fraction`) prevents prompt overflows.
- **Deterministic escalation:** Failures (`consecutive_validation_failures`, `consecutive_tool_errors`), policy denials, repeated identical tool calls, prior `stream_loop_detected` events, risk profiles (`infra_and_concurrency`, `security_and_auth`), or optional pre-route System One signals escalate the turn's role/effort and break sticky affinity onto a healthier tier.
- **Prefix modes (`PREFIX_MODE`):** `strict` (default when fleet is configured) preserves incoming system prompts, user messages, and tools byte-for-byte to maximize backend prefix KV cache hits; `legacy` enables prompt/context injection and tool rewriting.

## Live Streaming Observability & Loop Guard

- **Live status hub (`orchestrator/src/live_status.rs`):** Streams request lifecycle, routing, escalation, loop-guard, and estimated prefill progress (`%` + ETA ticks every `STREAM_HEARTBEAT_INTERVAL_MS`) to `/status/live`, `/events/stream`, and (when `STREAM_STATUS_IN_REASONING=true`) into `[agentic-os]` delta reasoning/thinking chunks stripped automatically on re-entry.
- **Stream loop guard (`orchestrator/src/loop_guard.rs`):** `StreamLoopWatchdog` scans rolling SSE reasoning and content tails mid-stream to abort degenerate verbatim/8-gram repetition spirals before `max_tokens` exhausts, detects empty `length` / `max_tokens` reasoning truncations, and inspects message history for 3+ identical tool calls or trailing tool errors.

## Opt-In System One Judges (`TypeSafe Jev` & Parallel OpenJev)

When `TYPESAFE_API_KEY` is configured (`orchestrator/src/typesafe_judge/`), the orchestrator optionally queries TypeSafe Jev (`/v1/systemone`) with redacted sliding-window state while keeping truth-table decisions deterministic in Rust:

- **`pre_route` gate:** Runs on new real user turns, error/loop warnings, or every 6th assistant tool hop (`TYPESAFE_PRE_ROUTE_ENABLED=true`; fails open on error/timeout).
- **`post_turn` flywheel & shadow telemetry:** Runs asynchronously after stream completion (`post_turn_v2`) to label `turn_outcome`, `verification_passed`, `unverified_completion_claim`, plus shadow-only `scope_creep` and `request_accomplished`.
- **Parallel OpenJev shadow (`OPENJEV_SHADOW_URL`):** Enqueues every `pre_route` and `post_turn` state into a non-blocking single-worker FIFO queue calling a local openjev-server (Jev-compatible `POST /v1/systemone`) and logging paired results alongside Jev in `agentstack_capture.typesafe_judgments` as `provider='openjev'`. Queue backlog wait is captured in `decision_metadata->>'orchestrator_queue_wait_ms'`.

## Startup Order

On boot the orchestrator:

1. Installs logging and metrics.
2. Creates the `agentstack` Postgres pool and (when `CAPTURE_DATABASE_URL` is set) initializes `agentstack_capture` tables (`raw_http_exchanges`, `prompt_interventions`, `tool_mediation_decisions`, `trajectory_edit_targets`, `typesafe_judgments`).
3. Acquires the single-writer advisory lock on `agentstack`.
4. Runs embedded refinery migrations.
5. Best-effort initializes Qdrant if `QDRANT_URL` is configured.
6. Loads optional local ONNX embedder, optional sentiment model, and optional `TypeSafeJudge` / OpenJev shadow client.
7. Runs startup harness/classification/feature backfills in background (`STARTUP_BACKFILL_BLOCKING=false`, or synchronously before bind when `true`).
8. Starts trajectory idle sweep, optional summarizer loop, periodic harness repair, and the HTTP server.

The single-writer lock means exactly one orchestrator process may own a given Postgres database.
