# Operations

## Single-Node Contract

Exactly one orchestrator process may own a given Postgres database. Startup acquires a Postgres advisory lock before running migrations or serving traffic. A second orchestrator pointed at the same database exits with a clear error instead of running background work.

Postgres, Qdrant, LiteLLM, and the local llama.cpp summarizer can run as ordinary single-node services. The in-process context cache, summarizer loop, and startup migration runner are intentionally not distributed.

## Lean Deployment & Physical Storage

`compose.lean.yaml` runs only **Postgres (`agent-postgres`)** and the **Orchestrator (`agentic-os-orchestrator`)** with `network_mode: host` so the orchestrator can reach LAN and Tailscale-hosted model backends directly via `fleet.json` without Qdrant, LiteLLM, ONNX embeddings, or the llama.cpp summarizer sidecar.

```bash
docker compose -f compose.lean.yaml up -d --build
```

All durable state is stored on the host filesystem via a read-write bind mount:

- **Host path:** `./data/postgres` → container path `/var/lib/postgresql/data` (declared in both `compose.lean.yaml` and `compose.yaml`). On `hyper01`, this lives at `~/dev/agentic-os/data/postgres` on the physical NVMe root volume and survives image rebuilds, container recreation, and `docker compose down`.
- **Two databases live inside `./data/postgres`:**
  - `agentstack`: operational memory and telemetry (`agent_events`, `litellm_call_ledger`, `agent_request_classifications`, `agent_feature_records`, `agent_orchestration_policies`, `vllm_cache_observations`, `token_usage`, `agent_sessions`).
  - `agentstack_capture`: lossless raw wire/judgment capture (`raw_http_exchanges`, `prompt_interventions`, `tool_mediation_decisions`, `trajectory_edit_targets`, `typesafe_judgments`).
- **Disk growth note:** `raw_http_exchanges` stores full request, forwarded request, and raw SSE response payloads on every turn (~0.8 MB/turn on ~200k-token coding sessions). Monitor free disk space periodically or archive older rows once trajectories have been exported.

## TypeSafe System One Judge (Jev)

When `TYPESAFE_API_KEY` is configured, the orchestrator optionally calls TypeSafe Jev (`POST https://api.typesafe.ai/v1/systemone`, default model `jev-latest`) while keeping all final routing and escalation truth-table decisions in deterministic Rust code (`orchestrator/src/typesafe_judge/`):

- **Pre-route gate (low-latency):** Runs only on new real user turns, turns with existing error/loop warnings, or every 6th assistant tool hop (`TYPESAFE_PRE_ROUTE_ENABLED=true`). Evaluates atomic `task_kind`, `high_risk_domain`, `user_dissatisfied_or_correcting`, `recent_tools_failing_or_unreliable`, and `assistant_stalled` questions over a redacted sliding window. API timeouts/errors fail open to the deterministic fleet router (`TYPESAFE_PRE_ROUTE_SHADOW_ONLY=true` logs judgments without influencing routing).
- **Async post-turn flywheel labeler:** Runs out-of-band after stream completion (`TYPESAFE_POST_TURN_ENABLED=true`, zero added request latency) using `post_turn_v2` to label `turn_outcome`, `verification_passed`, and `unverified_completion_claim`, plus shadow/telemetry `scope_creep` and `request_accomplished` signals (no prompt rewriting or routing change). Unverified completion claims persist a `typesafe_post_turn_judgment` event so the next turn automatically escalates to a critic or heavier backend.
- **Full audit capture:** Every call (including errors and redacted `state` + `questions` + raw calibrated probabilities) is persisted in `agentstack_capture.typesafe_judgments` for performance metrics and accuracy auditing. Leaving `TYPESAFE_API_KEY` unset/empty disables all external calls completely.

## Stream Loop Guard & Anti-Loop Defaults

To prevent degenerate reasoning/text spirals from burning context and hitting generation limits (`orchestrator/src/loop_guard.rs`):

- **`StreamLoopWatchdog`:** Monitors rolling SSE `reasoning_content` / `thinking` and `content` tails mid-stream, aborting early on repeated blocks or low unique 8-gram entropy and recording `stream_loop_detected` (`TerminalStatus::Cancelled`).
- **Empty `length` / `max_tokens` truncation check:** Treats responses that exhaust output tokens inside thinking with zero user content or tool calls as loop signals so subsequent turns escalate off the stuck backend/effort.
- **Message-history loop detection:** Detects 3+ identical repeated tool calls or consecutive trailing tool errors directly from incoming `messages` (useful for harnesses such as `omp`/`pi` that do not post `/v1/validations`).
- **`dsv41` anti-loop sampling defaults:** `fleet.json` and `fleet.example.json` configure `tensorfold-dsv41-halo1` with `default_top_p: 0.95`, `default_presence_penalty: 0.15`, `max_output_tokens: 16384`, and `high_context_effort_threshold_tokens: 150000`.

## Summarizer

The summarizer ticks every 60 seconds when `SUMMARIZER_ENABLED=true`. It scans for sessions with enough unsummarized source events, locks each session/target level with a Postgres advisory lock, writes summary events, and marks source events summarized. Candidate sessions are summarized serially so background summarization cannot spawn an unbounded burst of model calls.

Compose runs summarization through a dedicated llama.cpp sidecar at `http://summarizer:8080/v1` by default. `./setup-models.sh` downloads `qwen2.5-3b-instruct-q4_k_m.gguf` into `models/summarizer`, which is mounted read-only into that container. The host-facing summarizer port is `SUMMARIZER_PORT`, default `8089`.

Set `SUMMARIZER_ENABLED=false` to pause memory compaction. Set `SUMMARIZER_BASE_URL` to a different OpenAI-compatible endpoint only when you intentionally want summaries to run somewhere else, such as LiteLLM or a GPU-backed summarizer service.

## Context Cache

The cache is in process only. Full context packs are derived state and are not rebuilt on the user-facing request path. Model requests use the newest cached pack for the repo/task/session scope when one exists, fall back to a minimal context when none exists, and enqueue a coalesced background refresh for the next turn. The explicit `/context/pack` endpoint still builds synchronously because its contract is to return the generated pack.

Stored cache entries are keyed by `repo:task:event_count`, with limit overrides
and policy shape folded into the task portion. `CONTEXT_CACHE_TTL_MS` controls
expiration for exact cache hits. Request-time lookup may use the latest stale
entry by key prefix while a background refresh catches up. Writes to memory do
not delete cached packs; refreshed packs replace older event-count versions for
the same repo/task/policy prefix.

Trajectory request events are still durably inserted into Postgres before forwarding, but their Qdrant indexing runs as background best-effort work.

## Prefix-Cache Canary

The prefix-cache canary is off by default. Set `PREFIX_CACHE_CANARY_ENABLED=true` and put exact namespaces in `PREFIX_CACHE_CANARY_NAMESPACE_ALLOWLIST` to route only those namespaces from `agentic/strong` to `agentic/strong-prefix-canary`. There is no random split or global rollout in this path.

LiteLLM exact response cache and model-server prefix/KV cache are different systems. agentic-os can emit cache policy and context stability facts, and LiteLLM can emit gateway/model facts, but agentic-os does not manage KV cache on the backend. The canary alias should point at a backend such as vLLM, SGLang, or TensorRT-LLM with prefix caching enabled.

Judge prefix-cache ROI with repeated `context_pack_hash` values. Primary metric is p95 `first_token_ms` reduction. Secondary checks are p50 `first_token_ms`, p95 `total_latency_ms`, provider cache read/created token counters, output tokens, error rate, fallback count, and backend GPU throughput when available. Exact response-cache hit rate is separate from provider prefix-cache hit rate.

When `VLLM_METRICS_URL` is set, the orchestrator snapshots vLLM Prometheus cache counters around model calls and records deltas in `vllm_cache_observations`. `/cache/stats` includes both context-cache stats and vLLM prefix-cache stats. See `docs/VLLM_PREFIX_CACHE.md` for the current Heretic/Qwen3.6 diagnosis and remediation paths.

## Local Reasoning Policy

The local harness treats client thinking controls as intent, not as upstream API
contracts. The orchestrator maps `x-agent-reasoning-policy`, Anthropic
`reasoning_effort`, or Anthropic `thinking.budget_tokens` into `low`, `medium`,
or `high`; strips unsupported thinking fields before forwarding to LiteLLM; and
injects a bounded local reasoning contract into the system prompt. Explicit
client `max_tokens` and `temperature` are preserved. Missing values are filled
from the selected local policy.

Every LiteLLM call ledger row records `reasoning_policy` and
`reasoning_policy_source` so output quality, latency, cache behavior, and token
usage can be compared by policy.

## Raw Client Capture

Raw protocol capture is stored outside the operational memory database. Set
`CAPTURE_DATABASE_URL` to enable it; the default compose stack points this at
`agentstack_capture` on the local Postgres service. Captures are append-only rows
in `raw_http_exchanges` containing raw request headers, exact request body
bytes, parsed request JSON when available, forwarded request body bytes, response
status, response headers, and raw response/SSE bytes.

This capture database is evidence for harness development, not context memory.
The context compiler does not read from it. Derive bounded features from capture
rows later when building classifiers or debugging Claude Code compatibility.

### Parallel System One Judge Capture (`jev-1.14.0` vs `lfm2d`)

When `TYPESAFE_API_KEY` is set, TypeSafe Jev (`jev-1.14.0`, `provider='typesafe'`)
drives primary `pre_route` routing/escalation and `post_turn` flywheel labeling.
When `LFM2D_SHADOW_URL` is also set (default `http://127.0.0.1:8099` in
`compose.lean.yaml`), every `pre_route` and `post_turn` call enqueues a
non-blocking FIFO shadow evaluation to the local `lfm2d` daemon
(`LFM2.5-8B-A1B-Q4_K_M`, configured at `8192` adjudicator context on `hyper01`'s
Tesla T4 with `--state-cache-budget-mib 4096 --chat-checkpoint-budget-mib 1024`)
over the exact same redacted `state`, logging `provider='lfm2d'` alongside Jev
without adding latency to foreground requests. Shadow calls enqueue into a
single-worker FIFO channel (`LFM2D_SHADOW_QUEUE_CAPACITY`, default `512`) so
multi-hop bursts are recorded in full without counting queue backlog wait
against per-call `LFM2D_SHADOW_TIMEOUT_MS` (wait time is captured in
`decision_metadata->'lfm2d_diagnostics'->>'orchestrator_queue_wait_ms'`).

Compare paired judgments side by side in `agentstack_capture`:

```sql
SELECT
    ts.created_at,
    ts.repo,
    ts.exchange_id,
    ts.phase,
    ts.model_resolved AS ts_model,
    ts.http_status AS ts_status,
    ts.latency_ms AS ts_ms,
    ts.decision_taken AS ts_decision,
    ts.decision_metadata->>'task_kind' AS ts_task_kind,
    lfm.model_resolved AS lfm_model,
    lfm.http_status AS lfm_status,
    lfm.latency_ms AS lfm_ms,
    lfm.decision_taken AS lfm_decision,
    lfm.decision_metadata->>'task_kind' AS lfm_task_kind,
    lfm.decision_metadata->'lfm2d_diagnostics'->'field_metrics'->'task_kind'->>'sequence_mass' AS lfm_seq_mass,
    lfm.decision_metadata->'lfm2d_diagnostics'->'field_metrics'->'task_kind'->>'margin' AS lfm_margin,
    lfm.decision_metadata->'lfm2d_diagnostics'->'described'->0->>'value' AS lfm_gist
FROM typesafe_judgments ts
JOIN typesafe_judgments lfm
  ON lfm.exchange_id = ts.exchange_id
 AND lfm.phase = ts.phase
WHERE ts.provider = 'typesafe'
  AND lfm.provider = 'lfm2d'
ORDER BY ts.created_at DESC
LIMIT 25;
```

#### Adding Questions and Extending the Decision Engine

Both providers feed into the exact same deterministic truth table, so new
routing or post-turn signals only require updating four files under
`orchestrator/src/typesafe_judge/`:

1. **`orchestrator/src/typesafe_judge/state_builder.rs`**: Sliding-window state
   builders (`build_pre_route_state`, `build_post_turn_state`) and secret
   redaction (`redact_secrets`). Any new state field added here is sent
   identically to both Jev and `lfm2d`.
2. **`orchestrator/src/typesafe_judge/questions.rs`**: TypeSafe Jev question
   definitions (`pre_route_questions()`, `post_turn_questions()`), version tags
   (`PRE_ROUTE_QUESTIONS_VERSION`, `POST_TURN_QUESTIONS_VERSION`), and shared
   calibration thresholds (`NOUL_YES_THRESHOLD`, `CHOICE_MIN_PROBABILITY`).
3. **`orchestrator/src/typesafe_judge/lfm2d_shadow.rs`**: Mirror the TypeSafe
   change in `LFM2D_PRE_ROUTE_SPEC_JSON` or `LFM2D_POST_TURN_SPEC_JSON`:
   - Add `"<field>": { "type": "string", "description": "...", "enum": [...] }`
     (use `["yes", "no"]` for TypeSafe `noul` questions, or an explicit
     snake_case enum list matching TypeSafe for `choice` questions).
   - Add `"<field>"` to `required` in exact property order, append it to
     `PRE_ROUTE_CHOICE_FIELDS` or `POST_TURN_CHOICE_FIELDS` (and update
     `is_multi_choice_field()` if it is multi-choice), and bump
     `LFM2D_PRE_ROUTE_VERSION` or `LFM2D_POST_TURN_VERSION`.
   - Update `lfm2d_to_systemone()` only if adding a new non-binary score/choice
     type beyond `yes`/`no` and `task_kind`/`turn_outcome`.
4. **`orchestrator/src/typesafe_judge/decision.rs`**: Wire the field into
   `decide_pre_route()` or `decide_post_turn()` and `JudgeEscalationSignals`.
   Both `jev-1.14.0` and `lfm2d` pick up the new rule automatically.

Preserve these `lfm2d`-specific invariants when editing specs:

- **Raw JSON constants & key order**: Keep `LFM2D_*_SPEC_JSON` as raw string
  literals (never `serde_json::json!()`, which sorts keys alphabetically), with
  `properties` keys ordered identically to `required` and
  `additionalProperties: false` — `lfm2d` hashes exact bytes for spec `id` and
  walks `required` sequentially.
- **Describe-then-read ordering**: Keep the leading `gist` string field first
  in `required` so `lfm2d` grounds the state before reading choice probabilities.
- **Runtime cache & input sanitization**: `lfm2d` holds up to 8 runtime-uploaded
  specs (LRU) and auto-reuploads on `404`. `format_lfm2d_input()` keeps
  `state.input` single-line and strips control tokens (`<|im_start|>`,
  `<|im_end|>`, `<think>`, etc.).
- **Calibration checks**: Inspect
  `decision_metadata->'lfm2d_diagnostics'->'field_metrics'->'<field>'` for
  `sequence_mass` (near `0.0` indicates natural selection; deeply negative
  indicates grammar-forced completion) and `margin` before promoting any `lfm2d`
  signal.

Summarize agreement rate and median latency across versions in `agentstack_capture`:

```sql
SELECT
    ts.phase,
    ts.questions_version AS ts_version,
    lfm.questions_version AS lfm_version,
    COUNT(*) AS paired_evals,
    ROUND(100.0 * AVG((ts.decision_taken = lfm.decision_taken)::int), 1) AS decision_agree_pct,
    ROUND(100.0 * AVG((ts.decision_metadata->>'task_kind' = lfm.decision_metadata->>'task_kind')::int), 1) AS task_kind_agree_pct,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ts.latency_ms) AS ts_p50_ms,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY lfm.latency_ms) AS lfm_p50_ms
FROM typesafe_judgments ts
JOIN typesafe_judgments lfm
  ON lfm.exchange_id = ts.exchange_id
 AND lfm.phase = ts.phase
WHERE ts.provider = 'typesafe'
  AND lfm.provider = 'lfm2d'
  AND ts.http_status = 200
  AND lfm.http_status = 200
GROUP BY 1, 2, 3
ORDER BY 1, 2;
```

Compare `post_turn` scope-creep and goal-accomplishment shadow telemetry (`post_turn_v2` vs `lfm2d_post_turn_v2`):

```sql
SELECT
    ts.created_at,
    ts.repo,
    ts.exchange_id,
    (ts.decision_metadata->>'scope_creep')::numeric AS ts_scope_creep,
    (ts.decision_metadata->>'flag_scope_creep')::boolean AS ts_flag_scope,
    ts.decision_metadata->>'request_accomplished' AS ts_accomplished,
    (lfm.decision_metadata->>'scope_creep')::numeric AS lfm_scope_creep,
    (lfm.decision_metadata->>'flag_scope_creep')::boolean AS lfm_flag_scope,
    lfm.decision_metadata->>'request_accomplished' AS lfm_accomplished,
    lfm.decision_metadata->'lfm2d_diagnostics'->'described'->0->>'value' AS lfm_gist
FROM typesafe_judgments ts
JOIN typesafe_judgments lfm
  ON lfm.exchange_id = ts.exchange_id
 AND lfm.phase = 'post_turn'
WHERE ts.phase = 'post_turn'
  AND ts.provider = 'typesafe'
  AND lfm.provider = 'lfm2d'
  AND ts.questions_version = 'post_turn_v2'
ORDER BY ts.created_at DESC
LIMIT 25;
```

## Migrations

Schema migrations are embedded with refinery from `orchestrator/migrations/`. The first migration is the baseline schema. On legacy databases created by the old bootstrap DDL, the orchestrator detects the existing tables and marks the baseline as applied without rerunning it.

The main orchestrator runs migrations at boot before serving traffic. When feature extraction is enabled, it then runs an idempotent startup feature backfill before binding the HTTP listener. That job applies deterministic bootstrap tags to historical events, rebuilds `agent_feature_records`, and logs `startup feature backfill completed` with scanned and updated counts. If the startup backfill fails, the orchestrator refuses to serve traffic.

To add a migration:

1. Create `orchestrator/migrations/V<N>__short_name.sql`.
2. Use forward-only SQL.
3. Do not edit previously applied migrations.
4. Run `cargo test`, `cargo clippy -- -D warnings`, and a fresh compose boot.

## Maintenance CLI

`orchestrator-maint` is the one-off maintenance binary built from `orchestrator/src/bin/orchestrator-maint.rs`. It connects directly to Postgres through `DATABASE_URL`, runs embedded migrations, and performs idempotent backfills or rebuilds for operator-driven repair, dry runs, or scoped rebuilds.

Run it locally with Cargo:

```bash
cd orchestrator
cargo run --bin orchestrator-maint -- backfill-signatures --dry-run
cargo run --bin orchestrator-maint -- extract-features --dry-run
cargo run --bin orchestrator-maint -- classify-harness-feedback --dry-run
cargo run --bin orchestrator-maint -- backfill-prompt-interventions --dry-run
cargo run --bin orchestrator-maint -- prompt-intervention-report --limit 20
```

In a packaged deployment, run the built `orchestrator-maint` executable with the same environment as the orchestrator service.

With the Docker Compose stack in this repo, prefer a one-off container on the same network:

```bash
docker compose run --rm --no-deps --entrypoint /usr/local/bin/orchestrator-maint orchestrator extract-features --dry-run
docker compose run --rm --no-deps --entrypoint /usr/local/bin/orchestrator-maint orchestrator extract-features
docker compose run --rm --no-deps --entrypoint /usr/local/bin/orchestrator-maint orchestrator classify-harness-feedback --dry-run
docker compose run --rm --no-deps --entrypoint /usr/local/bin/orchestrator-maint orchestrator backfill-prompt-interventions --dry-run
docker compose run --rm --no-deps --entrypoint /usr/local/bin/orchestrator-maint orchestrator prompt-intervention-report --limit 20
```

If the orchestrator container is already running and the image contains `/usr/local/bin/orchestrator-maint`, this is equivalent:

```bash
docker compose exec orchestrator /usr/local/bin/orchestrator-maint extract-features
```

Current commands:

- `backfill-signatures`: rewrites historical failed outcome events to carry inline deterministic failure signatures.
- `extract-features`: bootstrap-tags historical operational events and rebuilds `agent_feature_records`.
- `classify-harness-feedback`: reclassifies historical events with bounded harness feedback signals and quarantines poisoned benchmark traces from future context memory.
- `backfill-prompt-interventions`: scans `CAPTURE_DATABASE_URL` raw HTTP exchanges, deterministically labels bounded prompt-intervention telemetry, and writes append-only derived records when not using `--dry-run`.
- `prompt-intervention-report`: prints aggregate prompt-intervention counts by day, type, signal family, burden type, failure relation, requested model, routed model, baseline arm, prompt hashes, and trajectory when available.

These commands are safe to re-run. Use `--dry-run` first when inspecting a production database.

`backfill-prompt-interventions` accepts `--since`, `--until`,
`--requested-model`, `--response-model`, `--repo`, `--namespace`,
`--dry-run`, and `--batch-size`. Repeated write-mode runs deduplicate active
records for the same exchange, intervention type, evidence hash, and taxonomy
version.

`prompt-intervention-report` accepts `--repo`, `--since`, `--until`, and
`--limit`. Reports are derived from prompt-intervention records and do not print
raw prompt text, raw evidence excerpts, file paths, commands, auth values, or
user text. If `DATABASE_URL` is also set, the report includes outcome
correlation fields for accepted results when those labels are available.

New events do not require this CLI. The live orchestrator annotates new event metadata and runs best-effort inline feature extraction after event writes. Startup also runs a full idempotent feature backfill by default before serving traffic, and harness feedback repair runs automatically at startup plus periodically in the background. The CLI is mainly for explicit dry-runs, scoped repair, and manual rebuilds.

## Backup And Restore

Run `scripts/backup.sh` against a live stack. It writes a timestamped tarball to `./backups` unless `BACKUP_DIR` is set. The tarball contains Postgres SQL dumps for `agentstack` and (whenever present) `agentstack_capture`, plus a Qdrant collection snapshot when Qdrant is reachable.

In lean deployments (`compose.lean.yaml`, where Qdrant is not running), pass `COMPOSE="docker compose -f compose.lean.yaml"` and let `INCLUDE_QDRANT=auto` (default) skip the Qdrant snapshot automatically:

```bash
COMPOSE="docker compose -f compose.lean.yaml" ./scripts/backup.sh
```

Restore with `scripts/restore.sh ./backups/<file>.tar.gz` against a running or freshly started stack (using the same `COMPOSE` override for lean stacks). The restore script verifies the archive structure, recreates the Postgres `public` schemas, restores `agentstack` and (when present in the archive) `agentstack_capture`, uploads the Qdrant snapshot if present, and verifies the restored tables.

Recommended cron entries:

```cron
# Full Compose stack
17 * * * * cd /path/to/agentic-os && BACKUP_DIR=/path/to/agentic-os/backups ./scripts/backup.sh >> ./backups/backup.log 2>&1

# Lean Compose stack (e.g. hyper01)
17 * * * * cd /path/to/agentic-os && COMPOSE="docker compose -f compose.lean.yaml" BACKUP_DIR=/path/to/agentic-os/backups ./scripts/backup.sh >> ./backups/backup.log 2>&1
```

Round-trip procedure:

1. Start the stack with `docker compose up -d`.
2. Append a known event and verify it appears in `/search`.
3. Run `scripts/backup.sh`.
4. Stop the stack and move `./data` aside.
5. Start the stack again and run `scripts/restore.sh <backup.tar.gz>`.
6. Query `/search` for the known event and verify it is returned.

## Tracing

JSON logs are always emitted to stdout. When built with the `tracing-otlp` feature and `OTEL_EXPORTER_OTLP_ENDPOINT` is set, traces are exported over OTLP. Use the local Jaeger override with:

```bash
docker compose -f compose.yaml -f compose.tracing.yaml up -d
```

Then set:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4317
```

Jaeger UI is available on `http://localhost:16686`.

## Environment Variables

Required:

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Postgres connection string. |
| `QDRANT_URL` | Qdrant base URL (optional in lean / Postgres-FTS-only mode). |
| `LITELLM_URL` | LiteLLM base URL including `/v1` (optional when `FLEET_CONFIG_PATH` / direct fleet is configured). |
| `LITELLM_KEY` | LiteLLM API key (required when `LITELLM_URL` is used). |
| `LITELLM_SALT_KEY` | LiteLLM salt key (required when running the LiteLLM container). |
| `EMBED_MODEL_PATH` | Local ONNX embedder directory (optional when Qdrant vector recall is disabled). |

Optional:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLEET_CONFIG_PATH` | unset | Path to `fleet.json` for direct TensorFold/vLLM/OpenAI routing. |
| `FLEET_CONFIG_JSON` | unset | Inline JSON string alternative to `FLEET_CONFIG_PATH`. |
| `PREFIX_MODE` | `strict` (when fleet is configured) | `strict` preserves KV prefix cache; `legacy` enables prompt/tool rewriting. |
| `STARTUP_BACKFILL_BLOCKING` | `false` | Runs startup backfills before binding `:8088` when `true`; background by default. |
| `LITELLM_REQUEST_TIMEOUT_SECS` | `300` (`900` in `compose.lean.yaml`) | Upstream HTTP request timeout in seconds (non-streaming requests). |
| `STREAM_HEARTBEAT_INTERVAL_MS` | `2000` | SSE heartbeat interval during long prefills / slow thinking gaps. |
| `STREAM_STATUS_IN_REASONING` | `true` (when fleet is configured) | Emits `[agentic-os]` routing & prefill ticks into `reasoning_content` / Anthropic `thinking`. |
| `TYPESAFE_API_KEY` | unset | Enables optional TypeSafe Jev (`POST /v1/systemone`) escalation & flywheel judgments when set. |
| `TYPESAFE_BASE_URL` | `https://api.typesafe.ai` | Base URL for the TypeSafe System One API. |
| `TYPESAFE_MODEL` | `jev-latest` | Model identifier sent to `POST /v1/systemone`. |
| `TYPESAFE_TIMEOUT_MS` | `800` | Pre-route request timeout in ms (minimum `100`; fails open on error/timeout). |
| `TYPESAFE_PRE_ROUTE_ENABLED` | `true` | Enables pre-route Jev evaluation on user turns, error/loop signals, and every 6th tool hop. |
| `TYPESAFE_POST_TURN_ENABLED` | `true` | Enables async post-turn flywheel labeling and unverified-claim detection. |
| `TYPESAFE_PRE_ROUTE_SHADOW_ONLY` | `false` | Logs pre-route Jev judgments to `typesafe_judgments` without altering routing decisions. |
| `TYPESAFE_REPO_ALLOWLIST` | unset | Optional comma-separated repo filter for TypeSafe calls (empty allows all repos). |
| `LFM2D_SHADOW_URL` | unset (`http://127.0.0.1:8099` in `compose.lean.yaml`) | Base URL for async non-blocking `lfm2d` (`/v1/opinion`) shadow judgments alongside TypeSafe Jev. |
| `LFM2D_SHADOW_TIMEOUT_MS` | `30000` | Per-call active execution timeout in ms for background `lfm2d` shadow calls (minimum `500`, excludes FIFO queue wait). |
| `LFM2D_SHADOW_USE_CACHE` | `true` | Enables `lfm2d` state/described KV cache reuse across turns. |
| `LFM2D_SHADOW_QUEUE_CAPACITY` | `512` | Bounded FIFO queue capacity for sequential background `lfm2d` shadow evaluations (minimum `16`). |
| `CAPTURE_POSTGRES_DB` | `agentstack_capture` | Capture database dumped/restored by `scripts/backup.sh` and `scripts/restore.sh`. |
| `INCLUDE_QDRANT` | `auto` | Controls Qdrant snapshots in `scripts/backup.sh` (`auto`, `true`, `false`). |

| Variable | Default | Purpose |
| --- | --- | --- |
| `API_KEYS` | `agent-os,agentic-os` | Semicolon-delimited `token,namespace` entries. |
| `DEFAULT_MODEL` | `qwen36-35b-heretic` | Canonical model sent to LiteLLM. |
| `DEFAULT_TASK` | `engineering` | Task label when no header is provided. |
| `SUMMARIZER_ENABLED` | `true` when `SUMMARIZER_BASE_URL` is set, else `false` | Enables the background summarizer loop. |
| `SUMMARIZER_BASE_URL` | Compose: `http://summarizer:8080/v1`; otherwise `LITELLM_URL` | OpenAI-compatible summarizer endpoint. |
| `SUMMARIZER_MODEL` | Compose: `qwen2.5-3b-instruct-q4_k_m`; otherwise `DEFAULT_MODEL` | Model name sent to the summarizer endpoint. |
| `SUMMARIZER_KEY` | unset | Optional bearer token for the summarizer endpoint. |
| `SUMMARIZER_MAX_TOKENS` | `384` | Max summary output tokens requested by the orchestrator. |
| `SUMMARIZER_PORT` | `8089` | Host port for the Compose llama.cpp summarizer service. |
| `SUMMARIZER_MODEL_PATH` | `/models/qwen2.5-3b-instruct-q4_k_m.gguf` | Model path inside the llama.cpp summarizer container. |
| `SUMMARIZER_PREDICT_TOKENS` | `384` | llama.cpp generation cap for the summarizer service. |
| `SUMMARIZER_THREADS` | `16` | CPU threads used by the llama.cpp summarizer service. |
| `SUMMARIZER_THREADS_BATCH` | `16` | CPU batch threads used by the llama.cpp summarizer service. |
| `SUMMARIZER_CTX_SIZE` | `4096` | Context window for the llama.cpp summarizer service. |
| `SUMMARIZER_GPU_LAYERS` | `0` | GPU layers for the llama.cpp summarizer service. |
| `SUMMARIZER_PARALLEL` | `1` | Concurrent llama.cpp slots for the summarizer service. Keep low to protect foreground work. |
| `AGENTIC_STRONG_PREFIX_CANARY_API_BASE` | `http://host.docker.internal:8001/v1` | OpenAI-compatible backend base URL for the disabled-by-default prefix-cache canary LiteLLM alias. |
| `AGENTIC_STRONG_PREFIX_CANARY_API_KEY` | `local-key` | API key for the prefix-cache canary backend. |
| `PREFIX_CACHE_CANARY_ENABLED` | `false` | Enables namespace-allowlisted routing from `agentic/strong` to `agentic/strong-prefix-canary`. |
| `PREFIX_CACHE_CANARY_NAMESPACE_ALLOWLIST` | unset | Comma-separated namespaces eligible for canary routing. |
| `VLLM_METRICS_URL` | unset | Prometheus metrics URL for the active vLLM backend. When set, the orchestrator records per-call prefix-cache deltas. |
| `CAPTURE_DATABASE_URL` | `postgresql://agent:agentpass@postgres:5432/agentstack_capture` | Isolated Postgres database for raw client/orchestrator protocol captures. Unset to disable capture. |
| `CONTEXT_CACHE_TTL_MS` | `300000` | Context cache TTL. |
| `CONTEXT_DECAY_RATE` | `0.006` | Hybrid retrieval age decay. |
| `EXECUTION_FEEDBACK_ENABLED` | `true` | Enables execution artifact capture and Failure History context. |
| `FAILURE_HISTORY_TOKEN_BUDGET` | `1000` | Token budget for Failure History context. |
| `BACKGROUND_WORK_CONCURRENCY` | `4` | Max concurrent best-effort derived background jobs such as cache refresh, feature extraction, and Qdrant indexing. |
| `FEATURE_EXTRACTION_ENABLED` | `true` | Enables inline feature extraction and Operational Constraints context. |
| `FEATURE_STARTUP_BACKFILL_ENABLED` | `true` | Runs idempotent feature bootstrap tagging and feature record rebuild as a startup gate before serving traffic when feature extraction is enabled. |
| `FEATURE_STARTUP_BACKFILL_BATCH_SIZE` | `500` | Batch size for startup bootstrap metadata updates. |
| `FEATURE_STARTUP_SKIP_BOOTSTRAP_TAGGING` | `false` | Skips startup bootstrap tagging and only rebuilds feature records. Use only after historical tagging is already complete. |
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
| `SENTIMENT_MODEL_PATH` | unset | Optional local sentiment model directory. |
| `SENTIMENT_THRESHOLD` | `0.70` | Negative sentiment threshold. |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-key inference route refill rate. |
| `RATE_LIMIT_BURST` | `30` | Per-key inference route burst. |
| `ALLOWED_ORIGINS` | `http://localhost:8088,http://127.0.0.1:8088` | CORS origin policy. Use `*` only for isolated local debugging. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | Enables OTLP trace export when built with `tracing-otlp`. |
