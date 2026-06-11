#!/usr/bin/env bash
set -euo pipefail

# bench/run.sh — run canonical worker tasks through the full stack.
#
# Usage:
#   bench/run.sh              # run all tasks in tasks.json
#   bench/run.sh <task-id>    # run only the matching task
#
# Each task gets a fresh scratch repo (fixture copy + git seed),
# then the worker is invoked exactly as documented in CLAUDE.md
# "Headless Claude Through Orchestrator".
#
# Results land in bench/results/<run-id>/  (gitignored).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS_FILE="${SCRIPT_DIR}/tasks.json"
RESULTS_DIR="${SCRIPT_DIR}/results"

# ── resolve task list ────────────────────────────────────────────────
if [[ $# -gt 0 ]]; then
  TASK_IDS=("$@")
else
  mapfile -t TASK_IDS < <(jq -r '.[].id' "$TASKS_FILE")
fi

# ── run-id = UTC timestamp of bench invocation ───────────────────────
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="${RESULTS_DIR}/${RUN_ID}"
mkdir -p "$RUN_DIR"

echo "=== bench run ${RUN_ID} ==="
echo "tasks: ${TASK_IDS[*]}"
echo "results: ${RUN_DIR}"
echo ""

# ── per-task loop ────────────────────────────────────────────────────
for TASK_ID in "${TASK_IDS[@]}"; do

  # ── task manifest entry ────────────────────────────────────────────
  TASK_JSON=$(jq -r --arg id "$TASK_ID" '.[] | select(.id == $id)' "$TASKS_FILE")
  if [[ -z "$TASK_JSON" ]]; then
    echo "[SKIP] unknown task-id: ${TASK_ID}"
    continue
  fi

  FIXTURE_REL=$(echo "$TASK_JSON" | jq -r '.fixture')
  PROMPT=$(echo "$TASK_JSON" | jq -r '.prompt')

  FIXTURE_ABS="${SCRIPT_DIR}/${FIXTURE_REL}"

  echo "--- task: ${TASK_ID} ---"

  # ── 1. fresh workdir from fixture ──────────────────────────────────
  WORKDIR=$(mktemp -d /tmp/bench-XXXX)
  cp -a "${FIXTURE_ABS}/." "${WORKDIR}/"
  rm -rf "${WORKDIR}/target" "${WORKDIR}/Cargo.lock" 2>/dev/null || true
  (
    cd "$WORKDIR"
    git init -q
    git add -A
    git commit -q -m "seed" --allow-empty
  )

  # ── 2. record start_ts ────────────────────────────────────────────
  START_TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  META_FILE="${RUN_DIR}/${TASK_ID}.meta"

  # ── 3. invoke worker ───────────────────────────────────────────────
  #    Exact invocation from CLAUDE.md "Headless Claude Through Orchestrator"
  #    with --max-turns 25, run from inside the workdir.
  LOG_FILE="${RUN_DIR}/${TASK_ID}.log"

  EXIT_CODE=0
  (
    cd "$WORKDIR"
    CLAUDE_CONFIG_DIR="${SCRIPT_DIR}/../worker-profile" \
    ANTHROPIC_BASE_URL=http://localhost:8088 \
    ANTHROPIC_AUTH_TOKEN=sk-agent-clean-002 \
    ANTHROPIC_API_KEY=sk-agent-clean-002 \
    claude -p \
      --model opus \
      --max-turns 25 \
      --dangerously-skip-permissions \
      --strict-mcp-config \
      --mcp-config '{"mcpServers":{}}' \
      -- "${PROMPT}"
  ) >"${LOG_FILE}" 2>&1 \
    || EXIT_CODE=$?

  # ── 4. end_ts + post-test ──────────────────────────────────────────
  END_TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  POST_TEST="fail"
  if (cd "$WORKDIR" && cargo test --quiet 2>/dev/null); then
    POST_TEST="pass"
  fi

  # ── 5. write meta ──────────────────────────────────────────────────
  cat >"$META_FILE" <<EOF
task_id=${TASK_ID}
workdir=${WORKDIR}
start_ts=${START_TS}
end_ts=${END_TS}
exit_code=${EXIT_CODE}
post_test=${POST_TEST}
prompt=${PROMPT}
EOF

  echo "  exit_code=${EXIT_CODE}  post_test=${POST_TEST}  log=${LOG_FILE}"
  echo "  workdir=${WORKDIR}"
  echo ""
done

echo "=== bench run ${RUN_ID} complete — results in ${RUN_DIR} ==="
