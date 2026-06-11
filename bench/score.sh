#!/usr/bin/env bash
set -euo pipefail

# bench/score.sh — score a completed bench run against the capture DB.
#
# Usage:
#   bench/score.sh <run-id>
#
# Reads meta files from bench/results/<run-id>/, queries Postgres for
# rows between each task's start_ts and end_ts, and emits
# bench/results/<run-id>/report.md.
#
# Exit code 0 if all tasks are within expectations, 1 otherwise.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS_FILE="${SCRIPT_DIR}/tasks.json"
RESULTS_DIR="${SCRIPT_DIR}/results"

# ── validate args ────────────────────────────────────────────────────
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <run-id>" >&2
  exit 1
fi

RUN_ID="$1"
RUN_DIR="${RESULTS_DIR}/${RUN_ID}"

if [[ ! -d "$RUN_DIR" ]]; then
  echo "Error: run directory not found: ${RUN_DIR}" >&2
  exit 1
fi

# ── DB helpers ───────────────────────────────────────────────────────
# litellm_call_ledger lives in agentstack; raw_http_exchanges and
# tool_mediation_decisions live in agentstack_capture.
# Both databases are on the same postgres container (service: postgres).

PSQL_CAPTURE="docker compose -f compose.yaml exec -T postgres psql -U agent -d agentstack_capture -t -A"
PSQL_MAIN="docker compose -f compose.yaml exec -T postgres psql -U agent -d agentstack -t -A"

# ── helper: parse a key=value meta file ──────────────────────────────
meta_get() {
  local file="$1" key="$2"
  grep "^${key}=" "$file" | head -1 | cut -d= -f2-
}

# ── collect task meta files ──────────────────────────────────────────
META_FILES=()
for f in "${RUN_DIR}"/*.meta; do
  [[ -f "$f" ]] && META_FILES+=("$f")
done

if [[ ${#META_FILES[@]} -eq 0 ]]; then
  echo "Error: no .meta files in ${RUN_DIR}" >&2
  exit 1
fi

# ── build report ─────────────────────────────────────────────────────
REPORT="${RUN_DIR}/report.md"
ANY_FAIL=false

cat >"$REPORT" <<'HEADER'
# Bench Report

| task | turns | edits | validation | first_req_bytes | post_test | within_expect |
|------|-------|-------|------------|-----------------|-----------|---------------|
HEADER

for META_FILE in "${META_FILES[@]}"; do
  TASK_ID=$(meta_get "$META_FILE" "task_id")
  START_TS=$(meta_get "$META_FILE" "start_ts")
  END_TS=$(meta_get "$META_FILE" "end_ts")
  POST_TEST=$(meta_get "$META_FILE" "post_test")

  # ── look up expectations from tasks.json ───────────────────────────
  MIN_EDITS=$(jq -r --arg id "$TASK_ID" '.[] | select(.id == $id) | .expect.min_edits // 0' "$TASKS_FILE")
  MAX_TURNS=$(jq -r --arg id "$TASK_ID" '.[] | select(.id == $id) | .expect.max_turns // 999' "$TASKS_FILE")
  VAL_REQUIRED=$(jq -r --arg id "$TASK_ID" '.[] | select(.id == $id) | .expect.validation_required // false' "$TASKS_FILE")

  # ── turns: count litellm_call_ledger rows in window ────────────────
  # Schema: agentstack.litellm_call_ledger.created_at (timestamptz)
  TURNS=$($PSQL_MAIN -c "
    SELECT count(*)
    FROM litellm_call_ledger
    WHERE created_at >= '${START_TS}'::timestamptz
      AND created_at <= '${END_TS}'::timestamptz;
  ")

  # ── edits: any agent_events row with validation_gate.edits_observed = true ──
  # Schema: agentstack.agent_events.metadata (jsonb), created_at (timestamptz)
  EDITS=$($PSQL_MAIN -c "
    SELECT count(*)
    FROM agent_events
    WHERE created_at >= '${START_TS}'::timestamptz
      AND created_at <= '${END_TS}'::timestamptz
      AND (metadata->'validation_gate'->>'edits_observed')::boolean = true;
  ")

  # ── validation: any agent_events row with validation_gate.validation_observed = true ──
  VALIDATION=$($PSQL_MAIN -c "
    SELECT count(*)
    FROM agent_events
    WHERE created_at >= '${START_TS}'::timestamptz
      AND created_at <= '${END_TS}'::timestamptz
      AND (metadata->'validation_gate'->>'validation_observed')::boolean = true;
  ")

  # ── first_req_bytes: smallest request body among raw_http_exchanges ──
  # Schema: agentstack_capture.raw_http_exchanges.raw_request_body (bytea),
  #         received_at (timestamptz)
  FIRST_REQ_BYTES=$($PSQL_CAPTURE -c "
    SELECT min(length(raw_request_body))
    FROM raw_http_exchanges
    WHERE received_at >= '${START_TS}'::timestamptz
      AND received_at <= '${END_TS}'::timestamptz;
  ")
  # Handle NULL (no exchanges in window)
  FIRST_REQ_BYTES=${FIRST_REQ_BYTES:-0}

  # ── within_expect check ────────────────────────────────────────────
  WITHIN=true

  if [[ "$TURNS" -gt "$MAX_TURNS" ]]; then
    WITHIN=false
  fi

  if [[ "$EDITS" -lt "$MIN_EDITS" ]]; then
    WITHIN=false
  fi

  if [[ "$VAL_REQUIRED" == "true" && "$VALIDATION" -eq 0 ]]; then
    WITHIN=false
  fi

  if [[ "$POST_TEST" != "pass" ]]; then
    WITHIN=false
  fi

  if [[ "$WITHIN" == "false" ]]; then
    ANY_FAIL=true
  fi

  # ── emit row ───────────────────────────────────────────────────────
  echo "| ${TASK_ID} | ${TURNS} | ${EDITS} | ${VALIDATION} | ${FIRST_REQ_BYTES} | ${POST_TEST} | ${WITHIN} |" >>"$REPORT"

  echo "  ${TASK_ID}: turns=${TURNS} edits=${EDITS} validation=${VALIDATION} first_req_bytes=${FIRST_REQ_BYTES} post_test=${POST_TEST} within_expect=${WITHIN}"
done

echo ""
echo "Report: ${REPORT}"

if [[ "$ANY_FAIL" == "true" ]]; then
  echo "Result: one or more tasks outside expectations (exit 1)"
  exit 1
else
  echo "Result: all tasks within expectations (exit 0)"
  exit 0
fi
