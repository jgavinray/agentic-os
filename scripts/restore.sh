#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = "" ]; then
  echo "usage: $0 <backup.tar.gz>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="$1"
COMPOSE="${COMPOSE:-docker compose}"
QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
POSTGRES_SERVICE="${POSTGRES_SERVICE:-postgres}"
POSTGRES_USER="${POSTGRES_USER:-agent}"
POSTGRES_DB="${POSTGRES_DB:-agentstack}"
CAPTURE_POSTGRES_DB="${CAPTURE_POSTGRES_DB:-agentstack_capture}"

workdir="$(mktemp -d "${TMPDIR:-/tmp}/agentic-os-restore.XXXXXX")"
trap 'rm -rf "$workdir"' EXIT

tar -C "$workdir" -xzf "$ARCHIVE"
test -f "$workdir/manifest.json"

eval "$(python3 - "$workdir/manifest.json" <<'PY'
import json, shlex, sys
with open(sys.argv[1]) as fh:
    data = json.load(fh)
print(f"postgres_dump={shlex.quote(data.get('postgres_dump') or 'postgres/agentstack.sql')}")
print(f"capture_dump_rel={shlex.quote(data.get('capture_postgres_dump') or '')}")
print(f"collection={shlex.quote(data.get('qdrant_collection') or 'agent_events')}")
print(f"snapshot_rel={shlex.quote(data.get('qdrant_snapshot') or '')}")
PY
)"

test -f "$workdir/$postgres_dump"

echo "restoring Postgres ($POSTGRES_DB)"
$COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
  -v ON_ERROR_STOP=1 \
  -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"
$COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
  -v ON_ERROR_STOP=1 < "$workdir/$postgres_dump"

if [ -n "$capture_dump_rel" ] && [ -f "$workdir/$capture_dump_rel" ]; then
  echo "restoring Postgres capture ($CAPTURE_POSTGRES_DB)"
  capture_exists="$($COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d postgres -tAc \
    "SELECT 1 FROM pg_database WHERE datname = '$CAPTURE_POSTGRES_DB'" | tr -d '[:space:]')"
  if [ "$capture_exists" != "1" ]; then
    $COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d postgres \
      -v ON_ERROR_STOP=1 \
      -c "CREATE DATABASE \"$CAPTURE_POSTGRES_DB\" OWNER \"$POSTGRES_USER\";"
  fi
  $COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$CAPTURE_POSTGRES_DB" \
    -v ON_ERROR_STOP=1 \
    -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"
  $COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$CAPTURE_POSTGRES_DB" \
    -v ON_ERROR_STOP=1 < "$workdir/$capture_dump_rel"
fi

if [ -n "$snapshot_rel" ]; then
  snapshot_path="$workdir/$snapshot_rel"
  test -f "$snapshot_path"
  echo "restoring Qdrant collection $collection"
  curl -fsS -X PUT \
    "$QDRANT_URL/collections/$collection/snapshots/upload?priority=snapshot" \
    -F "snapshot=@$snapshot_path" >/dev/null
else
  echo "no Qdrant snapshot in archive; skipping Qdrant restore"
fi

echo "verifying stores"
$COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
  -v ON_ERROR_STOP=1 -c "SELECT count(*) FROM agent_events;" >/dev/null
if [ -n "$capture_dump_rel" ] && [ -f "$workdir/$capture_dump_rel" ]; then
  $COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d "$CAPTURE_POSTGRES_DB" \
    -v ON_ERROR_STOP=1 -c "SELECT count(*) FROM raw_http_exchanges;" >/dev/null
fi
if [ -n "$snapshot_rel" ]; then
  curl -fsS "$QDRANT_URL/collections/$collection" >/dev/null
fi

echo "restore complete"
