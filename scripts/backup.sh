#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKUP_DIR="${BACKUP_DIR:-$ROOT/backups}"
COMPOSE="${COMPOSE:-docker compose}"
QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
QDRANT_COLLECTION="${QDRANT_COLLECTION:-agent_events}"
INCLUDE_QDRANT="${INCLUDE_QDRANT:-auto}"
POSTGRES_SERVICE="${POSTGRES_SERVICE:-postgres}"
POSTGRES_USER="${POSTGRES_USER:-agent}"
POSTGRES_DB="${POSTGRES_DB:-agentstack}"
CAPTURE_POSTGRES_DB="${CAPTURE_POSTGRES_DB:-agentstack_capture}"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
workdir="$(mktemp -d "${TMPDIR:-/tmp}/agentic-os-backup.XXXXXX")"
trap 'rm -rf "$workdir"' EXIT

mkdir -p "$BACKUP_DIR" "$workdir/postgres" "$workdir/qdrant"

echo "creating Postgres dump ($POSTGRES_DB)" >&2
$COMPOSE exec -T "$POSTGRES_SERVICE" pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB" \
  > "$workdir/postgres/agentstack.sql"

capture_dump_rel=""
capture_exists="$($COMPOSE exec -T "$POSTGRES_SERVICE" psql -U "$POSTGRES_USER" -d postgres -tAc \
  "SELECT 1 FROM pg_database WHERE datname = '$CAPTURE_POSTGRES_DB'" | tr -d '[:space:]')"
if [ "$capture_exists" = "1" ]; then
  echo "creating Postgres capture dump ($CAPTURE_POSTGRES_DB)" >&2
  $COMPOSE exec -T "$POSTGRES_SERVICE" pg_dump -U "$POSTGRES_USER" "$CAPTURE_POSTGRES_DB" \
    > "$workdir/postgres/agentstack_capture.sql"
  capture_dump_rel="postgres/agentstack_capture.sql"
fi

do_qdrant=0
case "$INCLUDE_QDRANT" in
  true|1|yes)
    do_qdrant=1
    ;;
  false|0|no)
    do_qdrant=0
    ;;
  auto)
    if curl -fsS --max-time 3 "$QDRANT_URL/collections/$QDRANT_COLLECTION" >/dev/null 2>&1; then
      do_qdrant=1
    else
      echo "Qdrant not reachable at $QDRANT_URL (lean mode); skipping Qdrant snapshot" >&2
    fi
    ;;
  *)
    echo "invalid INCLUDE_QDRANT=$INCLUDE_QDRANT (expected auto|true|false)" >&2
    exit 2
    ;;
esac

qdrant_snapshot_rel=""
if [ "$do_qdrant" -eq 1 ]; then
  echo "creating Qdrant snapshot" >&2
  snapshot_json="$(curl -fsS -X POST "$QDRANT_URL/collections/$QDRANT_COLLECTION/snapshots")"
  snapshot_name="$(SNAPSHOT_JSON="$snapshot_json" python3 - <<'PY'
import json, os
payload = json.loads(os.environ["SNAPSHOT_JSON"])
print(payload.get("result", {}).get("name", ""))
PY
)"

  if [ -z "$snapshot_name" ]; then
    echo "failed to parse Qdrant snapshot name" >&2
    exit 1
  fi

  curl -fsS \
    "$QDRANT_URL/collections/$QDRANT_COLLECTION/snapshots/$snapshot_name" \
    -o "$workdir/qdrant/$snapshot_name"
  qdrant_snapshot_rel="qdrant/$snapshot_name"
fi

CREATED_AT="$timestamp" \
POSTGRES_DUMP="postgres/agentstack.sql" \
CAPTURE_DUMP_REL="$capture_dump_rel" \
QDRANT_COLLECTION="$QDRANT_COLLECTION" \
QDRANT_SNAPSHOT_REL="$qdrant_snapshot_rel" \
python3 - "$workdir/manifest.json" <<'PY'
import json, os, sys
manifest = {
    "created_at": os.environ["CREATED_AT"],
    "postgres_dump": os.environ["POSTGRES_DUMP"],
    "capture_postgres_dump": os.environ["CAPTURE_DUMP_REL"] or None,
    "qdrant_collection": os.environ["QDRANT_COLLECTION"],
    "qdrant_snapshot": os.environ["QDRANT_SNAPSHOT_REL"] or None,
}
with open(sys.argv[1], "w") as fh:
    json.dump(manifest, fh, indent=2)
    fh.write("\n")
PY

tar_items=(manifest.json postgres)
if [ -n "$qdrant_snapshot_rel" ]; then
  tar_items+=(qdrant)
fi

archive="$BACKUP_DIR/agentic-os-backup-$timestamp.tar.gz"
tar -C "$workdir" -czf "$archive" "${tar_items[@]}"
echo "$archive"
