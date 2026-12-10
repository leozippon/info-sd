#!/bin/bash
# Bootstrap one MegaCorpus ingestion worker on a 0-GPU Xirang CPU pod (no shared-storage mount).
# Usage: MEGACORPUS_HUB_URL=... MEGACORPUS_HUB_TOKEN=... boot_megacorpus_ingest_worker.sh <worker_id> <code_bundle_rel> <shield_bundle_rel>
# Bundle paths are relative to the megacorpus root served by the hub. Scratch lives on the pod's root overlay disk
# (/var/tmp), never in the 4 GB /dev/shm; the hub address and token are only ever read from the environment.
set -euo pipefail
WORKER_ID="${1:?worker_id}"
CODE_BUNDLE="${2:?code bundle rel path}"
SHIELD_BUNDLE="${3:?shield bundle rel path}"
: "${MEGACORPUS_HUB_URL:?}" "${MEGACORPUS_HUB_TOKEN:?}"

PY=/opt/conda/bin/python3
ROOT="/var/tmp/megacorpus_ingest_${WORKER_ID}"
rm -rf "$ROOT"
mkdir -p "$ROOT/repo" "$ROOT/deps" "$ROOT/shield" "$ROOT/scratch/tmp"
export TMPDIR="$ROOT/scratch/tmp" CUDA_VISIBLE_DEVICES="" PLM_GIT_WORKTREE_DIRTY=0
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY  # the hub is on the cluster network

fetch() {  # fetch <rel> | tar -x into <dir>
  curl -fsS --retry 5 --retry-delay 10 --noproxy '*' -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" \
    "${MEGACORPUS_HUB_URL}/file/$1" | tar -xf - -C "$2"
}
fetch "$CODE_BUNDLE" "$ROOT/repo"
fetch "_bundles/pydeps_cp311.tar" "$ROOT/deps"
fetch "$SHIELD_BUNDLE" "$ROOT/shield"
chmod +x "$ROOT/shield/bin/diamond" "$ROOT/shield/bin/foldseek"

export PYTHONPATH="$ROOT/repo:$ROOT/deps"
cd "$ROOT/repo"
exec "$PY" -u scripts/panmodal_arena/xirang/megacorpus_ingest_worker.py \
  --worker-id "$WORKER_ID" --scratch "$ROOT/scratch" --shield-dir "$ROOT/shield"
