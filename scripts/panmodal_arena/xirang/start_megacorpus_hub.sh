#!/bin/bash
# Start the MegaCorpus shard hub on the dev box that mounts the shared storage, from the ingestion code copy.
# Usage: MEGACORPUS_HUB_TOKEN=... MEGACORPUS_PYDEPS=<site-packages dir> start_megacorpus_hub.sh <code_dir> <megacorpus_root> <log>
# The token is only read from the environment. Run detached (nohup setsid); the hub verifies each upload once.
set -euo pipefail
CODE="${1:?code dir}"
ROOT="${2:?megacorpus root}"
LOG="${3:?log path}"
: "${MEGACORPUS_HUB_TOKEN:?}" "${MEGACORPUS_PYDEPS:?}"
export PYTHONPATH="$CODE:$MEGACORPUS_PYDEPS" CUDA_VISIBLE_DEVICES=""
cd "$CODE"
exec /opt/conda/bin/python3 -u scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py hub-server \
  --megacorpus-root "$ROOT" --bind-host 0.0.0.0 --port 18765 --auth-token "$MEGACORPUS_HUB_TOKEN" \
  --min-free-gib 80 --lease-sec 900 >> "$LOG" 2>&1
