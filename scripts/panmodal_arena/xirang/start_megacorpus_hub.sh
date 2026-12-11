#!/bin/bash
# Start the MegaCorpus shard hub on the dev box that mounts the shared storage, from the ingestion code copy.
# Usage: MEGACORPUS_HUB_TOKEN=... MEGACORPUS_PYDEPS=<site-packages dir> start_megacorpus_hub.sh <code_dir> <megacorpus_root> <log>
# The token is only read from the environment. Run detached (nohup setsid); the hub verifies each upload once.
# The hub carries the memory guard's marker (MEGACORPUS_DEVBOX_GUARDED=1, see devbox_memory_guard.sh) and its pid goes to
# hub.pid beside the log, which is how the guard knows never to signal it; glibc keeps two malloc arenas instead of one
# per thread, so freed stream buffers do not pile up across a hundred handler threads.
set -euo pipefail
CODE="${1:?code dir}"
ROOT="${2:?megacorpus root}"
LOG="${3:?log path}"
: "${MEGACORPUS_HUB_TOKEN:?}" "${MEGACORPUS_PYDEPS:?}"
export PYTHONPATH="$CODE:$MEGACORPUS_PYDEPS" CUDA_VISIBLE_DEVICES="" MALLOC_ARENA_MAX=2 MEGACORPUS_DEVBOX_GUARDED=1
cd "$CODE"
echo $$ > "$(dirname "$LOG")/hub.pid"  # exec keeps this pid
exec /opt/conda/bin/python3 -u scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py hub-server \
  --megacorpus-root "$ROOT" --bind-host 0.0.0.0 --port 18765 --auth-token "$MEGACORPUS_HUB_TOKEN" \
  --min-free-gib 80 --lease-sec 900 >> "$LOG" 2>&1
