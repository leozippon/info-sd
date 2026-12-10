#!/bin/bash
# Run MegaCorpus ingestion workers as a low-priority sidecar inside a Xirang GPU pod, on the cores training leaves
# idle. One call from a GPU boot script, before or after it starts training:
#   bash megacorpus_ingest_sidecar.sh <n_workers> [cpu_list=16-95] [job_label=$(hostname)]
# It returns at once and always exits 0; training is never waited on or touched. Everything runs detached in its own
# session (a boot script's `wait` does not wait for it) and dies with the pod. Nothing happens unless
# MEGACORPUS_HUB_URL and MEGACORPUS_HUB_TOKEN are set and the hub answers within 10 s. All files stay under
# MEGACORPUS_SCRATCH_ROOT (default /var/tmp/megacorpus_sidecar; log: sidecar.log there).
# Disk: each worker may use MEGACORPUS_MAX_SCRATCH_GIB (default 32, enforced by the streamer) of work space plus up to
# 8 GiB of downloaded inputs, and MEGACORPUS_RESERVE_GIB (default 100) is never used, so the worker count is cut to
# fit (free - reserve) and a worker takes no task while free space is below reserve + its work budget.
# Each worker is pinned to <cpu_list> at nice 19 / idle I/O priority, and every process it starts is capped at
# MEGACORPUS_MEM_GIB (default 16) of address space. Workers are named sc-<job_label>-<random>-<k> on the hub.
N="${1:-0}"
CPUS="${2:-16-95}"
LABEL="$(printf '%s' "${3:-$(hostname)}" | tr -c 'a-zA-Z0-9-' '-' | cut -c1-48)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${MEGACORPUS_SCRATCH_ROOT:-/var/tmp/megacorpus_sidecar}"
mkdir -p "$BASE" 2>/dev/null || exit 0
setsid bash -c '
  N=$1 CPUS=$2 LABEL=$3 HERE=$4 BASE=$5
  log() { echo "[$(date -u +%FT%TZ)] [megacorpus-sidecar] $*"; }
  [ "$N" -gt 0 ] 2>/dev/null || { log "no workers requested"; exit 0; }
  if [ -z "${MEGACORPUS_HUB_URL:-}" ] || [ -z "${MEGACORPUS_HUB_TOKEN:-}" ]; then log "hub env not set; inert"; exit 0; fi
  if ! curl -fs -m 10 --noproxy "*" -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" -o /dev/null \
      "${MEGACORPUS_HUB_URL}/status"; then  # curl errors stay unprinted: they would show the hub address
    log "hub unreachable; inert"
    exit 0
  fi
  reserve="${MEGACORPUS_RESERVE_GIB:-100}"
  scratch="${MEGACORPUS_MAX_SCRATCH_GIB:-32}"
  free=$(df -P -BG "$BASE" | awk "NR == 2 {sub(\"G\", \"\", \$4); print \$4}")
  fit=$(( (free - reserve - 1) / (scratch + 8) ))  # 1 GiB for code, deps and shield
  n=$(( N < fit ? N : fit ))
  [ "$n" -gt 0 ] || { log "free ${free} GiB leaves no room above the ${reserve} GiB reserve; inert"; exit 0; }
  log "starting ${n} workers on cpus ${CPUS} as sc-${LABEL} (requested ${N}, free ${free} GiB)"
  mkdir -p "$BASE/home"
  exec env HOME="$BASE/home" MEGACORPUS_SCRATCH_ROOT="$BASE" MEGACORPUS_WORKERS="$n" MEGACORPUS_CPUS="$CPUS" \
    MEGACORPUS_MEM_GIB="${MEGACORPUS_MEM_GIB:-16}" MEGACORPUS_MIN_FREE_GIB="$reserve" \
    MEGACORPUS_MAX_SCRATCH_GIB="$scratch" nice -n 19 bash "$HERE/boot_megacorpus_ingest_worker.sh" \
    "sc-${LABEL}-$(od -An -N3 -tx1 /dev/urandom | tr -d " \n")" \
    "${MEGACORPUS_CODE_BUNDLE:-_bundles/infosd_megacorpus_ingest.tar}" \
    "${MEGACORPUS_SHIELD_BUNDLE:-_bundles/shield_homolog_m500_m1000_cath42.tar}"
' megacorpus-sidecar "$N" "$CPUS" "$LABEL" "$HERE" "$BASE" < /dev/null >> "$BASE/sidecar.log" 2>&1 &
exit 0
