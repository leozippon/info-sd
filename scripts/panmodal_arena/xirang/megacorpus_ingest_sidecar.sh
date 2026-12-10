#!/bin/bash
# Run MegaCorpus ingestion workers as a low-priority sidecar inside a Xirang GPU pod, on the cores training leaves
# idle. One call from a GPU boot script, before or after it starts training:
#   bash megacorpus_ingest_sidecar.sh <n_workers> [cpu_list=16-95] [job_label=$(hostname)]
# It returns at once and always exits 0; training is never waited on or touched. Everything runs detached in its own
# session (a boot script's `wait` does not wait for it) and dies with the pod. Nothing happens unless
# MEGACORPUS_HUB_URL and MEGACORPUS_HUB_TOKEN are set and the hub answers within 10 s. Log:
# /var/tmp/megacorpus_sidecar/sidecar.log. Workers are named sc-<job_label>-<random>-<k> on the hub.
#
# Scratch follows what the pod has; the sidecar writes nowhere but its log directory and one scratch directory:
# - disk (/var/tmp/megacorpus_sidecar), any task kind: each worker may use MEGACORPUS_MAX_SCRATCH_GIB (default 32,
#   enforced by the streamer) plus up to 8 GiB of inputs, and MEGACORPUS_RESERVE_GIB (default 100) of the disk is
#   never used; chosen when it fits all requested workers or more workers than tmpfs would.
# - tmpfs (/dev/shm/megacorpus_sidecar), sequence chunks only (8 GiB work space plus 1 GiB input each): at most half
#   of /dev/shm's free space, and processes plus tmpfs within MEGACORPUS_BUDGET_GIB (default 400) per pod, counting
#   6 GiB of memory per worker (measured peak 3.6 GiB); workers stop taking tasks if training's own /dev/shm use
#   eats into that half.
# Each worker is pinned to <cpu_list> at nice 19 / idle I/O priority, and every process it starts is capped at
# MEGACORPUS_MEM_GIB (default 16) of address space.
N="${1:-0}"
CPUS="${2:-16-95}"
LABEL="$(printf '%s' "${3:-$(hostname)}" | tr -c 'a-zA-Z0-9-' '-' | cut -c1-48)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR=/var/tmp/megacorpus_sidecar
mkdir -p "$LOG_DIR" 2>/dev/null || exit 0
setsid bash -c '
  N=$1 CPUS=$2 LABEL=$3 HERE=$4
  log() { echo "[$(date -u +%FT%TZ)] [megacorpus-sidecar] $*"; }
  [ "$N" -gt 0 ] 2>/dev/null || { log "no workers requested"; exit 0; }
  if [ -z "${MEGACORPUS_HUB_URL:-}" ] || [ -z "${MEGACORPUS_HUB_TOKEN:-}" ]; then log "hub env not set; inert"; exit 0; fi
  if ! curl -fs -m 10 --noproxy "*" -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" -o /dev/null \
      "${MEGACORPUS_HUB_URL}/status"; then  # curl errors stay unprinted: they would show the hub address
    log "hub unreachable; inert"
    exit 0
  fi
  free_gib() { df -P -BG "$1" 2>/dev/null | awk "NR == 2 {sub(\"G\", \"\", \$4); print \$4 + 0}"; }
  reserve="${MEGACORPUS_RESERVE_GIB:-100}"
  scratch="${MEGACORPUS_MAX_SCRATCH_GIB:-32}"
  budget="${MEGACORPUS_BUDGET_GIB:-400}"
  disk=$(free_gib /var/tmp); shm=$(free_gib /dev/shm)
  n_disk=$(( (${disk:-0} - reserve - 1) / (scratch + 8) ))
  n_mem=$(( (budget - 2) / 6 ))
  n_disk=$(( n_disk < n_mem ? n_disk : n_mem ))
  n_shm=$(( (${shm:-0} / 2 - 2) / 9 ))
  n_shm_budget=$(( (budget - 2) / (9 + 6) ))
  n_shm=$(( n_shm < n_shm_budget ? n_shm : n_shm_budget ))
  if [ "$n_disk" -ge "$N" ] || [ "$n_disk" -ge "$n_shm" ]; then
    n=$(( N < n_disk ? N : n_disk )); base=/var/tmp/megacorpus_sidecar; kinds=""; min_free=$reserve
  else
    n=$(( N < n_shm ? N : n_shm )); base=/dev/shm/megacorpus_sidecar; kinds=named_seq_chunk; scratch=8
    min_free=$(( shm - n * 9 - 2 ))  # the rest of /dev/shm stays with training
  fi
  [ "$n" -gt 0 ] || { log "no room: /var/tmp free ${disk:-?} GiB, /dev/shm free ${shm:-?} GiB; inert"; exit 0; }
  mkdir -p "$base/home" || { log "cannot create $base; inert"; exit 0; }
  log "starting $n workers in $base (task kinds: ${kinds:-any}) on cpus $CPUS as sc-$LABEL (requested $N;" \
    "/var/tmp free ${disk} GiB, /dev/shm free ${shm} GiB)"
  exec env HOME="$base/home" MEGACORPUS_SCRATCH_ROOT="$base" MEGACORPUS_WORKERS="$n" MEGACORPUS_CPUS="$CPUS" \
    MEGACORPUS_MEM_GIB="${MEGACORPUS_MEM_GIB:-16}" MEGACORPUS_MIN_FREE_GIB="$min_free" \
    MEGACORPUS_MAX_SCRATCH_GIB="$scratch" MEGACORPUS_TASK_KINDS="$kinds" nice -n 19 \
    bash "$HERE/boot_megacorpus_ingest_worker.sh" "sc-${LABEL}-$(od -An -N3 -tx1 /dev/urandom | tr -d " \n")" \
    "${MEGACORPUS_CODE_BUNDLE:-_bundles/infosd_megacorpus_ingest.tar}" \
    "${MEGACORPUS_SHIELD_BUNDLE:-_bundles/shield_homolog_m500_m1000_cath42.tar}"
' megacorpus-sidecar "$N" "$CPUS" "$LABEL" "$HERE" < /dev/null >> "$LOG_DIR/sidecar.log" 2>&1 &
exit 0
