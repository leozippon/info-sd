#!/bin/bash
# Run MegaCorpus ingestion workers as a low-priority sidecar inside a Xirang GPU pod, on the cores training leaves
# idle. One call from a GPU boot script, before or after it starts training:
#   bash megacorpus_ingest_sidecar.sh <n_workers> [cpu_list=16-95] [job_label=$(hostname)]
# It returns at once and always exits 0; training is never waited on or touched. Everything runs detached in its own
# session (a boot script's `wait` does not wait for it) and dies with the pod. Nothing happens unless
# MEGACORPUS_HUB_URL and MEGACORPUS_HUB_TOKEN are set and the hub serves the code-bundle pointer; a hub too busy to
# answer (GPU jobs moving checkpoints through the same network) is retried every 30 s for MEGACORPUS_HUB_WAIT_SEC
# (default 1800) before the sidecar gives up. Log: /var/tmp/megacorpus_sidecar/sidecar.log; GPU pods have no shared
# mount, so once the hub answers, the log up to the start decision (or the reason for staying inert) is also staged on
# the hub as logs/ingest_sidecars/sc-<job_label>-<random>.log. Workers are named sc-<job_label>-<random><h|s|q>-<k>.
#
# At most MEGACORPUS_MAX_WORKERS (default 18, i.e. 72 of the pod-wide CPU quota) workers run, whatever is requested.
# Every sidecar process has oom_score_adj 1000, so under memory pressure the kernel kills it before training.
# Scratch follows what the pod has; the sidecar writes nowhere but its log directory and one scratch directory:
# - disk (/var/tmp/megacorpus_sidecar), any task kind: each worker may use MEGACORPUS_MAX_SCRATCH_GIB (default 32,
#   enforced by the streamer) plus up to 8 GiB of inputs, and MEGACORPUS_RESERVE_GIB (default 100) of the disk is
#   never used; chosen when it fits all requested workers or more workers than tmpfs would.
# - tmpfs (/dev/shm/megacorpus_sidecar): at most half of /dev/shm's free space, and processes plus tmpfs within
#   MEGACORPUS_BUDGET_GIB (default 400) per pod, counting 6 GiB of memory per worker (measured peak 3.6 GiB).
#   One worker is a heavy-staging worker when it fits (32 GiB of tmpfs scratch and a 48 GiB address-space cap,
#   counted as 80 GiB): it alone takes sidecar_heavy_staging tasks (memory-heavy staging steps that the 8 GiB dev box
#   cannot run, each declaring its memory and scratch), then structure slices and other tasks when none are left.
#   As many other workers as fit are structure workers (12 GiB each: a 4.6 GB slice extracted as it streams in, plus
#   7 GiB of work space for ~6 MB shards), taking structure slices first and other tasks when none are left; the
#   rest take sequence chunks and shield delta screens of single shards (9 GiB each).
#   Workers stop taking tasks if training's own /dev/shm use eats into that half.
# Each worker is pinned to <cpu_list> at nice 19 / idle I/O priority, and every process it starts is capped at
# MEGACORPUS_MEM_GIB (default 16; 32 for structure workers, whose Foldseek reserves more address space; 48 for the
# heavy-staging worker) of address space.
N="${1:-0}"
CPUS="${2:-16-95}"
LABEL="$(printf '%s' "${3:-$(hostname)}" | tr -c 'a-zA-Z0-9-' '-' | cut -c1-48)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=/var/tmp/megacorpus_sidecar/sidecar.log
mkdir -p "$(dirname "$LOG")" 2>/dev/null || exit 0
setsid bash -c '
  N=$1 CPUS=$2 LABEL=$3 HERE=$4 LOG=$5
  log() { echo "[$(date -u +%FT%TZ)] [megacorpus-sidecar] $*"; }
  id="sc-${LABEL}-$(od -An -N3 -tx1 /dev/urandom | tr -d " \n")"
  report() {  # stage this log on the hub: the only place a GPU pod can show its boot outcome
    curl -fs -m 60 --noproxy "*" -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" -T "$LOG" -o /dev/null \
      "${MEGACORPUS_HUB_URL}/stage_file/logs/ingest_sidecars/${id}.log" || log "could not stage this log on the hub"
  }
  echo 1000 > /proc/self/oom_score_adj 2>/dev/null || log "could not raise oom_score_adj"  # inherited by every child
  [ "$N" -gt 0 ] 2>/dev/null || { log "no workers requested"; exit 0; }
  max_workers="${MEGACORPUS_MAX_WORKERS:-18}"
  N=$(( N < max_workers ? N : max_workers ))
  if [ -z "${MEGACORPUS_HUB_URL:-}" ] || [ -z "${MEGACORPUS_HUB_TOKEN:-}" ]; then log "hub env not set; inert"; exit 0; fi
  code_bundle="${MEGACORPUS_CODE_BUNDLE:-_bundles/infosd_megacorpus_ingest.tar}"
  waited=0 wait_max="${MEGACORPUS_HUB_WAIT_SEC:-1800}"
  until curl -fs -m 30 --noproxy "*" -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" -o /dev/null \
      "${MEGACORPUS_HUB_URL}/file/${code_bundle}.current"; do  # curl errors stay unprinted: they show the hub address
    [ "$waited" -lt "$wait_max" ] || { log "hub not answering for ${waited} s; inert"; exit 0; }
    [ "$waited" -gt 0 ] || log "hub not answering; retrying every 30 s for up to ${wait_max} s"
    sleep 30; waited=$(( waited + 30 ))
  done
  [ "$waited" -eq 0 ] || log "hub answered after ${waited} s"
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
  group() {  # <n_workers> <id_suffix> <task_kinds> <max_scratch_gib> <mem_gib>: one boot script per worker group
    [ "$1" -gt 0 ] || return 0
    env HOME="$base/home" MEGACORPUS_SCRATCH_ROOT="$base" MEGACORPUS_WORKERS="$1" MEGACORPUS_CPUS="$CPUS" \
      MEGACORPUS_MEM_GIB="${MEGACORPUS_MEM_GIB:-$5}" MEGACORPUS_MIN_FREE_GIB="$min_free" \
      MEGACORPUS_MAX_SCRATCH_GIB="$4" MEGACORPUS_TASK_KINDS="$3" nice -n 19 \
      bash "$HERE/boot_megacorpus_ingest_worker.sh" "${id}$2" "$code_bundle" \
      "${MEGACORPUS_SHIELD_BUNDLE:-_bundles/shield_homolog_m500_m1000_cath42.tar}" &
  }
  heavy_scratch=32 heavy_mem=48
  if [ "$n_disk" -ge "$N" ] || [ "$n_disk" -ge "$n_shm" ]; then
    n=$(( N < n_disk ? N : n_disk )); base=/var/tmp/megacorpus_sidecar; min_free=$reserve; n_struct=0; n_heavy=0
  else
    n=$(( N < n_shm ? N : n_shm )); base=/dev/shm/megacorpus_sidecar
    # one worker becomes the heavy-staging worker if its tmpfs and memory fit beside n - 1 sequence workers
    n_heavy=0
    if [ "$n" -ge 1 ] && [ $(( shm / 2 - 2 - (n - 1) * 9 - heavy_scratch )) -ge 0 ] \
        && [ $(( budget - 2 - (n - 1) * 15 - heavy_scratch - heavy_mem )) -ge 0 ]; then n_heavy=1; fi
    n_rest=$(( n - n_heavy ))
    # each structure worker needs 3 GiB more tmpfs than a sequence worker (12 vs 9), within both limits
    n_struct=$(( (shm / 2 - 2 - n_heavy * heavy_scratch - n_rest * 9) / 3 ))
    n_mem=$(( (budget - 2 - n_heavy * (heavy_scratch + heavy_mem) - n_rest * 15) / 3 ))
    n_struct=$(( n_struct < n_mem ? n_struct : n_mem )); n_struct=$(( n_struct < n_rest ? n_struct : n_rest ))
    # the rest of /dev/shm stays with training
    min_free=$(( shm - n_heavy * heavy_scratch - n_struct * 12 - (n_rest - n_struct) * 9 - 2 ))
  fi
  [ "$n" -gt 0 ] || { log "no room: /var/tmp free ${disk:-?} GiB, /dev/shm free ${shm:-?} GiB; inert"; report; exit 0; }
  mkdir -p "$base/home" || { log "cannot create $base; inert"; report; exit 0; }
  log "starting $n workers in $base ($n_heavy heavy-staging, $n_struct structure-first) on cpus $CPUS as $id" \
    "(requested $N; /var/tmp free ${disk} GiB, /dev/shm free ${shm} GiB)"
  report
  if [ "$base" = /var/tmp/megacorpus_sidecar ]; then
    group "$n" q "" "$scratch" 16
  else
    group "$n_heavy" h sidecar_heavy_staging,struct3d_foldseek_flat,named_seq_chunk,shield_delta_screen \
      "$heavy_scratch" "$heavy_mem"
    group "$n_struct" s struct3d_foldseek_flat,named_seq_chunk,shield_delta_screen 7 32
    group "$(( n - n_heavy - n_struct ))" q named_seq_chunk,shield_delta_screen 8 16
  fi
  wait
' megacorpus-sidecar "$N" "$CPUS" "$LABEL" "$HERE" "$LOG" < /dev/null >> "$LOG" 2>&1 &
exit 0
