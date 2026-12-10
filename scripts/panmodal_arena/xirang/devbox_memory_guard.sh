#!/bin/bash
# Keep MegaCorpus processes on the dev box (4 cores, 8 GiB, shared with the general file hub that training jobs
# depend on) from ever pressing the file hub out of memory. Every 5 s, each process of this user whose command line
# matches MEGACORPUS_DEVBOX_PATTERN gets oom_score_adj 1000 (so the kernel kills it before the file hub), and one
# whose anonymous resident memory exceeds MEGACORPUS_DEVBOX_MAX_ANON_GIB (default 3) is sent SIGTERM, then SIGKILL
# 10 s later if it is still alive. The ingestion hub is recognised by the exact pid start_megacorpus_hub.sh records
# (MEGACORPUS_HUB_PIDFILE), never by name: it gets oom_score_adj 1000 but is never signalled, since every ingestion
# worker depends on it. Run once, detached:  nohup setsid bash devbox_memory_guard.sh >> <log> 2>&1 &
PATTERN="${MEGACORPUS_DEVBOX_PATTERN:-stream_xirang_panmodal_megacorpus|megacorpus_ingest_orchestrator|build_dual_track_index|extract_colabfold_membership|gzip -dc|tar -x|tar -tv|curl -fsSL}"
MAX_KIB=$(( ${MEGACORPUS_DEVBOX_MAX_ANON_GIB:-3} * 1024 * 1024 ))
HUB_PIDFILE="${MEGACORPUS_HUB_PIDFILE:-/home/dataset-assist-0/liuzipeng/s3_5_panmodal_megacorpus/logs/megacorpus_ingest/hub.pid}"
echo "[$(date -u +%FT%TZ)] guarding '$PATTERN' at ${MEGACORPUS_DEVBOX_MAX_ANON_GIB:-3} GiB anonymous memory; hub pid file $HUB_PIDFILE"
while true; do
  hub=$(cat "$HUB_PIDFILE" 2>/dev/null)
  for p in $(pgrep -u "$(id -u)" -f "$PATTERN"); do
    [ "$p" = "$$" ] && continue
    echo 1000 > "/proc/$p/oom_score_adj" 2>/dev/null
    [ "$p" = "$hub" ] && continue
    anon=$(awk '/^RssAnon:/ {print $2}' "/proc/$p/status" 2>/dev/null)
    if [ "${anon:-0}" -gt "$MAX_KIB" ]; then
      echo "[$(date -u +%FT%TZ)] pid $p uses $(( anon / 1024 )) MiB anonymous memory; terminating $(ps -o comm= -p "$p")"  # never log arguments: they can carry the hub token
      kill -TERM "$p" 2>/dev/null
      ( sleep 10; kill -KILL "$p" 2>/dev/null ) &
    fi
  done
  sleep 5
done
