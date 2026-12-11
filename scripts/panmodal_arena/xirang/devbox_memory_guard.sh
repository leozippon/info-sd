#!/bin/bash
# Keep MegaCorpus processes on the dev box from pressing its memory cgroup (8 GiB including page cache, shared with the
# general file hub that training jobs depend on and with other people's work) into an out-of-memory kill.
# Targets carry the environment marker MEGACORPUS_DEVBOX_GUARDED=1, exported only by our own launchers
# (start_megacorpus_hub.sh, run_megacorpus_ingest_plan.sh) and inherited by their children; the guard reads it from
# /proc/<pid>/environ, so no other process can match whatever its name or arguments. Every 5 s each target gets
# oom_score_adj 1000, a small head start only (this container's default is 995, worth about 41 MiB at 8 GiB), and one
# whose anonymous resident memory exceeds MEGACORPUS_DEVBOX_MAX_ANON_GIB (default 3) is sent SIGTERM, then SIGKILL 10 s
# later if that pid still carries the marker. The ingestion hub (its exact pid in MEGACORPUS_HUB_PIDFILE) is never
# signalled, since every ingestion worker depends on it. Each kill is logged with the target's identity (pid, ppid,
# uid, start time, name, script, anonymous and file memory; never its arguments, which can carry the hub token), and each
# rise of the cgroup's OOM-kill counter with the processes above 256 MiB anonymous memory that vanished since the
# previous sweep. Run once, detached and unmarked:
#   env -u MEGACORPUS_DEVBOX_GUARDED nohup setsid bash devbox_memory_guard.sh >> <log> 2>&1 < /dev/null &
MARK=MEGACORPUS_DEVBOX_GUARDED=1
GIB="${MEGACORPUS_DEVBOX_MAX_ANON_GIB:-3}"; MAX_KIB=$(( GIB * 1024 * 1024 ))
HUB_PIDFILE="${MEGACORPUS_HUB_PIDFILE:-/home/dataset-assist-0/liuzipeng/s3_5_panmodal_megacorpus/logs/megacorpus_ingest/hub.pid}"
OOM_CONTROL=/sys/fs/cgroup/memory/memory.oom_control
ts() { date -u +%FT%TZ; }
oom_kills() { awk '$1 == "oom_kill" {print $2}' "$OOM_CONTROL" 2>/dev/null; }
identity() {
  local s c
  s=$(awk '/^(Name|PPid|Uid|RssAnon|RssFile):/ {k = tolower(substr($1, 1, length($1) - 1));
        printf ", %s %s%s", k, $2, (k ~ /^rss/ ? " kB" : "")}' "/proc/$1/status" 2>/dev/null)
  c=$({ tr '\0' '\n' < "/proc/$1/cmdline"; } 2>/dev/null | grep -m1 -E '\.(py|sh)$')
  echo "pid $1${s}, script ${c:-none}, started $(ps -o lstart= -p "$1" 2>/dev/null)"
}
case "$(tr '\0' '\n' < /proc/$$/environ)" in *"$MARK"*) echo "the guard must not carry $MARK itself" >&2; exit 2;; esac
oom_seen=$(oom_kills)
echo "[$(ts)] guarding processes marked $MARK at $GIB GiB anonymous memory; hub pid file $HUB_PIDFILE; cgroup OOM kills so far ${oom_seen:-unavailable}"
declare -A big_prev=()
while true; do
  hub=$(cat "$HUB_PIDFILE" 2>/dev/null)
  for f in $(grep -lxzF "$MARK" /proc/[0-9]*/environ 2>/dev/null); do
    p=${f#/proc/}; p=${p%/environ}
    echo 1000 > "/proc/$p/oom_score_adj" 2>/dev/null
    [ "$p" = "$hub" ] && continue
    anon=$(awk '/^RssAnon:/ {print $2}' "/proc/$p/status" 2>/dev/null)
    if [ "${anon:-0}" -gt "$MAX_KIB" ]; then
      echo "[$(ts)] SIGTERM to $(identity "$p"): anonymous memory above $GIB GiB; matched by $MARK"
      kill -TERM "$p" 2>/dev/null
      ( sleep 10; grep -qxzF "$MARK" "/proc/$p/environ" 2>/dev/null && kill -KILL "$p" 2>/dev/null \
          && echo "[$(ts)] SIGKILL to pid $p: still alive 10 s after SIGTERM" ) &
    fi
  done
  now=$(oom_kills)
  if [ -n "$now" ] && [ "$now" != "$oom_seen" ]; then
    gone=""; for p in "${!big_prev[@]}"; do [ -d "/proc/$p" ] || gone+=" | ${big_prev[$p]}"; done
    echo "[$(ts)] cgroup OOM-kill counter $oom_seen -> $now; processes above 256 MiB anonymous memory gone since the previous sweep:${gone:- none seen}"
    oom_seen=$now
  fi
  big_prev=()
  for p in $(awk '/^RssAnon:/ && $2 > 262144 {split(FILENAME, a, "/"); print a[3]}' /proc/[0-9]*/status 2>/dev/null); do
    big_prev[$p]=$(identity "$p")
  done
  sleep 5
done
