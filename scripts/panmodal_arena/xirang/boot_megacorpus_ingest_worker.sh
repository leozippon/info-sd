#!/bin/bash
# Start MegaCorpus ingestion workers on a Xirang pod (no shared-storage mount): fetch the Python deps and shield once
# from the hub, then run leased-queue workers on the current code bundle.
# Usage: MEGACORPUS_HUB_URL=... MEGACORPUS_HUB_TOKEN=... boot_megacorpus_ingest_worker.sh <worker_id> <code_bundle_rel> <shield_bundle_rel>
# Bundle paths are relative to the megacorpus root served by the hub; the hub address and token are only ever read
# from the environment. The hub file <code_bundle_rel>.current names the code bundle to run (an immutable tar written
# by publish_megacorpus_code_bundle.sh); a worker exits between tasks when it names another one, and is restarted on
# it here, so long-lived workers (GPU-pod sidecars) pick up code updates. Scratch defaults to the pod's root overlay
# disk, never the 4 GB /dev/shm of a CPU pod.
# Optional environment (defaults suit a dedicated 4C/8G CPU pod; megacorpus_ingest_sidecar.sh sets them for GPU pods):
#   MEGACORPUS_WORKERS=1          workers to run; more than one are named <worker_id>-<k> and waited for
#   MEGACORPUS_SCRATCH_ROOT=/var/tmp  directory that holds everything this script writes
#   MEGACORPUS_CPUS=              cpu list to pin workers to; when set they also run at nice 19 and idle I/O priority
#   MEGACORPUS_MEM_GIB=           address-space cap per process (prlimit --as)
#   MEGACORPUS_MIN_FREE_GIB=2     free disk every task must leave untouched
#   MEGACORPUS_MAX_SCRATCH_GIB=36 largest scratch one task may use
#   MEGACORPUS_TASK_KINDS=        comma-separated task kinds to take (empty: any)
set -euo pipefail
WORKER_ID="${1:?worker_id}"
CODE_BUNDLE="${2:?code bundle rel path}"
SHIELD_BUNDLE="${3:?shield bundle rel path}"
: "${MEGACORPUS_HUB_URL:?}" "${MEGACORPUS_HUB_TOKEN:?}"
N="${MEGACORPUS_WORKERS:-1}"

PY=/opt/conda/bin/python3
ROOT="${MEGACORPUS_SCRATCH_ROOT:-/var/tmp}/megacorpus_ingest_${WORKER_ID}"
rm -rf "$ROOT"
mkdir -p "$ROOT/repo" "$ROOT/deps" "$ROOT/shield" "$ROOT/scratch/tmp"
export TMPDIR="$ROOT/scratch/tmp" CUDA_VISIBLE_DEVICES="" PLM_GIT_WORKTREE_DIRTY=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY  # the hub is on the cluster network

hub_get() {  # hub_get <rel>: print a hub file (curl errors stay unprinted: they would show the hub address)
  curl -fs --retry 5 --retry-delay 10 --noproxy '*' -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" \
    "${MEGACORPUS_HUB_URL}/file/$1"
}
fetch() {  # fetch <rel> <dir>: untar a hub file into <dir>
  hub_get "$1" | tar -xf - -C "$2" || { echo "fetch $1 failed" >&2; return 1; }
}
code_dir() {  # code_dir <bundle_rel>: unpack a code bundle once, atomically, and print its directory
  local dir tmp
  dir="$ROOT/code/$(basename "$1" .tar)"
  if [ ! -d "$dir" ]; then
    tmp=$(mktemp -d "$ROOT/code/.fetch.XXXXXX") || return 1
    fetch "$1" "$tmp" || { rm -rf "$tmp"; return 1; }
    mv -T "$tmp" "$dir" 2>/dev/null || rm -rf "$tmp"  # another worker got there first
  fi
  echo "$dir"
}
retry() {  # retry <what> <cmd...>: a hub too busy to serve a bundle is retried every 60 s for 30 min, then fatal
  local waited=0
  until "${@:2}"; do
    [ "$waited" -lt 1800 ] || { echo "$1 failed for ${waited} s; giving up" >&2; return 1; }
    echo "$1 failed; retrying in 60 s" >&2
    sleep 60; waited=$(( waited + 60 ))
  done
}
code_now() { code_dir "$(hub_get "$POINTER")" > /dev/null; }
POINTER="${CODE_BUNDLE}.current"
mkdir -p "$ROOT/code"
retry "fetch _bundles/pydeps_cp311.tar" fetch "_bundles/pydeps_cp311.tar" "$ROOT/deps" || exit 1
retry "fetch $SHIELD_BUNDLE" fetch "$SHIELD_BUNDLE" "$ROOT/shield" || exit 1
chmod +x "$ROOT/shield/bin/diamond" "$ROOT/shield/bin/foldseek"
retry "code bundle behind $POINTER" code_now || exit 1

WRAP=()
if [ -n "${MEGACORPUS_CPUS:-}" ]; then WRAP+=(taskset -c "$MEGACORPUS_CPUS" nice -n 19 ionice -c3); fi
if [ -n "${MEGACORPUS_MEM_GIB:-}" ]; then WRAP+=(prlimit "--as=$((MEGACORPUS_MEM_GIB * 1024 * 1024 * 1024))" --); fi
worker() {  # worker <id>: run a queue worker on the current code bundle; restart it whenever it exits, except at its idle limit
  local rel dir rc
  mkdir -p "$ROOT/scratch/$1"
  while true; do
    if ! { rel=$(hub_get "$POINTER") && dir=$(code_dir "$rel"); }; then
      echo "code bundle unavailable; retrying in 60 s" >&2
      sleep 60
      continue
    fi
    rc=0
    (cd "$dir" && PYTHONPATH="$dir:$ROOT/deps" ${WRAP[@]+"${WRAP[@]}"} "$PY" -u \
      scripts/panmodal_arena/xirang/megacorpus_ingest_worker.py --worker-id "$1" \
      --scratch "$ROOT/scratch/$1" --shield-dir "$ROOT/shield" \
      --min-free-gib "${MEGACORPUS_MIN_FREE_GIB:-2}" --max-scratch-gib "${MEGACORPUS_MAX_SCRATCH_GIB:-36}" \
      --task-kinds "${MEGACORPUS_TASK_KINDS:-}" --code-pointer "$POINTER" --code-rel "$rel") || rc=$?
    case "$rc" in
      0) return 0 ;;  # idle limit reached
      75) ;;  # left for a newer code bundle
      *) echo "worker exited with rc=$rc; restarting in 60 s" >&2; sleep 60 ;;
    esac
  done
}
if [ "$N" -eq 1 ]; then
  worker "$WORKER_ID"
  exit
fi
for k in $(seq 1 "$N"); do
  worker "${WORKER_ID}-${k}" > "$ROOT/scratch/${WORKER_ID}-${k}.out" 2>&1 &
done
wait
