#!/usr/bin/env bash
# Spot-resilient multi-GPU Prospective Validation & Multi-Seed Independent Arena Worker for Cuihu (c20250608).
# Invoked inside Cuihu container via:
#   /bin/sh -lc 'exec bash /mnt/c20250608/liuzipeng/scripts/run_cuihu_prospective_spot_worker.sh <task_key>'
# or, with its state on another volume (see STATE_ROOT below):
#   /bin/sh -lc 'INFOSD_STATE_ROOT=/mnt/c20250608_hs/liuzipeng exec bash /mnt/c20250608_hs/liuzipeng/scripts/run_cuihu_prospective_spot_worker.sh <task_key>'
set -uo pipefail

TASK_KEY="${1:?Usage: run_cuihu_prospective_spot_worker.sh <demand_cal*|demand_blind*|supply_cal_a|supply_cal_b|supply_collapse_*|capacity_knee_*|demand_common_core_eval|demand_retrain_*|prequential_demand_*|prequential_estimator_suite_*|struct_div_*|m2000_multiseed*>}"

export OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

USER_ROOT="/mnt/c20250608/liuzipeng"
# Everything the launcher deploys or writes (code bundles, prepared inputs, queues and outputs, logs and exit markers)
# lives under STATE_ROOT; the Python environment and the older read-only bundles stay under USER_ROOT.
STATE_ROOT="${INFOSD_STATE_ROOT:-${USER_ROOT}}"
CODE_ROOT="${STATE_ROOT}/infosd"
# Blind demand workers run the code bundle of the commit that froze the predictions: the run-worker gate requires the
# frozen file shipped in it to hash to the blind queue's frozen_prediction_sha256.
[[ "${TASK_KEY}" == demand_blind* ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_demand_blind"
# The supply, capacity-knee and common-core tasks each run their own code bundle: a clean `git archive` with its
# .git_provenance.json.
[[ "${TASK_KEY}" == supply_cal_* ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_supply_calibration"
[[ "${TASK_KEY}" == supply_collapse_* ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_supply_collapse"
[[ "${TASK_KEY}" == capacity_knee_* ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_capacity_knee"
# The single-GPU lane has its own bundle so that it can take a fix without touching the eight-GPU lanes' code.
[[ "${TASK_KEY}" == capacity_knee_small ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_capacity_knee_single_gpu"
[[ "${TASK_KEY}" == demand_common_core_eval || "${TASK_KEY}" == demand_retrain_* ]] \
  && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_demand_common_core"
[[ "${TASK_KEY}" == prequential_demand_* ]] && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_prequential_demand_probe"
[[ "${TASK_KEY}" == prequential_estimator_suite_* ]] \
  && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_prequential_estimator_suite"
# Lane e runs the planted mirror in the exact-depth stream order (`family_balanced`), which the shared suite bundle
# predates; it has its own bundle until the other suite lanes drain and the shared one is replaced.
[[ "${TASK_KEY}" == prequential_estimator_suite_e ]] \
  && CODE_ROOT="${STATE_ROOT}/code_bundles/infosd_prequential_estimator_suite_family_balanced"
ENV_BIN="${USER_ROOT}/envs/plm/bin"
PYTHON_BIN="${ENV_BIN}/python"
TORCHRUN_BIN="${ENV_BIN}/torchrun"

PROSP_ROOT="${STATE_ROOT}/prospective_validation"
INPUTS_ROOT="${STATE_ROOT}/data/prospective_inputs"
STEP2_BUNDLE="${USER_ROOT}/s3_5_epistasis_inputs/step2_natural_bundle"
OPEN_AUDIT_DIR="${USER_ROOT}/data/open_audit_bundle"
LOG_DIR="${STATE_ROOT}/logs/prospective_validation"
mkdir -p "${PROSP_ROOT}" "${LOG_DIR}"

# Exit marker read by the hub supervisor: "running" from here on, rewritten as "exited" with the exit code by the EXIT
# trap. A container-level kill runs no trap and leaves "running", which tells an eviction apart from a crash.
EXIT_MARKER="${LOG_DIR}/exit_markers/${TASK_KEY}.json"
STARTED_AT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
write_exit_marker() {
  printf '%s\n' "$1" > "${EXIT_MARKER}.tmp.$$" && mv -f "${EXIT_MARKER}.tmp.$$" "${EXIT_MARKER}"
}
_mark_exit() {
  local rc=$?
  [[ -n "${GPU_MEM_PID:-}" ]] && kill "${GPU_MEM_PID}" 2>/dev/null
  write_exit_marker "{\"state\":\"exited\",\"rc\":${rc},\"started_at_utc\":\"${STARTED_AT_UTC}\",\"exited_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}"
}
mkdir -p "${EXIT_MARKER%/*}" && write_exit_marker "{\"state\":\"running\",\"started_at_utc\":\"${STARTED_AT_UTC}\"}" || exit 1
trap _mark_exit EXIT

# Cluster proxy exports live in a cluster-local file: never pass them via submit --env and never store them in the repo.
PROXY_ENV_FILE="/mnt/c20250608/liuzipeng/scripts/cluster_proxy_env.sh"
if [[ ! -f "${PROXY_ENV_FILE}" ]]; then
  echo "[ERROR] Missing cluster proxy environment file ${PROXY_ENV_FILE}" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${PROXY_ENV_FILE}"

export PYTHONPATH="${CODE_ROOT}:${PYTHONPATH:-}"
cd "${CODE_ROOT}" || exit 1

GIT_COMMIT="$("${PYTHON_BIN}" - "${CODE_ROOT}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
prov = root / ".git_provenance.json"
if prov.is_file():
    try:
        doc = json.loads(prov.read_text(encoding="utf-8"))
        c = str(doc.get("git_commit") or "").strip()
        if c:
            print(c)
            raise SystemExit(0)
    except Exception:
        pass
print("unknown")
PY
)"
export PLM_GIT_COMMIT="${GIT_COMMIT}"
export PLM_GIT_WORKTREE_DIRTY="0"

# Spot nodes are sometimes handed out with their GPUs already held by a process outside this container, and training
# would then die of CUDA out-of-memory. Exit 75, which the hub supervisor classifies as an eviction, instead.
PREFLIGHT_LOG="${LOG_DIR}/gpu_preflight.log"
if ! GPU_MEM_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>&1)"; then
  echo "[$(date -Is)] [${TASK_KEY}] nvidia-smi failed (${GPU_MEM_USED_MIB//$'\n'/ }); exiting 75 as an eviction." | tee -a "${PREFLIGHT_LOG}" >&2
  exit 75
fi
if awk '$1 > 1024 { held = 1 } END { exit !held }' <<< "${GPU_MEM_USED_MIB}"; then
  echo "[$(date -Is)] [${TASK_KEY}] GPUs are held by a foreign process (memory.used MiB: ${GPU_MEM_USED_MIB//$'\n'/ }); exiting 75 as an eviction." | tee -a "${PREFLIGHT_LOG}" >&2
  exit 75
fi

NGPUS="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]')"
if [[ -z "${NGPUS}" || "${NGPUS}" -lt 1 ]]; then
  echo "[ERROR] No CUDA GPUs visible to worker." >&2
  exit 1
fi

CHILD_PID=""
CHILD_PIDS=()
PREEMPTED=0
_forward_term() {
  PREEMPTED=1
  local pid pids=(${CHILD_PID} ${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"})
  echo "[$(date -Is)] Caught SIGTERM/SIGINT; forwarding SIGTERM to the training processes (pids=${pids[*]:-none}) for emergency atomic checkpoints..." | tee -a "${RUN_LOG:-/dev/null}"
  for pid in ${pids[@]+"${pids[@]}"}; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  for pid in ${pids[@]+"${pids[@]}"}; do
    wait "${pid}" 2>/dev/null || true
  done
  exit 143
}
trap _forward_term TERM INT

MASTER_PORT="$(( 29400 + (RANDOM % 500) ))"
RUN_LOG="${LOG_DIR}/${TASK_KEY}_ws${NGPUS}.log"

echo "========================================================================" | tee -a "${RUN_LOG}"
echo "[$(date -Is)] Task=${TASK_KEY} | ngpus=${NGPUS} | port=${MASTER_PORT} | git=${GIT_COMMIT}" | tee -a "${RUN_LOG}"
echo "========================================================================" | tee -a "${RUN_LOG}"

# Per-GPU memory once a minute for every task: how close the steps come to the 80 GB limit, and the operator's
# duplicate-claim watcher alerts on a launcher whose GPUs never show memory (a lane that never started training).
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 60 \
  >> "${LOG_DIR}/${TASK_KEY}_gpu_memory.log" 2>/dev/null &
GPU_MEM_PID=$!

require_eight_gpus() {
  [[ "${NGPUS}" == "8" ]] && return 0
  echo "[ERROR] ${TASK_KEY} trains at world size 8; ${NGPUS} GPUs are visible" | tee -a "${RUN_LOG}"
  exit 1
}

# run_child <command>...: run one child process, logged to RUN_LOG, that SIGTERM reaches through _forward_term. A
# preempted child (rc 75 or 143) ends the worker with its exit code; any other code is returned.
run_child() {
  "$@" >> "${RUN_LOG}" 2>&1 &
  CHILD_PID=$!
  wait "${CHILD_PID}"
  RC=$?
  CHILD_PID=""
  if [[ "${PREEMPTED}" == "1" || "${RC}" == "75" || "${RC}" == "143" ]]; then
    echo "[$(date -Is)] Preempted cleanly (rc=${RC}); atomic checkpoint sealed." | tee -a "${RUN_LOG}"
    exit "${RC}"
  fi
  return "${RC}"
}

# On a Spot pool a SIGTERM can land on one training rank while the launcher survives (per-GPU reclamation is the
# working hypothesis, unconfirmed platform-side). A checkpointing worker then stops cleanly: rank 0 writes its
# preemption checkpoint and prints the pass result with "status": "preempted", and every rank exits 143; but torchrun
# reports a rank's 143 as a failure (rc 1) and terminates the ranks still running. run_torchrun records such a stop as
# an eviction (exit 75) only if every rank that exited on its own exited 143 and rank 0 reported the preempted status
# (printed after its atomic checkpoint save); ranks torchrun terminated have no exit code of their own. Ranks exiting
# 143 without that report, or a stop within SIGNAL_STOP_MIN_SEC of the launcher's start (the supervisor's
# --fast-fail-sec, so its crash-loop halt still applies), stay crashes. Each such stop appends one line to
# ${LOG_DIR}/signal_stops/<task key>.jsonl.
SIGNAL_STOP_MIN_SEC=300

run_torchrun() {
  local log_offset rc stop recorded_as
  log_offset="$(stat -c %s "${RUN_LOG}")"
  run_child "${TORCHRUN_BIN}" --standalone --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="${MASTER_PORT}" "$@"
  rc=$?
  [[ "${rc}" == "0" ]] && return 0
  stop="$(torchrun_signal_stop "${log_offset}")" || return "${rc}"
  recorded_as=crash
  [[ "${stop}" == *'"checkpointed": true'* ]] && (( SECONDS >= SIGNAL_STOP_MIN_SEC )) && recorded_as=eviction
  mkdir -p "${LOG_DIR}/signal_stops"
  printf '{"at_utc": "%s", "task_key": "%s", "launcher_seconds": %d, "recorded_as": "%s", %s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${TASK_KEY}" "${SECONDS}" "${recorded_as}" "${stop#\{}" \
    >> "${LOG_DIR}/signal_stops/${TASK_KEY}.jsonl"
  echo "[$(date -Is)] [${TASK_KEY}] torchrun ranks exited 143 (${stop}); recorded as ${recorded_as}." | tee -a "${RUN_LOG}"
  [[ "${recorded_as}" == eviction ]] && exit 75
  return "${rc}"
}

# torchrun_signal_stop <log offset>: succeeds, printing {"rank_exit_codes", "checkpointed", "preempted_run_id"}, when
# every rank exit code torchrun reported after <offset> in RUN_LOG is 143; "checkpointed" tells whether rank 0 printed a
# pass result with "status": "preempted".
torchrun_signal_stop() {
  "${PYTHON_BIN}" - "${RUN_LOG}" "$1" <<'PY_STOP'
import json, re, sys
with open(sys.argv[1], "rb") as fh:
    fh.seek(int(sys.argv[2]))
    text = fh.read().decode("utf-8", "replace")
# torchrun's failure summary lists every rank that exited on its own before it terminated the rest
codes = [int(c) for c in re.findall(r"exitcode\s*:\s*(-?\d+)", text)]
if not codes or any(c != 143 for c in codes):
    sys.exit(1)
run = re.search(r'"preempted_run_id": "([^"]+)"', text) if '"status": "preempted"' in text else None
print(json.dumps({"rank_exit_codes": codes, "checkpointed": run is not None, "preempted_run_id": run and run.group(1)}))
PY_STOP
}

# A worker makes one pass over a lease-based run queue and skips runs whose lease is still fresh, e.g. one held by
# a preempted sibling. Re-pass until every spec has a receipt; after a pass without progress, wait out the lease
# staleness window once and retry before concluding that the remaining runs belong to live workers.
# count_incomplete_queue_runs <queue> <out_dir> [world_size]: specs (of that world size) without runs/<run_id>.json
count_incomplete_queue_runs() {
  "${PYTHON_BIN}" - "$1" "$2" "${3:-}" <<'PY_COUNT'
import json, pathlib, sys
queue_path, out_dir, world_size = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
queue = json.loads(queue_path.read_text(encoding="utf-8"))
# Most queues list run specs; the prequential estimator suite lists runs, each carrying its run spec
specs = queue["specs"] if "specs" in queue else [{**run["run_spec"], "world_size": queue["world_size"]} for run in queue["runs"]]
specs = [s for s in specs if not world_size or int(s["world_size"]) == int(world_size)]
print(sum(1 for spec in specs if not (out_dir / "runs" / f"{spec['run_id']}.json").is_file()))
PY_COUNT
}

# release_own_leases <shard> <out_dir>: delete the stale leases on this worker's own shard, operator holds excepted.
# The platform's stop never reaches a worker with SIGTERM, so a dead copy of this worker leaves its leases behind;
# kept, they would make this worker skip its own partly trained runs for a whole pass. Only a lease whose heartbeat is
# older than LEASE_RELEASE_STALE_SEC is released: owners renew every 30 s, so a fresh lease has a live owner, which can
# be another worker that claimed the run from its previous copy of a shard the operator has since re-dealt. A copy
# that died moments before this start leaves a fresh lease, which the worker's own stale takeover handles later.
LEASE_RELEASE_STALE_SEC=90
release_own_leases() {
  "${PYTHON_BIN}" - "$1" "$2" "${LEASE_RELEASE_STALE_SEC}" <<'PY_RELEASE' 2>&1 | sed "s/^/[$(date -Is)] [${TASK_KEY}] /" >> "${RUN_LOG}"
import json, sys, time
from pathlib import Path
shard, out, stale_sec = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), float(sys.argv[3])
released, live = [], []
for item in shard.get("specs") or shard.get("runs") or []:
    rid = item["run_id"] if "run_id" in item else item["run_spec"]["run_id"]
    lease = out / "leases" / f"{rid}.lease.json"
    try:
        doc = json.loads(lease.read_text())
    except (OSError, ValueError):
        continue
    if str(doc.get("owner_token", "")).startswith("operator_hold") or float(doc.get("heartbeat_epoch_sec", 0)) >= 4102444800:
        continue
    if time.time() - float(doc.get("heartbeat_epoch_sec", 0)) < stale_sec:
        live.append(rid)
        continue
    lease.unlink(missing_ok=True)
    released.append(rid)
print(f"Released {len(released)} stale leases left on this worker's shard by a previous copy: {' '.join(released)}")
if live:
    print(f"Kept {len(live)} leases with a heartbeat in the last {stale_sec:.0f} s (a live owner): {' '.join(live)}")
PY_RELEASE
}

# worker_queue <queue> <out_dir>: the queue file this worker drains. Once the operator has split a sweep's queues into
# disjoint per-worker shards (<out_dir>/queue_shards/<task key>/<queue file name>), each worker drains only its own
# shard, so no two workers contend for one lease, and releases the leases a dead copy of itself left there; without
# that directory every worker shares the queue.
worker_queue() {
  local shards="$2/queue_shards"
  if [[ ! -d "${shards}" ]]; then
    echo "$1"
  elif [[ -f "${shards}/${TASK_KEY}/${1##*/}" ]]; then
    release_own_leases "${shards}/${TASK_KEY}/${1##*/}" "$2"
    echo "${shards}/${TASK_KEY}/${1##*/}"
  else
    echo "[ERROR] ${shards} holds no shard ${TASK_KEY}/${1##*/}" | tee -a "${RUN_LOG}" >&2
    return 1
  fi
}

# drain_queue <queue> <out_dir> <world_size|""> <runner> [args...]: re-run `<runner> [args...]` (one worker pass)
# until every spec of that world size has a receipt, as described above.
drain_queue() {
  local queue_json="$1" out_dir="$2" world_size="$3"
  shift 3
  local before after rc waited_for_stale_leases=0
  while :; do
    before="$(count_incomplete_queue_runs "${queue_json}" "${out_dir}" "${world_size}")" || return 1
    if [[ "${before}" == "0" ]]; then
      echo "[$(date -Is)] [${TASK_KEY}] Queue drained: every spec has a receipt." | tee -a "${RUN_LOG}"
      return 0
    fi
    "$@"
    rc=$?
    [[ "${rc}" != "0" ]] && return "${rc}"
    after="$(count_incomplete_queue_runs "${queue_json}" "${out_dir}" "${world_size}")" || return 1
    if (( after < before )); then
      waited_for_stale_leases=0
      continue
    fi
    if [[ "${waited_for_stale_leases}" == "1" ]]; then
      echo "[$(date -Is)] [${TASK_KEY}] ${after} runs remain leased by live workers; exiting." | tee -a "${RUN_LOG}"
      return 0
    fi
    waited_for_stale_leases=1
    echo "[$(date -Is)] [${TASK_KEY}] ${after} runs remain leased; waiting 960s for stale leases before a final pass." | tee -a "${RUN_LOG}"
    sleep 960 &
    wait $!
  done
}

# drain_per_gpu <queue> <out_dir> <command>...: one single-process worker per visible GPU (CUDA_VISIBLE_DEVICES=<g>,
# no torchrun, WORLD_SIZE unset), each draining its own queue file at world size 1 with
# `<command> --queue-json <file>`. Once the sweep is split, GPU g drains the shard of task key <task key>_gpu<g>, so
# no two processes contend for one lease. SIGTERM reaches every copy through _forward_term. Returns the first
# nonzero exit code once all copies have exited.
drain_per_gpu() {
  local queue="$1" out_dir="$2" g pid r rc=0
  shift 2
  CHILD_PIDS=()
  for (( g = 0; g < NGPUS; g++ )); do
    (
      CHILD_PIDS=()
      trap _forward_term TERM INT
      TASK_KEY="${TASK_KEY}_gpu${g}"
      gpu_queue="$(worker_queue "${queue}" "${out_dir}")" || exit 1
      export CUDA_VISIBLE_DEVICES="${g}"
      unset WORLD_SIZE RANK LOCAL_RANK
      drain_queue "${gpu_queue}" "${out_dir}" 1 run_child "$@" --queue-json "${gpu_queue}"
    ) &
    CHILD_PIDS+=("$!")
  done
  for pid in "${CHILD_PIDS[@]}"; do
    wait "${pid}"
    r=$?
    [[ "${rc}" == "0" ]] && rc="${r}"
  done
  CHILD_PIDS=()
  return "${rc}"
}

# run_queue_until_drained <queue> <out_dir> <phase> <bundle_dir> [run-worker options]: the demand/supply run-worker
run_queue_until_drained() {
  drain_queue "$1" "$2" "" run_torchrun \
    "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
    run-worker \
    --queue-json "$1" \
    --out-dir "$2" \
    --bundle-dir "$4" \
    --allow-phase "$3" \
    --repo-root "${CODE_ROOT}" \
    --checkpoint-interval-sec 240 \
    "${@:5}"
}

resolve_demand_bundle_dir() {
  if [[ -f "${INPUTS_ROOT}/fixed_d64m_demand_bundle/bundle_manifest.json" ]]; then
    echo "${INPUTS_ROOT}/fixed_d64m_demand_bundle"
  elif [[ -f "${INPUTS_ROOT}/exp1_fixed_d64m_bundle/bundle_manifest.json" ]]; then
    echo "${INPUTS_ROOT}/exp1_fixed_d64m_bundle"
  else
    echo ""
  fi
}

case "${TASK_KEY}" in
  demand_cal*|exp1_stage1*)
    # Calibration phase ONLY (M in {512, 1024, 2048}, D = 64M true residues, 14 epochs = 896M realized tokens)
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    if [[ "${TASK_KEY}" == exp1_stage1* && -d "${PROSP_ROOT}/exp1_demand" ]]; then
      DEMAND_OUT="${PROSP_ROOT}/exp1_demand"
      QUEUE_PATH="${DEMAND_OUT}/exp1_stage1_cuihu_queue.json"
      [[ ! -f "${QUEUE_PATH}" ]] && QUEUE_PATH="${DEMAND_OUT}/exp1_stage1_queue.json"
    else
      DEMAND_OUT="${PROSP_ROOT}/demand_diversity_matrix"
      mkdir -p "${DEMAND_OUT}"
      QUEUE_PATH="${DEMAND_OUT}/demand_calibration_queue.json"
    fi
    run_queue_until_drained "${QUEUE_PATH}" "${DEMAND_OUT}" calibration "${BUNDLE_DIR}"
    exit $?
    ;;

  demand_blind*)
    # Blind validation phase ONLY (M in {4096, 8192}); requires committed frozen_demand_predictions.json
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    DEMAND_OUT="${PROSP_ROOT}/demand_diversity_matrix"
    mkdir -p "${DEMAND_OUT}"
    QUEUE_PATH="${DEMAND_OUT}/demand_blind_queue.json"
    run_queue_until_drained "${QUEUE_PATH}" "${DEMAND_OUT}" blind "${BUNDLE_DIR}"
    exit $?
    ;;

  supply_cal_a|supply_cal_b)
    # Random-data supply calibration of one configuration at the registered 8m scale and 8,000 epochs, with the
    # arguments of run_xirang_random_supply_calibration.sh. Its output directory on shared storage holds the latest
    # checkpoint (every 120 s), so a task restarted after an eviction resumes exactly, the random pool cache and the
    # weights of every trajectory epoch under trajectory_weights/; the job's summary is random_supply_calibration.json.
    case "${TASK_KEY}" in
      supply_cal_a) CONFIG_ID="config_a_dense_attnres_mlm15" ;;
      supply_cal_b) CONFIG_ID="config_b_engram2x_mlm15" ;;
    esac
    SCALE_ID="8m"
    require_eight_gpus
    RAND_OUT="${PROSP_ROOT}/supply_data_collapse/random_supply_calibration/${SCALE_ID}/${CONFIG_ID}"
    mkdir -p "${RAND_OUT}"
    # The architecture this config trains, from the solver its one model constructor calls
    ARCH="$("${PYTHON_BIN}" - "${SCALE_ID}" "${CONFIG_ID}" <<'PY'
import json, sys
from src.infosd.prospective_validation.demand_supply_matrix import parse_nominal_params, solve_prospective_config_architecture
scale, cid = sys.argv[1], sys.argv[2]
spec, _, meta = solve_prospective_config_architecture(cid, scale, target_p_total=parse_nominal_params(scale)[1])
print(json.dumps({cid: {
    "n_params_total": meta["n_params_total"], "n_params_sparse_engram": meta["n_params_sparse_engram"],
    "engram_orders": list(spec.engram.orders) if spec.engram is not None else None,
}}))
PY
)" || exit 1
    echo "[$(date -Is)] [${TASK_KEY}] epochs=8000 world_size=${NGPUS} out=${RAND_OUT} architecture ${ARCH}" | tee -a "${RUN_LOG}"
    run_torchrun \
      "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
      calibrate-random-supply \
      --out-dir "${RAND_OUT}" \
      --configs "${CONFIG_ID}" \
      --calibration-scale "${SCALE_ID}" \
      --pool-tokens-per-param 0.80 \
      --epochs 8000 \
      --weight-decay 0.0 \
      --seq-len 256 \
      --batch-size 64 \
      --optimizer muon \
      --precision bf16 \
      --eval-max-sequences 4096 \
      --eval-draws 8 \
      --checkpoint-interval-sec 120
    exit $?
    ;;

  supply_collapse_*)
    # Config B's natural-data runs of the supply-collapse measurement (M = 1024, the design of Config A's reference
    # runs), shared by several workers through the queue's leases; open phase `measurement`, world size 8.
    require_eight_gpus
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    SUPPLY_OUT="${PROSP_ROOT}/supply_data_collapse"
    run_queue_until_drained "${SUPPLY_OUT}/supply_collapse_queue.json" "${SUPPLY_OUT}" measurement "${BUNDLE_DIR}"
    exit $?
    ;;

  prequential_demand_*)
    # Single-pass prequential demand probe on the fixed-D bundle. Several 8-GPU workers share one queue and one
    # output directory through leases; a run keeps no checkpoint, so an interrupted run restarts from step 0.
    require_eight_gpus
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    PROBE_OUT="${PROSP_ROOT}/prequential_demand_probe"
    PROBE_QUEUE="$(worker_queue "${PROBE_OUT}/prequential_demand_probe_queue.json" "${PROBE_OUT}")" || exit 1
    drain_queue "${PROBE_QUEUE}" "${PROBE_OUT}" "" run_torchrun \
      "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" run-prequential-demand-probe-worker \
      --queue-json "${PROBE_QUEUE}" --out-dir "${PROBE_OUT}" --bundle-dir "${BUNDLE_DIR}"
    exit $?
    ;;

  capacity_knee_*)
    # Three-objective capacity-knee sweep. One queue and one output directory serve two lanes and a worker leases
    # only specs of its own world size: capacity_knee_small runs the single-GPU lane as one process per GPU, each on
    # its own queue shard (drain_per_gpu), every other key the 8-GPU lane under torchrun.
    KNEE_PY="${CODE_ROOT}/scripts/prospective_validation/run_three_objective_capacity_knee.py"
    KNEE_OUT="${PROSP_ROOT}/three_objective_capacity_knee"
    KNEE_QUEUE="${KNEE_OUT}/three_objective_capacity_knee_queue.json"
    KNEE_ARGS=(run-worker --out-dir "${KNEE_OUT}"
      --bundle-dir "${INPUTS_ROOT}/three_objective_capacity_knee_bundle" --checkpoint-interval-sec 240)
    # Specs on a corpus of another size train only on a worker given that corpus, so every lane gets both: the
    # fixed-D bundle the compact corpus was cut from and the depth-matched corpus.
    for KNEE_SOURCE in exp1_fixed_d64m_bundle three_objective_capacity_knee_depth_matched_bundle; do
      if [[ ! -f "${INPUTS_ROOT}/${KNEE_SOURCE}/bundle_manifest.json" ]]; then
        echo "[ERROR] Missing ${INPUTS_ROOT}/${KNEE_SOURCE}/bundle_manifest.json" | tee -a "${RUN_LOG}"
        exit 1
      fi
      KNEE_ARGS+=(--source-bundle-dir "${INPUTS_ROOT}/${KNEE_SOURCE}")
    done
    if [[ "${TASK_KEY}" == capacity_knee_small ]]; then
      drain_per_gpu "${KNEE_QUEUE}" "${KNEE_OUT}" "${PYTHON_BIN}" "${KNEE_PY}" "${KNEE_ARGS[@]}"
    else
      require_eight_gpus
      KNEE_QUEUE="$(worker_queue "${KNEE_QUEUE}" "${KNEE_OUT}")" || exit 1
      drain_queue "${KNEE_QUEUE}" "${KNEE_OUT}" 8 run_torchrun "${KNEE_PY}" "${KNEE_ARGS[@]}" --queue-json "${KNEE_QUEUE}"
    fi
    exit $?
    ;;

  demand_common_core_eval)
    # Inference only: the registered demand-matrix runs whose final weights are kept on this storage, scored on the
    # common-core holdout. Each output directory lists them in common_core_holdout_run_ids.txt, so the earlier-state
    # checkpoints of runs that finished on another cluster are never read.
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    [[ -n "${BUNDLE_DIR}" ]] || { echo "[ERROR] Missing fixed_d64m demand bundle under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"; exit 1; }
    for DEMAND_OUT in "${PROSP_ROOT}/demand_diversity_matrix" "${PROSP_ROOT}/exp1_demand"; do
      mapfile -t RUN_IDS < "${DEMAND_OUT}/common_core_holdout_run_ids.txt" || exit 1
      RUN_ID_ARGS=()
      for RUN_ID in "${RUN_IDS[@]}"; do RUN_ID_ARGS+=(--run-id "${RUN_ID}"); done
      run_torchrun "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
        evaluate-common-core-holdout --out-dir "${DEMAND_OUT}" --bundle-dir "${BUNDLE_DIR}" "${RUN_ID_ARGS[@]}" || exit $?
    done
    exit 0
    ;;

  demand_retrain_*)
    # Retraining, with weights kept and the common-core holdout scored after each run, of the demand-matrix runs
    # whose final weights are not kept, into their own output directory: the missing calibration runs up to 50m
    # first (they complete the common-core cells), then the blind runs without a Xirang receipt (the registered
    # receipts of the blind evaluation), then the blind runs Xirang completed (reproduction), the calibration
    # 125m tier last. Registered receipts of the same run ids, where they exist, record the deviation.
    require_eight_gpus
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    [[ -n "${BUNDLE_DIR}" ]] || { echo "[ERROR] Missing fixed_d64m demand bundle under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"; exit 1; }
    RETRAIN_OUT="${PROSP_ROOT}/demand_diversity_matrix_retraining"
    RETRAIN_ARGS=(--common-core-m 512 --registered-runs-dir "${RETRAIN_OUT}/registered_runs")
    for QUEUE_PHASE in calibration_to50m:calibration blind_registered:blind blind_reproduction:blind calibration_125m:calibration; do
      RETRAIN_QUEUE="$(worker_queue "${RETRAIN_OUT}/queues/demand_retrain_${QUEUE_PHASE%%:*}_queue.json" "${RETRAIN_OUT}")" \
        || exit 1
      run_queue_until_drained "${RETRAIN_QUEUE}" "${RETRAIN_OUT}" \
        "${QUEUE_PHASE##*:}" "${BUNDLE_DIR}" "${RETRAIN_ARGS[@]}" || exit $?
    done
    # Score any finished run whose common-core receipt is missing (the drain loop counts run receipts only)
    run_torchrun "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
      evaluate-common-core-holdout --out-dir "${RETRAIN_OUT}" --bundle-dir "${BUNDLE_DIR}" \
      --registered-runs-dir "${RETRAIN_OUT}/registered_runs"
    exit $?
    ;;

  prequential_estimator_suite_*)
    # Prequential estimator suite on the fixed-D bundle: the application queue (its pilot tier first), then the
    # controls, then the planted-family control's extension (seven-pass runs over prefixes of the planted corpora and
    # their block ladders at a second seed), which is kept in its own queue file beside the sealed two. Several 8-GPU
    # workers share one output directory through leases, so run ids common to several queues run once. A block rung
    # checkpoints every five minutes and on SIGTERM, and resumes; an online run keeps no checkpoint, so an
    # interrupted online run restarts from step 0.
    require_eight_gpus
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    SUITE_OUT="${PROSP_ROOT}/prequential_estimator_suite"
    for SUITE_QUEUE in "${SUITE_OUT}/application_queue.json" "${SUITE_OUT}/controls_queue.json" \
        "${SUITE_OUT}/planted_control_extension_queue.json"; do
      SUITE_QUEUE="$(worker_queue "${SUITE_QUEUE}" "${SUITE_OUT}")" || exit 1
      drain_queue "${SUITE_QUEUE}" "${SUITE_OUT}" "" run_torchrun \
        "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
        run-prequential-estimator-suite-worker \
        --queue-json "${SUITE_QUEUE}" --out-dir "${SUITE_OUT}" --bundle-dir "${BUNDLE_DIR}" || exit $?
    done
    exit 0
    ;;

  struct_div_*)
    # Task key: struct_div_<pureseq|low|mid|high|shuffled|fullpool>[_seed<digits>]; the arms are built once (prepare
    # seed fixed) and the optional suffix only changes the training seed, keying receipts and checkpoints per seed.
    ARM_KEY="${TASK_KEY#struct_div_}"
    SEED_ARGS=()
    if [[ "${ARM_KEY}" =~ ^(.+)_seed([0-9]+)$ ]]; then
      ARM_KEY="${BASH_REMATCH[1]}"
      SEED_ARGS=(--seed "${BASH_REMATCH[2]}")
    fi
    case "${ARM_KEY}" in
      pureseq)  ARM_ID="pure_seq_0struct" ;;
      low)      ARM_ID="paired_low_fold_diversity" ;;
      mid)      ARM_ID="paired_mid_fold_diversity" ;;
      high)     ARM_ID="paired_high_fold_diversity" ;;
      shuffled) ARM_ID="shuffled_high_fold_diversity" ;;
      fullpool) ARM_ID="paired_full_pool" ;;
      *)
        echo "[ERROR] Unknown structure diversity task key '${TASK_KEY}' (arm must be pureseq|low|mid|high|shuffled|fullpool)" | tee -a "${RUN_LOG}" >&2
        exit 2
        ;;
    esac
    STRUCT_OUT="${PROSP_ROOT}/structure_diversity_intervention"
    ARMS_DIR="${INPUTS_ROOT}/structure_diversity_arms"
    MEGA_SRC="${INPUTS_ROOT}/zero_leakage_3d_pool"
    [[ ! -d "${MEGA_SRC}" ]] && MEGA_SRC="${INPUTS_ROOT}/exp3_megacorpus"
    mkdir -p "${STRUCT_OUT}"
    STRUCT_SENTINEL="${ARMS_DIR}/structure_diversity_arms_manifest.json"
    STRUCT_LOCK="${INPUTS_ROOT}/.structure_diversity_arms_build.lock"
    while [[ ! -f "${STRUCT_SENTINEL}" ]]; do
      if mkdir "${STRUCT_LOCK}" 2>/dev/null; then
        date +%s > "${STRUCT_LOCK}/hb"
        if [[ ! -f "${STRUCT_SENTINEL}" ]]; then
          echo "[$(date -Is)] [${TASK_KEY}] Acquired lock; building length-matched 100k-chain fold-diversity, shuffled-pairing and full-pool 3D arms..." >> "${RUN_LOG}"
          ( while [[ -d "${STRUCT_LOCK}" ]]; do date +%s > "${STRUCT_LOCK}/hb" 2>/dev/null || true; sleep 30; done ) &
          HB_PID=$!
          rm -rf "${ARMS_DIR}"
          CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" "${CODE_ROOT}/scripts/prospective_validation/run_3d_diversity_intervention.py" prepare-structure-arms \
            --megacorpus-root "${MEGA_SRC}" \
            --output-dir "${ARMS_DIR}" \
            --eval-bundle-dir "${STEP2_BUNDLE}" \
            --target-seq-real-tokens 100000000 \
            --matched-3d-chains 100000 \
            --total-realized-tokens 1400000000 \
            --milestone-every-realized-tokens 100000000 >> "${RUN_LOG}" 2>&1
          PREP_RC=$?
          kill "${HB_PID}" 2>/dev/null || true
          rm -rf "${STRUCT_LOCK}"
          if [[ "${PREP_RC}" != "0" ]]; then
            echo "[$(date -Is)] [${TASK_KEY}] prepare-structure-arms failed with rc=${PREP_RC}" >> "${RUN_LOG}"
            exit "${PREP_RC}"
          fi
        else
          rm -rf "${STRUCT_LOCK}"
        fi
        break
      else
        if [[ -f "${STRUCT_LOCK}/hb" ]]; then
          NOW_S="$(date +%s)"
          HB_S="$(cat "${STRUCT_LOCK}/hb" 2>/dev/null || echo "${NOW_S}")"
          if (( NOW_S - HB_S > 600 )); then
            echo "[$(date -Is)] [${TASK_KEY}] Reclaiming stale structure-arms build lock (age=$((NOW_S - HB_S))s)" >> "${RUN_LOG}"
            rm -rf "${STRUCT_LOCK}"
          fi
        fi
        sleep 10
      fi
    done

    run_torchrun \
      "${CODE_ROOT}/scripts/prospective_validation/run_3d_diversity_intervention.py" \
      run-structure-arm \
      --arms-dir "${ARMS_DIR}" \
      --output-dir "${STRUCT_OUT}" \
      --arm-id "${ARM_ID}" \
      ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
      --eval-bundle-dir "${STEP2_BUNDLE}" \
      --target-global-real-tokens 131072 \
      --micro-batch-size 8 \
      --precision bf16 \
      --checkpoint-every-steps 400
    exit $?
    ;;

  m2000_multiseed*|step2_m2000_3seed*)
    if [[ -d "${PROSP_ROOT}/step2_m2000_3seed" ]]; then
      S2_OUT="${PROSP_ROOT}/step2_m2000_3seed"
    else
      S2_OUT="${PROSP_ROOT}/natural_m2000_multiseed"
    fi
    SUMMARY_JSON="${S2_OUT}/natural_m2000_multiseed_independent_summary.json"
    LEGACY_SUMMARY_JSON="${S2_OUT}/s3_5_step2_m2000_top3_multiseed_independent_summary.json"
    QUEUE_JSON="${S2_OUT}/natural_m2000_multiseed_queue.json"
    [[ -f "${S2_OUT}/step2_m2000_top3_3seed_queue.json" ]] && QUEUE_JSON="${S2_OUT}/step2_m2000_top3_3seed_queue.json"
    mkdir -p "${S2_OUT}"
    if [[ ! -f "${QUEUE_JSON}" ]]; then
      "${PYTHON_BIN}" "${CODE_ROOT}/scripts/panmodal_arena/eval_m2000_multiseed_independent.py" \
        --build-3seed-queue-json "${QUEUE_JSON}" >> "${RUN_LOG}" 2>&1 || exit $?
    fi
    run_torchrun \
      "${CODE_ROOT}/scripts/panmodal_arena/run_panmodal_arena.py" \
      --queue-json "${QUEUE_JSON}" \
      --natural-bundle-dir "${STEP2_BUNDLE}" \
      --output-dir "${S2_OUT}" \
      --keep-checkpoint || exit $?

    for _wait_i in $(seq 1 240); do
      N_CKPT="$(ls "${S2_OUT}/checkpoints/"*.ckpt.pt 2>/dev/null | wc -l | tr -d '[:space:]')"
      if [[ "${N_CKPT}" -ge 9 || -f "${SUMMARY_JSON}" || -f "${LEGACY_SUMMARY_JSON}" ]]; then
        break
      fi
      N_LEASE="$(ls "${S2_OUT}/leases/"*.json 2>/dev/null | wc -l | tr -d '[:space:]')"
      if [[ "${N_LEASE}" -eq 0 && "${N_CKPT}" -lt 9 ]]; then
        break
      fi
      sleep 15
    done

    if [[ -f "${SUMMARY_JSON}" || -f "${LEGACY_SUMMARY_JSON}" ]]; then
      echo "[$(date -Is)] [${TASK_KEY}] Summary JSON already sealed." | tee -a "${RUN_LOG}"
      exit 0
    fi

    EVAL_LOCK="${S2_OUT}/.indep_eval.lock"
    if mkdir "${EVAL_LOCK}" 2>/dev/null; then
      MASTER_PORT="$(( 29400 + (RANDOM % 500) ))"
      run_torchrun \
        "${CODE_ROOT}/scripts/panmodal_arena/eval_m2000_multiseed_independent.py" \
        --eval-independent-and-summarize \
        --runs-dir "${S2_OUT}/runs" \
        --checkpoints-dir "${S2_OUT}/checkpoints" \
        --natural-bundle-dir "${STEP2_BUNDLE}" \
        --open-audit-dir "${OPEN_AUDIT_DIR}" \
        --unseen-fold-panel-meta "${USER_ROOT}/data/multimodal_3d_bundle/benchmarks/unseen_fold_contacts_meta.json" \
        --cache-dir "${S2_OUT}/eval_cache" \
        --out-json "${SUMMARY_JSON}"
      EV_RC=$?
      rm -rf "${EVAL_LOCK}"
      exit "${EV_RC}"
    else
      echo "[$(date -Is)] [${TASK_KEY}] Sibling worker holds independent-eval lock; exiting cleanly." | tee -a "${RUN_LOG}"
      exit 0
    fi
    ;;

  *)
    echo "[ERROR] Unknown TASK_KEY=${TASK_KEY}" >&2
    exit 2
    ;;
esac
