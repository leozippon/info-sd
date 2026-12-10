#!/usr/bin/env bash
# Spot-resilient multi-GPU Prospective Validation & Multi-Seed Independent Arena Worker for Cuihu (c20250608).
# Invoked inside Cuihu container via:
#   /bin/sh -lc 'exec bash /mnt/c20250608/liuzipeng/scripts/run_cuihu_prospective_spot_worker.sh <task_key>'
set -uo pipefail

TASK_KEY="${1:?Usage: run_cuihu_prospective_spot_worker.sh <demand_cal*|demand_blind*|supply_cal_a|supply_cal_b|supply_collapse_*|struct_div_*|m2000_multiseed*>}"

export OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

USER_ROOT="/mnt/c20250608/liuzipeng"
CODE_ROOT="${USER_ROOT}/infosd"
# Blind demand workers run the code bundle of the commit that froze the predictions: the run-worker gate requires the
# frozen file shipped in it to hash to the blind queue's frozen_prediction_sha256.
[[ "${TASK_KEY}" == demand_blind* ]] && CODE_ROOT="${USER_ROOT}/code_bundles/infosd_demand_blind"
# The supply calibration and the supply-collapse runs each run their own code bundle: a clean `git archive` with its
# .git_provenance.json.
[[ "${TASK_KEY}" == supply_cal_* ]] && CODE_ROOT="${USER_ROOT}/code_bundles/infosd_supply_calibration"
[[ "${TASK_KEY}" == supply_collapse_* ]] && CODE_ROOT="${USER_ROOT}/code_bundles/infosd_supply_collapse"
ENV_BIN="${USER_ROOT}/envs/plm/bin"
PYTHON_BIN="${ENV_BIN}/python"
TORCHRUN_BIN="${ENV_BIN}/torchrun"

PROSP_ROOT="${USER_ROOT}/prospective_validation"
INPUTS_ROOT="${USER_ROOT}/data/prospective_inputs"
STEP2_BUNDLE="${USER_ROOT}/s3_5_epistasis_inputs/step2_natural_bundle"
OPEN_AUDIT_DIR="${USER_ROOT}/data/open_audit_bundle"
LOG_DIR="${USER_ROOT}/logs/prospective_validation"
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
PREEMPTED=0
_forward_term() {
  PREEMPTED=1
  echo "[$(date -Is)] Caught SIGTERM/SIGINT; forwarding SIGTERM to torchrun (pid=${CHILD_PID:-none}) for emergency atomic checkpoint..." | tee -a "${RUN_LOG:-/dev/null}"
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  exit 143
}
trap _forward_term TERM INT

MASTER_PORT="$(( 29400 + (RANDOM % 500) ))"
RUN_LOG="${LOG_DIR}/${TASK_KEY}_ws${NGPUS}.log"

echo "========================================================================" | tee -a "${RUN_LOG}"
echo "[$(date -Is)] Task=${TASK_KEY} | ngpus=${NGPUS} | port=${MASTER_PORT} | git=${GIT_COMMIT}" | tee -a "${RUN_LOG}"
echo "========================================================================" | tee -a "${RUN_LOG}"

run_torchrun() {
  "${TORCHRUN_BIN}" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NGPUS}" \
    --master_port="${MASTER_PORT}" \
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

# A worker makes one pass over a lease-based run queue and skips runs whose lease is still fresh, e.g. one held by
# a preempted sibling. Re-pass until every spec has a receipt; after a pass without progress, wait out the lease
# staleness window once and retry before concluding that the remaining runs belong to live workers.
count_incomplete_queue_runs() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY_COUNT'
import json, pathlib, sys
queue_path, out_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
specs = json.loads(queue_path.read_text(encoding="utf-8"))["specs"]
print(sum(1 for spec in specs if not (out_dir / "runs" / f"{spec['run_id']}.json").is_file()))
PY_COUNT
}

run_queue_until_drained() {
  local queue_json="$1" out_dir="$2" phase="$3" bundle_dir="$4"
  local before after rc waited_for_stale_leases=0
  while :; do
    before="$(count_incomplete_queue_runs "${queue_json}" "${out_dir}")" || return 1
    if [[ "${before}" == "0" ]]; then
      echo "[$(date -Is)] [${TASK_KEY}] Queue drained: every spec has a receipt." | tee -a "${RUN_LOG}"
      return 0
    fi
    run_torchrun \
      "${CODE_ROOT}/scripts/prospective_validation/run_prospective_demand_supply.py" \
      run-worker \
      --queue-json "${queue_json}" \
      --out-dir "${out_dir}" \
      --bundle-dir "${bundle_dir}" \
      --allow-phase "${phase}" \
      --repo-root "${CODE_ROOT}" \
      --checkpoint-interval-sec 240
    rc=$?
    [[ "${rc}" != "0" ]] && return "${rc}"
    after="$(count_incomplete_queue_runs "${queue_json}" "${out_dir}")" || return 1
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
    if [[ "${NGPUS}" != "8" ]]; then
      echo "[ERROR] The supply calibration trains at world size 8; ${NGPUS} GPUs are visible" | tee -a "${RUN_LOG}"
      exit 1
    fi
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
    if [[ "${NGPUS}" != "8" ]]; then
      echo "[ERROR] The supply-collapse runs train at world size 8; ${NGPUS} GPUs are visible" | tee -a "${RUN_LOG}"
      exit 1
    fi
    BUNDLE_DIR="$(resolve_demand_bundle_dir)"
    if [[ -z "${BUNDLE_DIR}" ]]; then
      echo "[ERROR] Missing fixed_d64m demand bundle_manifest.json under ${INPUTS_ROOT}" | tee -a "${RUN_LOG}"
      exit 1
    fi
    SUPPLY_OUT="${PROSP_ROOT}/supply_data_collapse"
    run_queue_until_drained "${SUPPLY_OUT}/supply_collapse_queue.json" "${SUPPLY_OUT}" measurement "${BUNDLE_DIR}"
    exit $?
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
