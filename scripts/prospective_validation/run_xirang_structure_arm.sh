#!/usr/bin/env bash
# Xirang GPU-node boot for one structure-diversity intervention arm: the same `run-structure-arm` invocation as the
# `struct_div_*` case of run_cuihu_prospective_spot_worker.sh, on one non-preemptible 8x A100 node.
#
#   run_xirang_structure_arm.sh <pureseq|low|mid|high|shuffled|fullpool> <seed>
#
# Xirang GPU pods mount no shared storage: inputs and outputs move through the authenticated file hub that serves the
# shared storage root (`/file/<rel>` GET/PUT, `/tar_exact/<dir>`). The job's start command exports INFOSD_HUB_URL and
# INFOSD_HUB_TOKEN, downloads this script and runs it; the token reaches curl only on stdin and is removed from the
# environment before anything else starts. The boot
#   1. stages the committed code bundle, the Python deps and the prepared inputs (the arms directory copied verbatim
#      from Cuihu plus the evaluation bundle) into /dev/shm and checks every input file against `SHA256SUMS`;
#   2. hydrates `checkpoints/<run_key>/ckpt_latest.pt` from shared storage when present so a restarted job resumes
#      exactly (the trainer refuses a checkpoint written under another world size or global batch);
#   3. trains with torchrun on the node's 8 GPUs, uploading receipts, checkpoints (each with its matching `.sha256`),
#      logs and GPU telemetry every 60 s and once more on exit.
set -euo pipefail

USAGE="Usage: run_xirang_structure_arm.sh <pureseq|low|mid|high|shuffled|fullpool> <seed>"
ARM_KEY="${1:?${USAGE}}"
SEED="${2:?${USAGE}}"
[[ "${SEED}" =~ ^[0-9]+$ ]] || { echo "[ERROR] Seed must be a non-negative integer, got '${SEED}'" >&2; exit 2; }
case "${ARM_KEY}" in
  pureseq)  ARM_ID="pure_seq_0struct" ;;
  low)      ARM_ID="paired_low_fold_diversity" ;;
  mid)      ARM_ID="paired_mid_fold_diversity" ;;
  high)     ARM_ID="paired_high_fold_diversity" ;;
  shuffled) ARM_ID="shuffled_high_fold_diversity" ;;
  fullpool) ARM_ID="paired_full_pool" ;;
  *) echo "[ERROR] Unknown arm key '${ARM_KEY}'. ${USAGE}" >&2; exit 2 ;;
esac

: "${INFOSD_HUB_URL:?INFOSD_HUB_URL must be exported by the job start command}"
: "${INFOSD_HUB_TOKEN:?INFOSD_HUB_TOKEN must be exported by the job start command}"
HUB_URL="${INFOSD_HUB_URL%/}"
HUB_HEADER="header = \"X-Arena-Token: ${INFOSD_HUB_TOKEN}\""
unset INFOSD_HUB_URL INFOSD_HUB_TOKEN

BUNDLE_REL="_bundles/infosd_structure_intervention.tar"
DEPS_REL="_bundles/pydeps_cp311.tar"
INPUTS_REL="prospective_validation/structure_diversity_intervention_inputs"
OUT_REL="prospective_validation/structure_diversity_intervention"
WORLD_SIZE_REQUIRED=8

RUN_KEY="${ARM_ID}_seed${SEED}"
ROOT="/dev/shm/infosd_structure_arm_${RUN_KEY}"
OUT="${ROOT}/out"
BOOT_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${OUT}/logs/${RUN_KEY}.${BOOT_UTC}.log"
GPU_LOG="${OUT}/logs/${RUN_KEY}.${BOOT_UTC}.gpu.csv"
CKPT="${OUT}/checkpoints/${RUN_KEY}/ckpt_latest.pt"
CKPT_REL="${OUT_REL}/checkpoints/${RUN_KEY}/ckpt_latest.pt"
PY="$(command -v python3)"

rm -rf "${ROOT}"
mkdir -p "${ROOT}/repo" "${ROOT}/deps" "${ROOT}/inputs" "${ROOT}/snap" "${ROOT}/tmp" "${OUT}/logs" "${CKPT%/*}"
export TMPDIR="${ROOT}/tmp"

log() { echo "[$(date -Is)] [${RUN_KEY}] $*" | tee -a "${LOG}"; }
hub() { curl --config - --noproxy '*' -fsS "$@" <<<"${HUB_HEADER}"; }
hub_put() { hub -o /dev/null -T "$1" "${HUB_URL}/file/$2"; }
digest_of() { cut -d' ' -f1 "$1"; }

declare -A SYNCED=()
sync_pass() {
  # Upload new or changed outputs; a payload with a `.sha256` sidecar goes up only as a verified pair, read through a
  # hard link so the trainer's next atomic replace cannot change it mid-upload.
  local f rel sig snap="${ROOT}/snap/payload"
  while IFS= read -r -d '' f; do
    case "${f##*/}" in .*|*.sha256|*.tmp*) continue ;; esac
    rel="${f#"${OUT}"/}"
    sig="$(stat -c '%i.%Y.%s' "${f}" 2>/dev/null)" || continue
    [[ "${SYNCED[${rel}]:-}" == "${sig}" ]] && continue
    if [[ -f "${f}.sha256" ]]; then
      ln -f "${f}" "${snap}" && cp -f "${f}.sha256" "${snap}.sha256" || continue
      if [[ "$(sha256sum "${snap}" | cut -d' ' -f1)" == "$(digest_of "${snap}.sha256")" ]] \
        && hub_put "${snap}" "${OUT_REL}/${rel}" && hub_put "${snap}.sha256" "${OUT_REL}/${rel}.sha256"; then
        SYNCED[${rel}]="${sig}"
      fi
      rm -f "${snap}" "${snap}.sha256"
    elif hub_put "${f}" "${OUT_REL}/${rel}"; then
      SYNCED[${rel}]="${sig}"
    fi
  done < <(find "${OUT}" -type f -print0 | sort -z)
  declare -p SYNCED > "${ROOT}/synced.state.next" && mv -f "${ROOT}/synced.state.next" "${ROOT}/synced.state"
}

MON_PID=""
TRAIN_PID=""
finish() {
  local rc=$?
  set +e
  # Let the monitor finish an in-flight upload before the final pass, so two uploads of one file never race
  touch "${ROOT}/stop"
  [[ -n "${MON_PID}" ]] && wait "${MON_PID}" 2>/dev/null
  # shellcheck disable=SC1091
  [[ -f "${ROOT}/synced.state" ]] && source "${ROOT}/synced.state"
  log "exiting rc=${rc}; final sync to ${OUT_REL}"
  [[ "${rc}" == "0" ]] || tail -n 40 "${LOG}"
  sync_pass
  rm -rf "${ROOT}"
}
trap finish EXIT
trap 'if [[ -n "${TRAIN_PID}" ]]; then kill -TERM "${TRAIN_PID}" 2>/dev/null || true; else exit 143; fi' TERM INT

log "boot | arm=${ARM_ID} seed=${SEED}"
NGPUS="$(nvidia-smi -L | wc -l)"
if [[ "${NGPUS}" != "${WORLD_SIZE_REQUIRED}" ]]; then
  log "[ERROR] ${NGPUS} GPUs visible; this run requires world size ${WORLD_SIZE_REQUIRED}"
  exit 1
fi

t0=${SECONDS}
hub "${HUB_URL}/file/${BUNDLE_REL}" | tar -xf - -C "${ROOT}/repo"
hub "${HUB_URL}/file/${DEPS_REL}" | tar -xf - -C "${ROOT}/deps"
hub "${HUB_URL}/tar_exact/${INPUTS_REL}" | tar -xf - -C "${ROOT}/inputs"
log "staged code, deps and $(du -sh "${ROOT}/inputs" | cut -f1) of inputs in $((SECONDS - t0))s; verifying SHA256SUMS"
(cd "${ROOT}/inputs" && sha256sum --check --quiet --strict SHA256SUMS) 2>&1 | tee -a "${LOG}"
log "inputs verified; code $(tr -d '\n ' < "${ROOT}/repo/.git_provenance.json")"

code="$(hub -o "${CKPT}.sha256" -w '%{http_code}' "${HUB_URL}/file/${CKPT_REL}.sha256" 2>/dev/null || true)"
case "${code}" in
  200)
    hub -o "${CKPT}" "${HUB_URL}/file/${CKPT_REL}"
    if [[ "$(sha256sum "${CKPT}" | cut -d' ' -f1)" != "$(digest_of "${CKPT}.sha256")" ]]; then
      log "[ERROR] ${CKPT_REL} does not match its .sha256 sidecar; refusing to resume or to overwrite it"
      exit 1
    fi
    SYNCED["${CKPT#"${OUT}"/}"]="$(stat -c '%i.%Y.%s' "${CKPT}")"
    log "hydrated resume checkpoint ($(du -h "${CKPT}" | cut -f1))"
    ;;
  404) rm -f "${CKPT}.sha256"; log "no checkpoint on shared storage; starting from step 0" ;;
  *) log "[ERROR] checkpoint probe on the hub returned HTTP '${code}'"; exit 1 ;;
esac

export PYTHONPATH="${ROOT}/repo:${ROOT}/deps"
export OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
cd "${ROOT}/repo"
"${PY}" - <<'PY' 2>&1 | tee -a "${LOG}"
import importlib.util, platform, subprocess

import numpy, scipy, torch

driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True, check=True).stdout.split()[0]
print(f"[env] python={platform.python_version()} torch={torch.__version__} cuda={torch.version.cuda} "
      f"cudnn={torch.backends.cudnn.version()} nccl={'.'.join(map(str, torch.cuda.nccl.version()))} "
      f"numpy={numpy.__version__} scipy={scipy.__version__} "
      f"flash_attn_installed={importlib.util.find_spec('flash_attn') is not None} driver={driver} "
      f"gpus={torch.cuda.device_count()}x{torch.cuda.get_device_name(0)}", flush=True)
PY

(
  while [[ ! -f "${ROOT}/stop" ]]; do
    nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader \
      >> "${GPU_LOG}" || true
    sync_pass || true
    for _ in $(seq 60); do [[ -f "${ROOT}/stop" ]] && break; sleep 1; done
  done
) &
MON_PID=$!

log "torchrun --standalone --nnodes=1 --nproc_per_node=${WORLD_SIZE_REQUIRED} run-structure-arm"
"${PY}" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${WORLD_SIZE_REQUIRED}" \
  scripts/prospective_validation/run_3d_diversity_intervention.py \
  run-structure-arm \
  --arms-dir "${ROOT}/inputs/structure_diversity_arms" \
  --output-dir "${OUT}" \
  --arm-id "${ARM_ID}" \
  --seed "${SEED}" \
  --eval-bundle-dir "${ROOT}/inputs/natural_eval_bundle" \
  --target-global-real-tokens 131072 \
  --micro-batch-size 8 \
  --precision bf16 \
  --checkpoint-every-steps 400 >> "${LOG}" 2>&1 &
TRAIN_PID=$!
RC=0
wait "${TRAIN_PID}" || RC=$?
if kill -0 "${TRAIN_PID}" 2>/dev/null; then
  RC=0
  wait "${TRAIN_PID}" || RC=$?
fi
exit "${RC}"
