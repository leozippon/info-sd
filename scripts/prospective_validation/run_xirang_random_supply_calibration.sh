#!/usr/bin/env bash
# Xirang 8xA100 worker for the random-data supply calibration (`calibrate-random-supply`) of the cross-supply
# experiment, at the registered 8,000 epochs and the library's defaults for the pool and the trajectory grid.
#
#   run_xirang_random_supply_calibration.sh <scale> <config_id|all>
#
# `all` trains Configs A and B one after another. A single config id trains only that config in its own
# subdirectory, so concurrent jobs of one scale never write the same file. Output directory, relative to the
# shared storage root:
#   prospective_validation/supply_data_collapse/random_supply_calibration/<scale>[/<config_id>]/
# A config is finished when random_supply_<config_id>_<scale>_d<D_rand>_ep8000_s20261209.json and its .sha256
# sidecar exist there; the job's summary is random_supply_calibration.json (+ .sha256), and the weights of every
# trajectory epoch are kept under trajectory_weights/.
#
# Xirang training jobs mount no shared storage; the dev-machine file hub serves it (GET/PUT /file/<rel>, GET
# /tar_exact/<dir>). The job's start command fetches this script and runs it with INFOSD_HUB_URL and
# INFOSD_HUB_TOKEN in the environment; neither is stored in the repository. The output directory is restored from
# the hub at start (finished configs, the latest checkpoint and the kept trajectory weights, so a restarted job
# resumes exactly), uploaded every minute while training and once more at exit; a final upload that keeps failing fails
# the job.
set -euo pipefail

USAGE="Usage: run_xirang_random_supply_calibration.sh <scale> <config_id|all>"
SCALE="${1:?${USAGE}}"
CONFIG="${2:?${USAGE}}"
: "${INFOSD_HUB_URL:?INFOSD_HUB_URL must be set by the job start command}"
: "${INFOSD_HUB_TOKEN:?INFOSD_HUB_TOKEN must be set by the job start command}"

BUNDLE_REL="_bundles/infosd_supply_calibration.tar"
PYDEPS_REL="_bundles/pydeps_cp311.tar"
SIDECAR_REL="scripts/xirang_jobs/megacorpus_ingest_sidecar_boot.sh"
REMOTE="prospective_validation/supply_data_collapse/random_supply_calibration/${SCALE}"
CONFIG_ARGS=()
if [[ "${CONFIG}" != "all" ]]; then
  REMOTE="${REMOTE}/${CONFIG}"
  CONFIG_ARGS=(--configs "${CONFIG}")
fi
WORLD_SIZE=8
EPOCHS=8000

WORK="$(mktemp -d /dev/shm/infosd_supply_cal.XXXXXX)"
OUT="${WORK}/out"
LOG="${OUT}/logs/worker.log"
mkdir -p "${WORK}/repo" "${WORK}/deps" "${WORK}/cache" "${OUT}"

hub() { curl -fsS --noproxy '*' -H "X-Arena-Token: ${INFOSD_HUB_TOKEN}" "$@"; }

# Restore the output directory; HTTP 404 means a fresh start, any other failure aborts.
code="$(curl -sS --noproxy '*' -H "X-Arena-Token: ${INFOSD_HUB_TOKEN}" -o "${WORK}/restore.tar" \
  -w '%{http_code}' "${INFOSD_HUB_URL}/tar_exact/${REMOTE}")"
case "${code}" in
  200) tar -xf "${WORK}/restore.tar" -C "${OUT}" ;;
  404) ;;
  *) echo "[ERROR] Restoring ${REMOTE} from the hub failed with HTTP ${code}" >&2; exit 1 ;;
esac
rm -f "${WORK}/restore.tar"
mkdir -p "${OUT}/logs"

log() { echo "[$(date -Is)] $*" | tee -a "${LOG}"; }

declare -A SYNCED=()
# Upload new or changed files of OUT (the library's dot-prefixed temp files excluded); nonzero if any upload failed.
sync_out() {
  local f rel sig rc=0
  while IFS= read -r -d '' f; do
    rel="${f#"${OUT}/"}"
    sig="$(stat -c '%Y:%s' "${f}" 2>/dev/null)" || continue
    [[ "${SYNCED[${rel}]:-}" == "${sig}" ]] && continue
    if hub -T "${f}" "${INFOSD_HUB_URL}/file/${REMOTE}/${rel}" >/dev/null; then
      SYNCED[${rel}]="${sig}"
    else
      rc=1
    fi
  done < <(find "${OUT}" -type f ! -name '.*' -print0)
  return "${rc}"
}

# One JSON line per new checkpoint: optimizer steps, tokens, next epoch, training wall time, trajectory so far.
progress() {
  "${PY}" - "$1" <<'PY'
import json, sys
import torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
wall = float(ck["wall_sec"])
traj = ck["trajectory"]
print(json.dumps({
    "cfg_tag": ck["cfg_tag"], "world_size": ck["resume_contract"]["world_size"], "g_step": ck["g_step"],
    "seen_toks": ck["seen_toks"], "next_epoch": ck["next_epoch"], "wall_sec": round(wall),
    "steps_per_sec": round(ck["g_step"] / wall, 3), "trajectory_points": len(traj),
    "last_point": traj[-1] if traj else None,
}))
PY
}

PY="$(command -v python3)"
if ! "${PY}" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  log "[ERROR] ${PY} has no CUDA-enabled torch"
  exit 1
fi
NGPUS="$(nvidia-smi -L | wc -l)"
if [[ "${NGPUS}" != "${WORLD_SIZE}" ]]; then
  log "[ERROR] The calibration runs at world size ${WORLD_SIZE}; ${NGPUS} GPUs are visible"
  exit 1
fi

# Best-effort low-priority ingestion sidecar on the cores training leaves idle (16-95): fetched with a 30 s limit
# into its own /tmp directory and started detached there with no inherited stdio; a missing file, a failed fetch or
# its exit status never affects this job.
SIDECAR_DIR="$(mktemp -d /tmp/infosd_sidecar.XXXXXX 2>/dev/null)" || SIDECAR_DIR=""
if [[ -n "${SIDECAR_DIR}" ]] && hub --max-time 30 -o "${SIDECAR_DIR}/boot.sh" "${INFOSD_HUB_URL}/file/${SIDECAR_REL}" 2>/dev/null; then
  ( cd "${SIDECAR_DIR}" && TMPDIR="${SIDECAR_DIR}" bash boot.sh 20 16-95 </dev/null >/dev/null 2>&1 & ) || true
  log "Ingestion sidecar started on cores 16-95"
else
  log "Ingestion sidecar unavailable; training without it"
fi

hub "${INFOSD_HUB_URL}/file/${BUNDLE_REL}" | tar -xf - -C "${WORK}/repo"
hub "${INFOSD_HUB_URL}/file/${PYDEPS_REL}" | tar -xf - -C "${WORK}/deps"
GIT_COMMIT="$("${PY}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["git_commit"])' \
  "${WORK}/repo/.git_provenance.json")"

export PYTHONPATH="${WORK}/repo:${WORK}/deps"
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

log "Random-supply calibration scale=${SCALE} config=${CONFIG} world_size=${NGPUS} epochs=${EPOCHS} git=${GIT_COMMIT} out=${REMOTE}"
# The architecture each config trains, from the solver its one model constructor calls
ARCH="$("${PY}" - "${SCALE}" "${CONFIG}" <<'PY'
import json, sys
from src.infosd.prospective_validation.demand_supply_matrix import (
    SUPPLY_CONFIG_IDS, parse_nominal_params, solve_prospective_config_architecture,
)
scale, config = sys.argv[1], sys.argv[2]
nominal = parse_nominal_params(scale)[1]
out = {}
for cid in SUPPLY_CONFIG_IDS if config == "all" else [config]:
    spec, _, meta = solve_prospective_config_architecture(cid, scale, target_p_total=nominal)
    out[cid] = {
        "n_params_total": meta["n_params_total"], "n_params_sparse_engram": meta["n_params_sparse_engram"],
        "engram_orders": list(spec.engram.orders) if spec.engram is not None else None,
    }
print(json.dumps(out))
PY
)"
log "architecture ${ARCH}"
env -u INFOSD_HUB_URL -u INFOSD_HUB_TOKEN "$(dirname "${PY}")/torchrun" \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${WORLD_SIZE}" \
  "${WORK}/repo/scripts/prospective_validation/run_prospective_demand_supply.py" \
  calibrate-random-supply \
  --out-dir "${OUT}" \
  ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} \
  --calibration-scale "${SCALE}" \
  --pool-tokens-per-param 0.80 \
  --epochs "${EPOCHS}" \
  --weight-decay 0.0 \
  --seq-len 256 \
  --batch-size 64 \
  --optimizer muon \
  --precision bf16 \
  --eval-max-sequences 4096 \
  --eval-draws 8 \
  --cache-dir "${WORK}/cache" >> "${LOG}" 2>&1 &
TRAIN_PID=$!

declare -A CKPT_SEEN=()
while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep 60
  for ck in "${OUT}"/checkpoints/*.pt; do
    [[ -f "${ck}" ]] || continue
    sig="$(stat -c '%Y:%s' "${ck}" 2>/dev/null)" || continue
    [[ "${CKPT_SEEN[${ck}]:-}" == "${sig}" ]] && continue
    CKPT_SEEN[${ck}]="${sig}"
    log "progress $(progress "${ck}" 2>/dev/null || echo "unreadable ${ck##*/}")"
    log "gpu index,memory.used,memory.total,utilization $(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader | paste -sd';')"
    log "cpu loadavg $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null), nice-19 processes $(ps -eo ni= 2>/dev/null | awk '$1 == 19' | wc -l)"
  done
  sync_out || log "[WARN] Some uploads failed; retrying on the next pass"
done
RC=0
wait "${TRAIN_PID}" || RC=$?
log "calibrate-random-supply exited with rc=${RC}"

for attempt in 1 2 3 4 5; do
  sync_out && exit "${RC}"
  echo "[$(date -Is)] [WARN] Final upload attempt ${attempt} incomplete" >&2
  sleep 30
done
echo "[$(date -Is)] [ERROR] Final upload of ${REMOTE} failed; outputs remain only on this node" >&2
exit 1
