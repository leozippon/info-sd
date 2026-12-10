#!/usr/bin/env bash
# Cuihu Spot entry point for one milestone evaluation on all visible GPUs; completed stages resume from their receipts.
#   /bin/sh -lc 'exec bash <code_root>/scripts/panmodal_arena/run_cuihu_milestone_eval.sh \
#                  <checkpoint.pt> <output_dir> <standard|key> <code_root> [<leakage_shield_manifest.json>]'
# Exits 0 only when every requested stage has a receipt (see <output_dir>/milestone_summary.json). Evaluation
# provenance comes from <code_root>/.git_provenance.json; the log is <output_dir>/milestone_eval.log.
set -uo pipefail

CKPT="${1:?checkpoint path}"
OUT_DIR="${2:?output dir}"
PRESET="${3:?standard|key}"
CODE_ROOT="${4:?code root}"
SHIELD_MANIFEST="${5:-}"

USER_ROOT="/mnt/c20250608/liuzipeng"
TORCHRUN_BIN="${USER_ROOT}/envs/plm/bin/torchrun"
PG_ROOT="${USER_ROOT}/plm-capability-boundaries"
export OMP_NUM_THREADS=4 NCCL_IB_DISABLE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "${OUT_DIR}"
cd "${CODE_ROOT}" || exit 1
# The platform presets WORLD_SIZE in job containers, which disables the CLI's own torchrun autospawn.
NGPUS="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]')"
if [[ -z "${NGPUS}" || "${NGPUS}" -lt 1 ]]; then
  echo "[ERROR] no CUDA GPUs visible" >&2
  exit 1
fi

ARGS=(
  run --checkpoint "${CKPT}" --output-dir "${OUT_DIR}" --preset "${PRESET}"
  --natural-bundle-dir "${USER_ROOT}/s3_5_epistasis_inputs/step2_natural_bundle"
  --domainome-cohort-json "${PG_ROOT}/results/R1/external_confirmation_20260924/cohort.json"
  --proteingym-ref-csv "${PG_ROOT}/data/proteingym_raw/DMS_substitutions.csv"
  --proteingym-dms-dir "${PG_ROOT}/data/proteingym/DMS_ProteinGym_substitutions"
  --cath42-dir "${USER_ROOT}/data/cath42_ingraham"
)
[[ -n "${SHIELD_MANIFEST}" ]] && ARGS+=(--leakage-shield-manifest "${SHIELD_MANIFEST}")

LOG="${OUT_DIR}/milestone_eval.log"
CHILD_PID=""
trap 'if [[ -n "${CHILD_PID}" ]]; then kill -TERM "${CHILD_PID}" 2>/dev/null; wait "${CHILD_PID}"; fi; exit 143' TERM INT
echo "[$(date -Is)] milestone eval ${CKPT} -> ${OUT_DIR} (${PRESET}, ${NGPUS} GPUs)" | tee -a "${LOG}"
"${TORCHRUN_BIN}" --standalone --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="$(( 29400 + RANDOM % 500 ))" \
  "${CODE_ROOT}/scripts/panmodal_arena/eval_flagship_milestone.py" "${ARGS[@]}" >> "${LOG}" 2>&1 &
CHILD_PID=$!
wait "${CHILD_PID}"
RC=$?
echo "[$(date -Is)] milestone eval exited rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
