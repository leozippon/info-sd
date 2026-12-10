#!/usr/bin/env bash
# Xirang 8xA100 worker for the blind runs of one pre-registered experiment.
#
#   run_xirang_blind_worker.sh <demand|supply> <worker>
#
# Several workers (one job each, distinct <worker> names) share one queue on the shared storage:
#   prospective_validation/demand_diversity_matrix/demand_blind_queue.json (+ .sha256)   for demand
#   prospective_validation/supply_data_collapse/supply_blind_queue.json (+ .sha256)      for supply
# built by `queue-<experiment>-blind` from the committed frozen predictions. The code bundle
# _bundles/infosd_<experiment>_blind.tar is a `git archive` of the commit that froze them, so it ships the frozen
# file; `run-worker --allow-phase blind` refuses every spec unless that file hashes to the queue's
# frozen_prediction_sha256.
#
# Xirang training jobs mount no shared storage, so the library's file leases cannot coordinate them. Workers claim
# runs through the dev-machine file hub (GET/PUT /file/<rel>, GET /tar_exact/<dir>) instead: a worker writes
# claims/<run_id>/<worker>.json, reads that directory back and keeps the run only if its claim is the sole active
# one (otherwise it withdraws), so at most one worker ever trains a run. Each claimed run is trained by `run-worker`
# on a one-spec queue holding the queue's spec unchanged, at world size 8. The worker then publishes the receipt
# runs/<run_id>.json (+ .sha256) and the final live/<run_id>/live.json, reads them back to verify, and claims the
# next free run in queue order. It exits 0 once no run is free (every run has a receipt or another worker's claim)
# and nonzero on any failure, keeping its claim so that no other worker retries the run; relaunching the same
# <worker> name retrains its unfinished claim from scratch. Checkpoints stay on node-local memory (/dev/shm) and
# die with the job; the non-preemptible queue is what keeps long runs safe.
#
# A job start command runs one hub-fetched script with the worker name only, so each experiment has a boot stub
# (run_xirang_<experiment>_blind_worker.sh) that fetches this script and runs it with INFOSD_HUB_URL and
# INFOSD_HUB_TOKEN in the environment; neither is stored in the repository.
set -euo pipefail

USAGE="Usage: run_xirang_blind_worker.sh <demand|supply> <worker>"
EXPERIMENT="${1:?${USAGE}}"
WORKER="${2:?${USAGE}}"
: "${INFOSD_HUB_URL:?INFOSD_HUB_URL must be set by the job start command}"
: "${INFOSD_HUB_TOKEN:?INFOSD_HUB_TOKEN must be set by the job start command}"
[[ "${WORKER}" =~ ^[a-z0-9_]+$ ]] || { echo "[ERROR] Worker name must match [a-z0-9_]+" >&2; exit 2; }

case "${EXPERIMENT}" in
  demand) SHARE="prospective_validation/demand_diversity_matrix" ;;
  supply) SHARE="prospective_validation/supply_data_collapse" ;;
  *) echo "[ERROR] ${USAGE}" >&2; exit 2 ;;
esac
QUEUE_REL="${SHARE}/${EXPERIMENT}_blind_queue.json"
CODE_REL="_bundles/infosd_${EXPERIMENT}_blind.tar"
DATA_REL="_bundles/exp1_fixed_d64m_bundle.tar"
PYDEPS_REL="_bundles/pydeps_cp311.tar"
SIDECAR_REL="scripts/xirang_jobs/megacorpus_ingest_sidecar_boot.sh"
WORLD_SIZE=8

WORK="$(mktemp -d "/dev/shm/infosd_${EXPERIMENT}_blind.XXXXXX")"
OUT="${WORK}/out"
# Blind logs are named apart from the calibration workers' logs/worker_<worker>.log in the same share.
LOG_NAME="${EXPERIMENT}_blind_worker_${WORKER}.log"
LOG="${OUT}/logs/${LOG_NAME}"
mkdir -p "${WORK}/repo" "${WORK}/deps" "${WORK}/bundle" "${WORK}/queues" "${WORK}/tmp" "${OUT}/logs"
export TMPDIR="${WORK}/tmp"

log() { echo "[$(date -Is)] [${WORKER}] $*" | tee -a "${LOG}"; }
# hub_get <rel> [curl options]
hub_get() { curl -fsS --noproxy '*' -H "X-Arena-Token: ${INFOSD_HUB_TOKEN}" "${@:2}" "${INFOSD_HUB_URL}/file/$1"; }

PY="$(command -v python3)"
"${PY}" -c 'import torch; assert torch.cuda.is_available()' || { log "[ERROR] ${PY} has no CUDA-enabled torch"; exit 1; }
NGPUS="$(nvidia-smi -L | wc -l)"
[[ "${NGPUS}" == "${WORLD_SIZE}" ]] || { log "[ERROR] Blind runs train at world size ${WORLD_SIZE}; ${NGPUS} GPUs are visible"; exit 1; }

# Best-effort low-priority ingestion sidecar on the cores training leaves idle (16-95): fetched with a 30 s limit
# into its own /tmp directory and started detached there with no inherited stdio; a missing file, a failed fetch or
# its exit status never affects this job.
SIDECAR_DIR="$(mktemp -d /tmp/infosd_sidecar.XXXXXX 2>/dev/null)" || SIDECAR_DIR=""
if [[ -n "${SIDECAR_DIR}" ]] && hub_get "${SIDECAR_REL}" --max-time 30 -o "${SIDECAR_DIR}/boot.sh" 2>/dev/null; then
  ( cd "${SIDECAR_DIR}" && TMPDIR="${SIDECAR_DIR}" bash boot.sh 20 16-95 </dev/null >/dev/null 2>&1 & ) || true
  log "Ingestion sidecar started on cores 16-95"
else
  log "Ingestion sidecar unavailable; training without it"
fi

hub_get "${CODE_REL}" | tar -xf - -C "${WORK}/repo"
hub_get "${PYDEPS_REL}" | tar -xf - -C "${WORK}/deps"
hub_get "${DATA_REL}" | tar -xf - -C "${WORK}/bundle"
hub_get "${QUEUE_REL}" > "${WORK}/queue.json"
hub_get "${QUEUE_REL}.sha256" > "${WORK}/queue.json.sha256"
[[ "$(sha256sum < "${WORK}/queue.json" | cut -d' ' -f1)" == "$(cut -d' ' -f1 "${WORK}/queue.json.sha256")" ]] \
  || { log "[ERROR] Queue digest differs from its .sha256 sidecar"; exit 1; }

# Hub coordination helper: claim-next, one-spec, sync, publish (see the header for the protocol).
COORD="${WORK}/coordinate.py"
cat > "${COORD}" <<'PY'
import hashlib, io, json, os, sys, tarfile, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path

HUB, TOKEN = os.environ["INFOSD_HUB_URL"].rstrip("/"), os.environ["INFOSD_HUB_TOKEN"]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(method, rel, data=None):
    """Hub request returning the body, or None on 404; failures are retried for about ten minutes, then raised."""
    for attempt in range(30):
        req = urllib.request.Request(f"{HUB}/{rel}", data=data, method=method, headers={"X-Arena-Token": TOKEN})
        try:
            with OPENER.open(req, timeout=300) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            if attempt == 29:
                raise
        except OSError:
            if attempt == 29:
                raise
        time.sleep(20)


def put(rel, data):
    call("PUT", f"file/{rel}", data)


def tree(rel):
    """{path relative to rel: bytes} for a hub directory ({} if it does not exist)."""
    body = call("GET", f"tar_exact/{rel}")
    if body is None:
        return {}
    with tarfile.open(fileobj=io.BytesIO(body)) as tar:
        return {m.name.removeprefix("./"): tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def claim_body(worker, state):
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return json.dumps({"worker": worker, "state": state, "updated_at_utc": at}).encode()


def holders(files, prefix=""):
    """Workers with an active claim among claim files named <prefix><worker>.json."""
    return {
        name[len(prefix):-len(".json")]
        for name, body in files.items()
        if name.startswith(prefix) and "/" not in name[len(prefix):] and json.loads(body)["state"] == "claimed"
    }


def completed(runs, run_id):
    rec, side = runs.get(f"{run_id}.json"), runs.get(f"{run_id}.json.sha256")
    return rec is not None and side is not None and side.split()[0].decode() == hashlib.sha256(rec).hexdigest()


def claim_next(queue_json, share, worker):
    """Print and claim the first free run in queue order (exit 0); exit 3 if only contended runs were free, 4 if none."""
    run_ids = [s["run_id"] for s in json.loads(Path(queue_json).read_text(encoding="utf-8"))["specs"]]
    runs, claims = tree(f"{share}/runs"), tree(f"{share}/claims")
    contended = False
    for rid in run_ids:
        if completed(runs, rid) or holders(claims, f"{rid}/") - {worker}:
            continue
        mine = f"{share}/claims/{rid}/{worker}.json"
        put(mine, claim_body(worker, "claimed"))
        if holders(tree(f"{share}/claims/{rid}")) == {worker}:
            print(rid)
            return 0
        put(mine, claim_body(worker, "withdrawn"))
        contended = True
    done = sum(completed(runs, rid) for rid in run_ids)
    print(f"{done}/{len(run_ids)} runs have receipts; the rest are claimed by other workers", file=sys.stderr)
    return 3 if contended else 4


def one_spec(queue_json, run_id, out_json):
    doc = json.loads(Path(queue_json).read_text(encoding="utf-8"))
    specs = [s for s in doc["specs"] if s["run_id"] == run_id]
    if len(specs) != 1:
        raise SystemExit(f"{run_id} occurs {len(specs)} times in {queue_json}")
    Path(out_json).write_text(json.dumps({**doc, "n_specs": 1, "specs": specs}, indent=2, sort_keys=True) + "\n")
    return 0


def sync(out_dir, share, run_id, log_name):
    """Upload the run's live record and the worker log (progress only; publish is authoritative)."""
    for rel in (f"live/{run_id}/live.json", f"logs/{log_name}"):
        path = Path(out_dir) / rel
        if path.is_file():
            put(f"{share}/{rel}", path.read_bytes())
    return 0


def publish(out_dir, share, run_id, world_size):
    """Upload receipt, sidecar and final live record after checking them; read each back from the hub."""
    out = Path(out_dir)
    rels = (f"runs/{run_id}.json", f"runs/{run_id}.json.sha256", f"live/{run_id}/live.json")
    rec, side, live = ((out / rel).read_bytes() for rel in rels)
    receipt, live_doc = json.loads(rec), json.loads(live)
    problems = []
    if side.split()[0].decode() != hashlib.sha256(rec).hexdigest():
        problems.append("receipt digest differs from its sidecar")
    if receipt.get("status") != "complete" or receipt.get("run_id") != run_id:
        problems.append(f"receipt status {receipt.get('status')!r} / run id {receipt.get('run_id')!r}")
    if live_doc.get("run_id") != run_id or int(live_doc["world_size"]) != int(world_size):
        problems.append(f"live record run id {live_doc.get('run_id')!r} / world size {live_doc.get('world_size')}")
    if int(live_doc["realized_tokens_seen"]) != int(receipt["target_realized_tokens"]):
        problems.append(f"live tokens {live_doc['realized_tokens_seen']} != {receipt['target_realized_tokens']}")
    if problems:
        raise SystemExit(f"{run_id}: refusing to publish: " + "; ".join(problems))
    for rel, data in zip(rels, (rec, side, live)):
        put(f"{share}/{rel}", data)
        if call("GET", f"file/{share}/{rel}") != data:
            raise SystemExit(f"{run_id}: hub copy of {rel} differs from the local file")
    print(json.dumps({"run_id": run_id, "world_size": live_doc["world_size"], "global_step": live_doc["global_step"],
                      "wall_sec": receipt["wall_sec"], "receipt_sha256": hashlib.sha256(rec).hexdigest()}))
    return 0


COMMANDS = {"claim-next": claim_next, "one-spec": one_spec, "sync": sync, "publish": publish}
if __name__ == "__main__":
    sys.exit(COMMANDS[sys.argv[1]](*sys.argv[2:]))
PY
coord() { "${PY}" -I "${COORD}" "$@"; }
trap 'coord sync "${OUT}" "${SHARE}" none "${LOG_NAME}" || true' EXIT

GIT_COMMIT="$("${PY}" -c 'import json, sys; d = json.load(open(sys.argv[1])); assert not d["git_worktree_dirty"]; print(d["git_commit"])' \
  "${WORK}/repo/.git_provenance.json")"
export PYTHONPATH="${WORK}/repo:${WORK}/deps"
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1
log "Blind ${EXPERIMENT} worker | world_size=${NGPUS} | git=${GIT_COMMIT} | queue sha256=$(cut -d' ' -f1 "${WORK}/queue.json.sha256")"

while :; do
  RC=0
  RUN_ID="$(coord claim-next "${WORK}/queue.json" "${SHARE}" "${WORKER}" 2>>"${LOG}")" || RC=$?
  case "${RC}" in
    0) ;;
    3) log "Lost a contended claim; re-scanning the queue"; sleep $(( 10 + RANDOM % 30 )); continue ;;
    4) log "No free run is left; exiting"; exit 0 ;;
    *) log "[ERROR] claim-next failed with rc=${RC}"; exit "${RC}" ;;
  esac
  log "Claimed ${RUN_ID}"
  coord one-spec "${WORK}/queue.json" "${RUN_ID}" "${WORK}/queues/${RUN_ID}.json"
  env -u INFOSD_HUB_URL -u INFOSD_HUB_TOKEN "$(dirname "${PY}")/torchrun" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${WORLD_SIZE}" \
    "${WORK}/repo/scripts/prospective_validation/run_prospective_demand_supply.py" \
    run-worker \
    --queue-json "${WORK}/queues/${RUN_ID}.json" \
    --out-dir "${OUT}" \
    --bundle-dir "${WORK}/bundle" \
    --allow-phase blind \
    --repo-root "${WORK}/repo" \
    --checkpoint-interval-sec 240 >> "${LOG}" 2>&1 &
  TRAIN_PID=$!
  while kill -0 "${TRAIN_PID}" 2>/dev/null; do
    sleep 30
    coord sync "${OUT}" "${SHARE}" "${RUN_ID}" "${LOG_NAME}" || log "[WARN] Progress upload failed; retrying"
  done
  wait "${TRAIN_PID}" || RC=$?
  if [[ "${RC}" != "0" ]]; then
    log "[ERROR] run-worker for ${RUN_ID} exited with rc=${RC}; keeping the claim"
    exit "${RC}"
  fi
  SUMMARY="$(coord publish "${OUT}" "${SHARE}" "${RUN_ID}" "${WORLD_SIZE}" 2>>"${LOG}")" \
    || { log "[ERROR] Publishing ${RUN_ID} failed; its outputs remain only on this node"; exit 1; }
  log "Published ${SUMMARY}"
  rm -rf "${OUT}/checkpoints/${RUN_ID}"
done
