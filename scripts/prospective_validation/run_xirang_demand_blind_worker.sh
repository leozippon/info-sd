#!/usr/bin/env bash
# Xirang boot stub for the blind demand workers. A job start command runs one hub-fetched script with the worker name
# only, so this stub fetches the shared worker run_xirang_blind_worker.sh (deployed beside it on the hub) and runs it
# for the demand experiment; that script documents the protocol.
set -euo pipefail
WORKER="${1:?Usage: run_xirang_demand_blind_worker.sh <worker>}"
curl -fsS --noproxy '*' -H "X-Arena-Token: ${INFOSD_HUB_TOKEN:?}" -o /tmp/blind_worker.sh \
  "${INFOSD_HUB_URL:?}/file/scripts/xirang_jobs/run_xirang_blind_worker.sh"
exec bash /tmp/blind_worker.sh demand "${WORKER}"
