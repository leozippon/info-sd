#!/bin/bash
# MegaCorpus ingestion sidecar launcher for Xirang GPU jobs. A GPU job's boot fetches the deployed copy and runs it in
# the background before training starts:  bash megacorpus_ingest_sidecar_boot.sh <n_workers> [cpu_list=16-95] [job_label]
# It returns at once and always exits 0. In a detached session it fetches the committed sidecar and worker boot scripts
# from the ingestion hub into /var/tmp/megacorpus_sidecar, retrying a busy hub every 30 s for 30 min, and runs the
# sidecar. Launcher and sidecar log to one file per node, <job_label>-<random>.log, in the shared-storage directory
# below (local /var/tmp/megacorpus_sidecar/sidecar.log when shared storage is not mounted).
# This file holds no credential. deploy_megacorpus_sidecar_launcher.sh inserts, as line 2 of the mode-600 copy that
# GPU jobs fetch, the one `export MEGACORPUS_HUB_URL=... MEGACORPUS_HUB_TOKEN=...` line of a cluster-local file;
# without it the sidecar stays inert.
B=/var/tmp/megacorpus_sidecar
mkdir -p "$B" 2>/dev/null || exit 0
L=/home/dataset-assist-0/liuzipeng/s3_5_panmodal_megacorpus/logs/ingest_sidecars
if mkdir -p "$L" 2>/dev/null; then
  export MEGACORPUS_SIDECAR_LOG="$L/$(printf %s "${3:-$(hostname)}" | tr -c a-zA-Z0-9- - | cut -c1-48)-$(od -An -N3 -tx1 /dev/urandom | tr -d " \n").log"
else
  export MEGACORPUS_SIDECAR_LOG="$B/sidecar.log"
fi
setsid bash -c '
  for f in megacorpus_ingest_sidecar.sh boot_megacorpus_ingest_worker.sh; do
    w=0
    until curl -fs -m 120 --noproxy "*" -H "X-Megacorpus-Token: ${MEGACORPUS_HUB_TOKEN}" -o "$0/$f" \
        "${MEGACORPUS_HUB_URL}/file/_bundles/$f"; do  # curl errors stay unprinted: they would show the hub address
      [ "$w" -lt 1800 ] || { echo "[$(date -u +%FT%TZ)] [megacorpus-sidecar] hub not answering for ${w} s; inert"; exit 0; }
      [ "$w" -gt 0 ] || echo "[$(date -u +%FT%TZ)] [megacorpus-sidecar] launcher: hub not answering; retrying"
      sleep 30; w=$(( w + 30 ))
    done
  done
  exec bash "$0/megacorpus_ingest_sidecar.sh" "$@"
' "$B" "${1:-0}" "${2:-16-95}" "${3:-$(hostname)}" < /dev/null >> "$MEGACORPUS_SIDECAR_LOG" 2>&1 &
exit 0
