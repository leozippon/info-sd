#!/bin/bash
# Publish the committed code (git HEAD) to MegaCorpus ingestion workers.
# Usage (from the repository, with the `compute` CLI on PATH): publish_megacorpus_code_bundle.sh <megacorpus_root>
# Uploads an immutable tar named after its digest to _bundles/code/, plus the boot and sidecar scripts new pods read,
# and only then repoints _bundles/infosd_megacorpus_ingest.tar.current at the tar. Running workers move to it between
# tasks (boot_megacorpus_ingest_worker.sh); uncommitted changes are never published.
set -euo pipefail
REMOTE="${1:?megacorpus root on the cluster}"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/tree" "$STAGE/up/code" "$STAGE/pointer"
git archive HEAD | tar -x -C "$STAGE/tree"
tar --sort=name --owner=0 --group=0 --mtime=@0 -C "$STAGE/tree" -cf "$STAGE/bundle.tar" .
name="infosd_megacorpus_ingest_$(git rev-parse --short=12 HEAD)_$(sha256sum "$STAGE/bundle.tar" | cut -c1-12).tar"
mv "$STAGE/bundle.tar" "$STAGE/up/code/$name"
cp "$STAGE/tree/scripts/panmodal_arena/xirang/boot_megacorpus_ingest_worker.sh" \
  "$STAGE/tree/scripts/panmodal_arena/xirang/megacorpus_ingest_sidecar.sh" "$STAGE/up/"
compute xirang copy "$STAGE/up/" "$REMOTE/_bundles/"
echo "_bundles/code/$name" > "$STAGE/pointer/infosd_megacorpus_ingest.tar.current"
compute xirang copy "$STAGE/pointer/" "$REMOTE/_bundles/"
echo "published _bundles/code/$name"
