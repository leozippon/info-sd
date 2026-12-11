#!/bin/bash
# The MegaCorpus ingestion plan, in priority order (lower runs first), as run on the dev box.
# Usage: run_megacorpus_ingest_plan.sh <step> <code_dir> <megacorpus_root>
#   queue      enqueue delta screens, UniRef, JGI and AFDB50 (idempotent)
#   queue-staged     enqueue the work on outputs of heavy staging tasks once they exist (idempotent; re-run)
#   index        build a dual-track index here; two more args: <index_dir> <tags> (provisional: "$PROVISIONAL_A,$PROVISIONAL_B")
#   final-index  the final dual-track index over completed queue tasks plus legacy shards; one or two more args:
#                <index_dir> [legacy source tags, default "$FINAL_LEGACY"]; extra builder flags via $EXTRA_INDEX_ARGS;
#                with $DRY_RUN_SHARDS_PER_GROUP=N, the same build over the first N listed shards of each name pattern
#   hash-ahead   hash the shards final-index would read now into $HASH_RECORD (same args and $EXTRA_INDEX_ARGS); re-run
#                to add shards of tasks done since; final-index then hashes only the shards it does not list
#   stage-local      enqueue ESM Atlas slicing and MGnify chunking as heavy staging tasks
#   stage-afdb50-confidence  enqueue the AFDB50 confidence table as a heavy staging task
#   stage-colabfold  ColabFoldDB download (via $PROXY_URL) and extraction, then enqueue its chunking  (run detached)
#   stage-bfd        BFD download (via $PROXY_URL), then enqueue its chunking                       (run detached)
# Staging runs at low CPU priority so the hub on the same box stays responsive. Memory-heavy steps run as
# sidecar_heavy_staging tasks in GPU-pod sidecars, never here. Raw sources are never deleted; every step fails fast and
# is safe to re-run (downloads and chunking resume; chunking resumes from its staged progress record).
set -euo pipefail
STEP="${1:?step}"
CODE="${2:?code dir}"
ROOT="${3:?megacorpus root}"
PY=/opt/conda/bin/python3
# every process of the plan carries the dev box memory guard's marker (devbox_memory_guard.sh); harmless elsewhere
export PYTHONPATH="$CODE:${MEGACORPUS_PYDEPS:?}" CUDA_VISIBLE_DEVICES="" MEGACORPUS_DEVBOX_GUARDED=1
cd "$CODE"
O=("$PY" -u scripts/panmodal_arena/xirang/megacorpus_ingest_orchestrator.py --megacorpus-root "$ROOT")
SHIELD="$ROOT/shield_homolog_m500_m1000_cath42"
PROVISIONAL_A="uniref90_stream,uniref50,s3_4_expanded_seed,foldseek_pdb100*,foldseek_cath50*,cath_s40*"
PROVISIONAL_B="uniref90_homolog_complement,uniref50_homolog_complement"
# shards written before the queue existed (not named after a queue task); OMG_prot50 needs its delta screens
FINAL_LEGACY="uniref90_stream,s3_4_expanded_seed,omg_prot50*,foldseek_pdb100*,foldseek_cath50*,cath_s40*"
# shards hashed ahead for final index <index_dir>, by this same verification code (the build refuses any other record)
HASH_RECORD="$ROOT/_staging/index_hash_ahead/${4:-none}/binary_sha256_record.jsonl"
HASH_RECORD_USED=$([ "$STEP" = final-index ] && [ -f "$HASH_RECORD" ] && echo 1 || true)

fetch() {  # resumable download through the dev-box proxy (direct egress measured at ~15 kB/s)
  curl -fsSL -C - --retry 30 --retry-delay 30 --speed-limit 1000000 --speed-time 300 -x "${PROXY_URL:?}" -o "$2" "$1"
}
[ "$STEP" = queue ] || renice -n 15 $$ > /dev/null

case "$STEP" in
queue)
  "${O[@]}" enqueue-delta-screens --shield-dir "$SHIELD" --include-source-tags "$PROVISIONAL_A" --priority 10
  "${O[@]}" enqueue-seq-chunks --source-tag uniref90 --tracks open_comparable_complement --priority 20
  "${O[@]}" enqueue-seq-chunks --source-tag uniref50 --priority 20
  "${O[@]}" enqueue-seq-chunks --source-tag jgi_gem_genomes --priority 30
  "${O[@]}" enqueue-seq-chunks --source-tag jgi_gem --priority 30
  "${O[@]}" enqueue-delta-screens --shield-dir "$SHIELD" --include-source-tags 'omg_prot50*' --priority 35
  # AFDB50 keeps every entry at ingest (pLDDT known only for cluster representatives, null otherwise); the
  # confidence threshold is applied or waived at index time. Structure sources run first.
  "${O[@]}" enqueue-foldseek-slices --tag-prefix afdb50 --source-tag foldseek_afdb50 --quality afdb_cluster_rep_plddt \
    --quality-rel _staging/afdb_clu_v6_reps.tsv.gz --min-plddt 0 --parts 8 --priority 5
  ;;
queue-staged)
  # ESM Atlas parts and MGnify Track A chunks share priorities 10 + rank, so once AFDB50 (4-5) drains they are taken
  # one for one (about 2:1 structure:sequence in worker time); MGnify Track B chunks follow at 1395 + rank
  if [ -f "$ROOT/_staging/pod_slices/esmatlas30_hq_144slices.done" ]; then
    "${O[@]}" enqueue-foldseek-slices --tag-prefix esmatlas30_hq --source-tag foldseek_esmatlas_hq \
      --quality per_entry_quality_tsv --min-plddt 70 --min-ptm 0.70 --parts 8 --priority 10 --rank-priority
  fi
  # chunk tasks for the chunks staged so far: MGnify records are the representatives of MGnify's own protein
  # clustering; ColabFoldDB members carry their cluster (representative) key, BFD members their A3M entry ordinal
  SEQ="$ROOT/_staging/seq_sources"
  if [ -f "$SEQ/mgnify_proteins_chunk0000.fa.gz" ]; then
    "${O[@]}" enqueue-seq-chunks --source-tag mgnify_proteins --split-fasta-fragments \
      --source-records cluster_representatives --priority 40
  fi
  if [ -f "$SEQ/colabfold_envdb_chunk0000.fa.gz" ]; then
    "${O[@]}" enqueue-seq-chunks --source-tag colabfold_envdb --source-records cluster_members \
      --source-cluster-kind colabfold_envdb_cluster --priority 70
  fi
  if [ -f "$SEQ/bfd_metaclust_chunk0000.fa.gz" ]; then
    "${O[@]}" enqueue-seq-chunks --source-tag bfd_metaclust --source-records cluster_members \
      --source-cluster-kind bfd_a3m_entry --priority 80
  fi
  ;;
stage-local)
  # peak memory about 8 GiB for 37M entries; scratch holds the metadata parquet, then one slice (it gates a source: first)
  "${O[@]}" enqueue-heavy-staging --task-id stage_esmatlas30_hq_slices --priority 1 --mem-gib 16 --scratch-gib 30 \
    slice-esmatlas-db --db-prefix _staging/pod_slices/_esmatlas30_extracted/highquality_clust30 \
    --tag-prefix esmatlas30_hq --n-slices 144 --quality-parquet _staging/esmatlas_metadata/metadata-rc2.parquet \
    --min-plddt 70 --min-ptm 0.70
  "${O[@]}" enqueue-heavy-staging --task-id stage_mgnify_proteins_chunks --priority 3 --mem-gib 4 --scratch-gib 4 \
    chunk-fasta --source-tag mgnify_proteins --source _staging/_raw_protected/mgy_clusters.fa.gz
  ;;
stage-afdb50-confidence)
  # needs AFDB-cluster v6 file 5 (5-allmembers-repId-entryId-cluFlag-taxId.tsv.gz) fetched to the path below;
  # peak memory about 14 GiB for 67M AFDB50 entries; scratch holds one slice's sequences, then the table
  test -f "$ROOT/_staging/afdb_clu_v6_allmembers.tsv.gz" || { echo "AFDB-cluster file 5 not fetched" >&2; exit 1; }
  shopt -s nullglob
  slices=("$ROOT"/_staging/pod_slices/afdb50_slice_[0-9][0-9][0-9].tar "$ROOT"/_staging/pod_slices/afdb50_s[0-9][0-9][0-9])
  shopt -u nullglob
  [ "${#slices[@]}" -gt 0 ] || { echo "no AFDB50 slices" >&2; exit 1; }
  "${O[@]}" enqueue-heavy-staging --task-id stage_afdb50_confidence_table --priority 2 --mem-gib 24 --scratch-gib 8 \
    build-afdb50-confidence-table --reps-tsv _staging/afdb_clu_v6_reps.tsv.gz \
    --members-tsv _staging/afdb_clu_v6_allmembers.tsv.gz --foldseek-tag-prefix afdb50 \
    --foldseek-slices "$(printf '%s\n' "${slices[@]#"$ROOT"/}" | paste -sd, -)" --output-rel _staging/afdb50_confidence
  ;;
stage-colabfold)
  SRC="$ROOT/_staging/seq_sources"
  fetch https://opendata.mmseqs.org/colabfold/colabfold_envdb_202108.db.tar.gz "$SRC/colabfold_envdb_202108.db.tar.gz"
  mkdir -p "$SRC/colabfold_envdb_extracted"
  tar -xzf "$SRC/colabfold_envdb_202108.db.tar.gz" -C "$SRC/colabfold_envdb_extracted" \
    --wildcards '*_db_seq*' '*_db_h*' '*_db_aln*'
  # every member carries its cluster (representative) key from the membership DB `_db_aln`; the membership map
  # needs 4 B per sequence key + 56 B per cluster + 2 GiB (about 16 GiB for 0.74B keys in 0.21B clusters)
  "${O[@]}" enqueue-heavy-staging --task-id stage_colabfold_envdb_chunks --priority 4 --mem-gib 24 --scratch-gib 4 \
    chunk-fasta --source-tag colabfold_envdb --source-format mmseqs_db \
    --source _staging/seq_sources/colabfold_envdb_extracted/colabfold_envdb_202108_db_seq \
    --membership-db _staging/seq_sources/colabfold_envdb_extracted/colabfold_envdb_202108_db_aln \
    --source-cluster-kind colabfold_envdb_cluster
  ;;
stage-bfd)
  SRC="$ROOT/_staging/seq_sources"
  fetch https://storage.googleapis.com/alphafold-databases/casp14_versions/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt.tar.gz \
    "$SRC/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt.tar.gz"
  # one A3M entry is one BFD cluster; members carry its ordinal in `_a3m.ffdata` (memory holds one entry)
  "${O[@]}" enqueue-heavy-staging --task-id stage_bfd_metaclust_chunks --priority 4 --mem-gib 8 --scratch-gib 4 \
    chunk-fasta --source-tag bfd_metaclust --source-format a3m_tar \
    --source _staging/seq_sources/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt.tar.gz \
    --source-cluster-kind bfd_a3m_entry
  ;;
index)  # build a fully hashed dual-track index where the megacorpus root is mounted, at idle CPU/IO priority
  INDEX_DIR="${4:?index dir name}"
  TAGS="${5:?comma-separated exact source tags or explicit prefixes (tag*)}"
  nice -n 19 ionice -c3 "$PY" -u scripts/panmodal_arena/build_dual_track_index.py --megacorpus-root "$ROOT" \
    --output-dir "$ROOT/$INDEX_DIR" --shield-dir "$SHIELD" --tracks both --require-nonempty \
    --require-nonempty-complement --skip-bifurcation-plan --threads 1 --include-source-tags "$TAGS"
  ;;
final-index)  # every listed shard is fully hashed; both tracks apply pLDDT >= 70 with the AFDB50 confidence table, and
  # predicted chains without any confidence stay in Track B only; the table gate (at least 25% of its chains matched)
  # catches a broken join (about 4%) without judging the release's own coverage (34.5% of Track A AFDB50 chains matched
  # on 11 Dec: Track A is rich in singletons, which the release gives no confidence; 53% over all AFDB50 entries)
  INDEX_DIR="${4:?index dir name}"
  LEGACY="${5:-$FINAL_LEGACY}"
  mkdir -p "$ROOT/$INDEX_DIR"
  "${O[@]}" final-shard-list --output "$ROOT/$INDEX_DIR/shard_list.txt" --legacy-source-tags "$LEGACY"
  if [ -n "${DRY_RUN_SHARDS_PER_GROUP:-}" ]; then  # keep N shards per name pattern (digits ignored): every path, minutes
    "$PY" - "$ROOT/$INDEX_DIR/shard_list.txt" "$DRY_RUN_SHARDS_PER_GROUP" <<'PYEOF'
import re, sys
path, n, seen, keep = sys.argv[1], int(sys.argv[2]), {}, []
for rel in open(path, encoding="utf-8").read().split():
    group = re.sub(r"\d+", "#", rel)
    seen[group] = seen.get(group, 0) + 1
    keep += [rel] if seen[group] <= n else []
open(path, "w", encoding="utf-8").write("".join(f"{r}\n" for r in keep))
print(f"dry run: {len(keep)} shards in {len(seen)} name patterns")
PYEOF
  fi
  # shellcheck disable=SC2086  # EXTRA_INDEX_ARGS is a list of flags
  nice -n 19 ionice -c3 "$PY" -u scripts/panmodal_arena/build_dual_track_index.py --megacorpus-root "$ROOT" \
    ${HASH_RECORD_USED:+--binary-sha256-record "$HASH_RECORD"} \
    --output-dir "$ROOT/$INDEX_DIR" --shield-dir "$SHIELD" --tracks both --require-nonempty \
    --require-nonempty-complement --skip-bifurcation-plan --threads 1 --shard-list "$ROOT/$INDEX_DIR/shard_list.txt" \
    --min-plddt 70 --null-confidence drop --track-b-null-confidence keep --confidence-gate-min-matched-fraction 0.25 \
    --confidence-table-source-tags foldseek_afdb50 \
    --structure-confidence-table "$ROOT/_staging/afdb50_confidence/afdb50_confidence_manifest.json" ${EXTRA_INDEX_ARGS:-}
  ;;
hash-ahead)
  : "${4:?index dir name}"
  mkdir -p "$(dirname "$HASH_RECORD")"
  "${O[@]}" final-shard-list --output "$HASH_RECORD.shard_list.txt" --legacy-source-tags "${5:-$FINAL_LEGACY}"
  # shellcheck disable=SC2086  # EXTRA_INDEX_ARGS is a list of flags
  nice -n 19 ionice -c3 "$PY" -u scripts/panmodal_arena/build_dual_track_index.py --megacorpus-root "$ROOT" \
    --threads 1 --shard-list "$HASH_RECORD.shard_list.txt" --binary-sha256-record "$HASH_RECORD" \
    --record-binary-sha256-only ${EXTRA_INDEX_ARGS:-}
  ;;
*)
  echo "unknown step $STEP" >&2
  exit 2
  ;;
esac
