#!/usr/bin/env python3
"""Check a corpus index's per-source family-id declaration against the dataset's own rule, before a job boots.

`IndexedPanModalDataset` refuses an index whose recorded `family_ids_layer1` disagrees with what
`family_ids_description` says about that source tag. The refusal is right, but it arrives minutes into a boot that
has already staged tens of gigabytes. This runs the same comparison on the index document alone, in seconds, so a
mismatch is found before the job is created.

The rule is imported rather than restated: this script holds no opinion about which sources carry Layer-1 families.

Usage:
    check_index_family_declaration.py <track_*_index.json>

Exits 0 when every sequence shard's declaration matches the rule, 1 on any disagreement. An index built before the
declaration existed records nothing, which is reported rather than passed over: for such an index the dataset
applies the rule by source tag, so what matters is that every tag in it is one the rule covers deliberately.

Only sequence shards carry this declaration. Structure chains' accession-prefix pseudo-families are recognised by
enumerating the `AF3D:` id space instead, so there is nothing per source to check on that side.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    LAYER1_FAMILY_IDS,
    family_ids_description,
)


def check_index_document(doc: dict) -> tuple[list[str], list[str], list[str]]:
    """Disagreements, source tags the rule leaves as Layer-1, and tags whose ids it calls something else."""
    disagreements: list[str] = []
    layer1_tags: set[str] = set()
    other_tags: dict[str, str] = {}
    undeclared: set[str] = set()
    for entry in doc.get("seq_shards", []):
        tag = str(entry.get("source_tag", ""))
        what = family_ids_description(tag)
        expected = what == LAYER1_FAMILY_IDS
        if expected:
            layer1_tags.add(tag)
        else:
            other_tags[tag] = what
        if "family_ids_layer1" not in entry:
            undeclared.add(tag)
        elif bool(entry["family_ids_layer1"]) != expected:
            disagreements.append(
                f"{entry.get('shard_id', entry.get('rel_path', '?'))} (source {tag!r}): "
                f"index declares family_ids_layer1={entry['family_ids_layer1']}, the rule says {expected} "
                f"because its ids are {what}"
            )
    lines_layer1 = [f"  {t}: Layer-1 protein families" for t in sorted(layer1_tags)]
    lines_other = [f"  {t}: {w}" for t, w in sorted(other_tags.items())]
    if undeclared:
        lines_layer1.insert(0, f"  (no declaration recorded for {len(undeclared)} source tags: index predates it)")
    return disagreements, lines_layer1, lines_other


USAGE = "usage: check_index_family_declaration.py <track_*_index.json>"


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 0 if len(argv) == 2 and argv[1] in ("-h", "--help") else 2
    path = Path(argv[1])
    # This runs against a path typed by hand at the seal, so say which path is missing rather than raising a
    # traceback that buries it.
    if not path.is_file():
        print(f"no such index document: {path}", file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    doc = json.loads(path.read_text(encoding="utf-8"))
    disagreements, lines_layer1, lines_other = check_index_document(doc)
    print("sources whose stored family ids the rule reads as absent:")
    print("\n".join(lines_other) or "  (none)")
    print("sources the rule treats as carrying Layer-1 families:")
    print("\n".join(lines_layer1) or "  (none)")
    if disagreements:
        print(f"\n{len(disagreements)} shard(s) disagree with the rule; the dataset would refuse this index:")
        print("\n".join(disagreements[:20]))
        return 1
    print("\nevery sequence shard's declaration agrees with the rule")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
