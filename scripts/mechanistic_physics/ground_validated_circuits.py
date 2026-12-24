"""Retrieve and classify literature evidence for Holm-confirmed circuits only."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from infosd.core.io import sha256_file, write_json_with_sha256
from infosd.mechanistic_physics import automated_circuit_pipeline as pipeline
from infosd.mechanistic_physics import circuit_study as study


def ground(receipt, output, smoke=False, grounder=None):
    study_result = study.read_receipt(receipt)
    if study_result["smoke"] != smoke:
        raise ValueError("Incompatible study mode")
    if grounder is None and not smoke and any(row["validated"] for row in study_result["circuits"]):
        pipeline.load_dotenv_defaults()
        grounder = pipeline.TavilyS2LiteratureGrounder(s2_min_interval=4.0, backoff=3.0)
    query_cache = {}
    compiled = {
        label: arm
        for arms in study_result.get("compiler", {}).get("arms", {}).values()
        for label, arm in arms.items()
        if label != "portfolio"
    }
    rows = []
    for row in study_result["circuits"]:
        if not row["validated"]:
            continue
        arm = compiled.get(row["circuit_id"], {})
        summary = dict(
            row,
            compiled_delta_L_F_struct=arm.get("F_struct", {}).get("delta_L"),
            compiled_delta_rho=arm.get("megascale", {}).get("delta_rho"),
        )
        terms = pipeline.classify_circuit_novelty(summary, [])["novelty_criteria"]["required_concepts"]
        topic = " ".join(terms) or "amino acid context"
        queries = [
            f"protein sequence {topic} residue interactions",
            f"protein language model {topic} attention neurons",
        ]
        cache_key = tuple(queries)
        if grounder is None:
            citations = [dict(title="Mock protein composition example", source="offline")]
        elif cache_key in query_cache:
            citations = query_cache[cache_key]
        else:
            citations = grounder.search_multi(queries, limit=5)
            query_cache[cache_key] = citations
        evidence = pipeline.classify_circuit_novelty(summary, citations)
        for field in ("matched_citations", "closest_citations"):
            evidence[field] = [{k: v for k, v in ref.items() if k != "excerpt"} for ref in evidence[field]]
        rows.append(dict(circuit_id=row["circuit_id"], queries=queries, **evidence))
    write_json_with_sha256(output, dict(smoke=smoke, adjudication_sha256=sha256_file(receipt), circuits=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=study.RESULTS / "circuit_adjudication.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()
    out = args.output_dir or args.receipt.parent
    ground(args.receipt, out / "grounded_circuits.json", args.smoke_cpu)


if __name__ == "__main__":
    main()
