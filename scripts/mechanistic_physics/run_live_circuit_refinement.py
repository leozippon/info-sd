"""Refine train-only dossiers, checkpoint each winner and pin the complete study roster."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from infosd.core.io import sha256_file, write_json_with_sha256
from infosd.mechanistic_physics import automated_circuit_pipeline as pipeline
from infosd.mechanistic_physics import circuit_study as study
from infosd.mechanistic_physics.circuit_dsl import dsl_schema_sha256
from infosd.mechanistic_physics.circuit_intervention import DEFAULT_MAX_EDIT_SITES


class OfflineProposer:
    """Fixed mock responses for the synthetic CPU workflow."""

    last_model = "offline"

    def chat_completion(self, messages):
        masked = json.loads(messages[1]["content"])["unit"]["objective_id"]
        edits = pipeline.EDIT_NAMES + (("mask_past", "mask_future") if masked else ())
        source = pipeline.PLANTED_RULES["charge_contrast" if masked else "composition"][1]
        return json.dumps(
            dict(candidates=[dict(predicate_src=source, edit_predictions=dict.fromkeys(edits, 0))])
        )


def refine(work, out, workers, smoke, client=None):
    source = work / "preparation.json"
    preparation = study.read_receipt(source)
    identity = sha256_file(source)
    if preparation["smoke"] != smoke or preparation["dsl_schema_sha256"] != dsl_schema_sha256():
        raise ValueError("Incompatible preparation")
    resume = work / "refinement" / identity
    pending = any(not (resume / (unit["circuit_id"] + ".json")).exists() for unit in preparation["units"])
    if client is None and pending:
        if smoke:
            client = OfflineProposer()
        else:
            pipeline.load_dotenv_defaults()
            client = pipeline.LightingRelayClient()
            client.probe_models()

    def run(unit):
        name = unit["circuit_id"]
        saved = resume / (name + ".json")
        if saved.exists():
            return study.read_receipt(saved)
        folder = work / "bundles" / name
        bundle = unit["bundles"]
        spec = dict(unit, dossier=study.read_receipt(folder / "dossier.json", bundle["dossier"]))
        for label in ("fit", "val"):
            spec[label] = study.load_bundle(folder / (label + ".npz"), bundle[label])
        spec["select"] = lambda: study.load_bundle(folder / "select.npz", bundle["select"])
        (result,) = pipeline.run_three_round_refinement([spec], client)
        write_json_with_sha256(saved, result)
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(run, preparation.pop("units")))
    traces = {r["circuit_id"]: r.pop("trace") for r in records}
    positive = [r for r in records if r["tier"] == "planted"]
    negative = [r for r in records if r["tier"] == "null"]
    null_eligible = sum(r["eligible"] for r in negative)
    controls = dict(
        planted_recovery=sum(r["eligible"] for r in positive) / len(positive),
        null_eligible=null_eligible,
        null_false_accept_rate=null_eligible / len(negative),
    )
    manifest = dict(
        preparation,
        preparation_sha256=identity,
        roster=records,
        refinement_controls=controls,
        statistical_test_spec=dict(
            mechanism_alpha=0.04,
            compiler_alpha=0.01,
            secondary_fdr=0.05,
            draws=999 if smoke else 99999,
            max_circuits=32,
            max_edit_sites=DEFAULT_MAX_EDIT_SITES,
        ),
    )
    write_json_with_sha256(out / "live_circuit_trace.json", traces)
    return pipeline.seal_precommitment_manifest(manifest, out / "live_circuit_precommitment.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()
    out = args.output_dir or (args.work_dir if args.smoke_cpu else study.RESULTS)
    print(refine(args.work_dir, out, args.workers, args.smoke_cpu))


if __name__ == "__main__":
    main()
