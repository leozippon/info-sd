"""CPU tests for the milestone evaluation harness, its CATH 4.2 stage, request markers and the request watcher."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cluster_ops import watch_milestone_eval_requests as watch  # noqa: E402
from scripts.panmodal_arena.eval_flagship_milestone import (  # noqa: E402
    build_request,
    main as milestone_eval_main,
    validate_request,
    write_request,
)
from src.infosd.architectures.evaluation import _unwrap_arch_model  # noqa: E402
from src.infosd.distributed_eval import EvalDistContext  # noqa: E402
from src.infosd.panmodal_arena import cath42_benchmark  # noqa: E402
from src.infosd.panmodal_arena.milestone_eval import (  # noqa: E402
    STAGE_RECEIPT_SCHEMA,
    SUMMARY_FILENAME,
    MilestoneCheckpoint,
    PanModalSequenceAdapter,
    StagePlan,
    load_complete_receipt,
    resolve_stages,
    run_stage_plans,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.infosd.panmodal_arena.spec import ARENA_CHECKPOINT_SCHEMA, build_toy_arena_spec  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402
from tests.panmodal_arena.test_panmodal_flagship import _build_mini_natural_bundle  # noqa: E402

torch.set_num_threads(2)
CHAMPION = "isd_champion_moe_attnres_se3"
CPU = torch.device("cpu")
SINGLE = EvalDistContext(rank=0, world_size=1, local_rank=0, is_distributed=False)


def _toy_model(seed: int = 0) -> PanModalArenaModel:
    torch.manual_seed(seed)
    return PanModalArenaModel(build_toy_arena_spec(CHAMPION, max_seq_len=128)).eval()


def _meta(model: PanModalArenaModel, sha: str = "a" * 64) -> MilestoneCheckpoint:
    return MilestoneCheckpoint(
        name="toy.ckpt.pt", sha256=sha, kind="arena_run", run_id="toy", track="natural_panmodal_arena", global_step=7,
        realized_tokens_seen=None, model_spec=model.spec, eval_arm_id="M2000", eval_seed=0,
        training_git_commit=None, training_config_sha256=None, in_loop_record=None,
    )


def test_resolve_stages_presets_order_and_errors() -> None:
    assert resolve_stages("standard", None) == ("tiers", "probes", "megascale", "domainome", "proteingym217")
    assert resolve_stages("key", None) == (*resolve_stages("standard", None), "cath42")
    assert resolve_stages(None, ["cath42", "tiers"]) == ("tiers", "cath42")
    for preset, stages in (("standard", ["tiers"]), (None, None), (None, ["tiers", "bogus"])):
        with pytest.raises(ValueError):
            resolve_stages(preset, stages)


def test_stage_receipts_resume_failure_and_conflict(tmp_path: Path) -> None:
    meta = _meta(_toy_model())
    calls = {"tiers": 0}

    def _tiers() -> dict:
        calls["tiers"] += 1
        return {"value": np.float64(1.5), "undefined": float("nan")}

    def _broken() -> dict:
        raise FileNotFoundError("asset missing")

    def _run(plans: list[StagePlan]) -> dict:
        return run_stage_plans(plans, output_dir=tmp_path, checkpoint=meta, eval_context={"world_size": 1}, ctx=SINGLE, device=CPU)

    summary = _run([StagePlan("tiers", {"a": 1}, _tiers), StagePlan("probes", {"b": 2}, _broken)])
    assert summary["status"] == "incomplete"
    assert summary["stages"]["tiers"]["status"] == "complete"
    assert summary["stages"]["probes"] == {"status": "failed", "error": "FileNotFoundError: asset missing", "wall_sec": pytest.approx(0.0, abs=5.0)}
    assert summary["stages"]["cath42"] == {"status": "not_requested"}
    assert summary["benchmarks_not_run"] == {"pfmbench_core": "no evaluator exists in this repository"}
    assert not (tmp_path / "probes.json").exists()
    on_disk = json.loads((tmp_path / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert on_disk["stages"]["probes"]["status"] == "failed"
    receipt = load_complete_receipt(tmp_path / "tiers.json")
    assert receipt is not None and receipt["schema"] == STAGE_RECEIPT_SCHEMA
    assert receipt["metrics"] == {"value": 1.5, "undefined": None}
    assert receipt["checkpoint"]["checkpoint_sha256"] == meta.sha256 and receipt["checkpoint"]["global_step"] == 7
    assert receipt["stage_config"] == {"a": 1} and len(receipt["stage_config_sha256"]) == 64

    summary = _run([StagePlan("tiers", {"a": 1}, _tiers), StagePlan("probes", {"b": 2}, lambda: {"ok": 1})])
    assert summary["status"] == "complete" and calls["tiers"] == 1
    assert summary["stages"]["tiers"]["reused"] is True and summary["stages"]["probes"]["reused"] is False

    with pytest.raises(RuntimeError, match="different checkpoint or stage configuration"):
        _run([StagePlan("tiers", {"a": 2}, _tiers)])
    (tmp_path / "tiers.json").write_text((tmp_path / "tiers.json").read_text(encoding="utf-8").replace("1.5", "2.5"), encoding="utf-8")
    assert load_complete_receipt(tmp_path / "tiers.json") is None


def _save_arena_checkpoint(model: PanModalArenaModel, path: Path, *, in_loop_h_train: float) -> None:
    payload = {
        "schema": ARENA_CHECKPOINT_SCHEMA,
        "run_id": "toy_natural_run",
        "config_sha256": "c" * 64,
        "provenance": {"git_commit": "0" * 40},
        "run_spec": {
            "pool_type": "natural", "natural_arm_id": "M2000", "seed": 3, "model_spec": model.spec.to_dict(), "extra_tags": {},
        },
        "global_step": 5,
        "model_state_dict": {f"module.{k}": v for k, v in model.state_dict().items()},
        "milestones": [{"global_step": 5, "H_train": in_loop_h_train}],
    }
    torch.save(payload, path)
    path.with_name(f"{path.name}.sha256").write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")


def test_adapter_equivalence_and_cli_end_to_end_on_toy_checkpoint(tmp_path: Path) -> None:
    model = _toy_model(seed=11)
    adapter = PanModalSequenceAdapter(model)
    assert _unwrap_arch_model(adapter) is adapter
    ids = torch.randint(0, 20, (2, 40))
    ids[0, 5] = 21  # sequence-model mask id == arena ALT_MASK
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[1, 30:] = False
    with torch.no_grad():
        ref = model(ids, valid)
        logits, h_final = adapter.forward_with_readout(ids, valid, right_padded=True)
        tap_logits, taps = adapter.forward_with_layer_taps(ids, valid)
        torch.testing.assert_close(adapter(ids, valid), ref.aa_logits)
        torch.testing.assert_close(logits, ref.aa_logits)
        torch.testing.assert_close(h_final, ref.h_final)
        torch.testing.assert_close(tap_logits, ref.aa_logits)
    assert [name for name, _ in taps][-1] == "final" and all(t.shape[:2] == ids.shape for _, t in taps)

    bundle = _build_mini_natural_bundle(tmp_path / "bundle")
    ms_path = bundle / "benchmarks" / "megascale_ddg.json.gz"
    with gzip.open(ms_path, "rt", encoding="utf-8") as fh:
        ms = json.load(fh)
    seen = next(d for d in ms["domains"] if d["stratum"] == "seen_pool_natural")
    ms["domains"] += [  # the Ridge probe needs >= 2 seen-pool training domains
        {**seen, "wt_name": f"ms_seen_{i}", "variants": [[p, w, m, y + i] for p, w, m, y in seen["variants"]]} for i in (1, 2)
    ]
    with gzip.open(ms_path, "wt", encoding="utf-8") as fh:
        json.dump(ms, fh)
    ckpt = tmp_path / "toy_natural_run.ckpt.pt"
    _save_arena_checkpoint(model, ckpt, in_loop_h_train=4.0)
    out = tmp_path / "eval"
    argv = [
        "run", "--checkpoint", str(ckpt), "--output-dir", str(out), "--stages", "tiers,probes,megascale,domainome",
        "--natural-bundle-dir", str(bundle), "--device", "cpu", "--precision", "fp32", "--batch-size", "4",
    ]
    assert milestone_eval_main(argv) == 1  # domainome has no cohort: reported failed, never omitted
    summary = json.loads((out / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    status = {k: v["status"] for k, v in summary["stages"].items()}
    assert status == {
        "tiers": "complete", "probes": "complete", "megascale": "complete", "domainome": "failed",
        "proteingym217": "not_requested", "cath42": "not_requested",
    }
    assert summary["stages"]["domainome"]["error"] == (
        "RuntimeError: stage configuration failed: FileNotFoundError: --domainome-cohort-json was not given"
    )
    assert summary["checkpoint"]["checkpoint_sha256"] == sha256_file(ckpt) and summary["checkpoint"]["track"] == "natural_panmodal_arena"
    tiers = load_complete_receipt(out / "tiers.json")
    assert tiers is not None
    three = tiers["metrics"]["three_tier"]
    assert {"L_T", "L_H", "L_F", "Delta_cal", "delta_h_shared_cal", "delta_h_family", "delta_h_individual"} <= set(three)
    assert not {"H_train", "delta_h_univ", "delta_h_spec", "delta_h_res"} & set(three)
    assert three["conditioning"] == "pure_sequence_b_ext_0"
    assert tiers["metrics"]["b_ext"]["b_ext_3d_cal"]["conditioning"] == "structure_3d_conditioned"
    d_t = pytest.approx(three["L_T"] - 4.0)
    assert tiers["metrics"]["recomputed_minus_in_loop_record"] == {"L_T": d_t, "H_t": d_t}
    assert tiers["stage_config"]["assets"]["bundle_manifest_sha256"] == sha256_file(bundle / "bundle_manifest.json")
    mega = load_complete_receipt(out / "megascale.json")["metrics"]
    assert set(mega) == {"zero_shot_likelihood_ranking", "frozen_representation_ridge"}

    rerun = [a if a != "tiers,probes,megascale,domainome" else "tiers,megascale" for a in argv]
    assert milestone_eval_main(rerun) == 0
    assert json.loads((out / SUMMARY_FILENAME).read_text(encoding="utf-8"))["stages"]["tiers"]["reused"] is True


def _write_cath_fixture(root: Path) -> list[dict]:
    rng = np.random.default_rng(5)
    chains = []
    for name, length, n_chains in (("1abc.A", 40, 1), ("2def.B", 120, 2), ("3ghi.C", 60, 3), ("9zzz.A", 30, 1)):
        seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=length))
        ca = np.cumsum(rng.normal(0.0, 2.2, size=(length, 3)), axis=0)
        coords = {atom: (ca + off).tolist() for atom, off in (("N", -0.5), ("CA", 0.0), ("C", 0.6), ("O", 1.1))}
        chains.append({"name": name, "seq": seq, "coords": coords, "num_chains": n_chains, "CATH": ["1.10.10"]})
    chains[0]["seq"] = "X" + chains[0]["seq"][1:]  # non-canonical: context mask, never scored
    chains[2]["coords"]["CA"][7] = [float("nan")] * 3  # missing backbone atom: never scored
    root.mkdir(parents=True)
    with (root / "chain_set.jsonl").open("w", encoding="utf-8") as fh:
        for rec in chains:
            fh.write(json.dumps(rec) + "\n")
    splits = {"train": ["9zzz.A"], "validation": [], "test": ["1abc.A", "2def.B", "3ghi.C"]}
    (root / "chain_set_splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (root / "test_split_L100.json").write_text(json.dumps({"test": ["3ghi.C"]}), encoding="utf-8")
    (root / "test_split_sc.json").write_text(json.dumps({"test": ["1abc.A", "3ghi.C"]}), encoding="utf-8")
    return chains


def test_cath42_protocol_subsets_scoring_and_certification(tmp_path: Path) -> None:
    root = tmp_path / "cath42"
    _write_cath_fixture(root)
    model = _toy_model(seed=2)
    res = cath42_benchmark.evaluate_cath42(model, root, track="track_a_zero_leakage", shield_manifest=None, precision="fp32")
    assert res["subset_counts"] == {"all": 3, "short": 1, "single_chain": 2}
    assert res["by_subset"]["short"]["all_masked_one_shot"]["structure_3d_conditioned"]["n_residues_scored"] == 60 - 1
    assert set(cath42_benchmark.stage_config(root, None)["assets"]) == {
        "chain_set.jsonl_sha256", "chain_set_splits.json_sha256", "test_split_L100.json_sha256",
        "test_split_sc.json_sha256", "shield_manifest_sha256",
    }
    assert res["leakage_certification"]["status"] == "unknown"
    one_shot = res["by_subset"]["all"]["all_masked_one_shot"]
    for cond in ("structure_3d_conditioned", "pure_sequence_b_ext_0"):
        assert one_shot[cond]["n_residues_scored"] == 40 + 120 + 60 - 2
        assert np.isfinite(one_shot[cond]["perplexity"]) and 0.0 <= one_shot[cond]["recovery_residue_pooled"] <= 1.0
    assert one_shot["b_ext_3d_bits"] == pytest.approx(
        one_shot["pure_sequence_b_ext_0"]["cross_entropy_bits_per_res"] - one_shot["structure_3d_conditioned"]["cross_entropy_bits_per_res"]
    )
    mlm = res["by_subset"]["all"]["mlm15_conditional"]["structure_3d_conditioned"]["n_residues_scored"]
    assert 0 < mlm < 4 * (40 + 120 + 60)

    shield = tmp_path / "shield.json"
    shield.write_text(json.dumps({"layer2": {"strict_30_by_source": {"cath42_test": {}}, "homolog_50_by_source": {}}}), encoding="utf-8")
    assert cath42_benchmark.leakage_certification("t", shield)["status"] == "certified"
    shield.write_text(json.dumps({"layer2": {"strict_30_by_source": {"proteingym": {}}}}), encoding="utf-8")
    assert cath42_benchmark.leakage_certification("t", shield)["status"] == "not_certified"
    (root / "test_split_sc.json").write_text(json.dumps({"test": ["9zzz.A"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="outside the CATH 4.2 test split"):
        cath42_benchmark.evaluate_cath42(model, root, track="t", shield_manifest=None, precision="fp32")
    (root / "chain_set_splits.json").write_text(json.dumps({"test": ["1abc.A", "missing.Z"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="absent"):
        cath42_benchmark.load_cath42_test_chains(root)


def _marker(tmp_path: Path, stem: str = "ckpt_tok_001b", step: int = 100) -> tuple[Path, dict]:
    out = tmp_path / "run"
    ckpt = out / "checkpoints" / "track_a_zero_leakage" / f"{stem}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    doc = build_request(
        checkpoint_path=ckpt, output_dir=out, run_id="flagship_run", track="track_a_zero_leakage",
        milestone_stem=stem, realized_tokens=10**9, global_step=step,
    )
    return out, doc


def test_request_marker_format_and_rejections(tmp_path: Path) -> None:
    out, doc = _marker(tmp_path)
    assert doc["checkpoint_relpath"] == "checkpoints/track_a_zero_leakage/ckpt_tok_001b.pt"
    path = write_request(out / "milestones", doc)
    assert path.name == "track_a_zero_leakage_ckpt_tok_001b.eval_request.json"
    assert validate_request(json.loads(path.read_text(encoding="utf-8"))) == doc
    with pytest.raises(ValueError, match="not under"):
        build_request(checkpoint_path=tmp_path / "elsewhere.pt", output_dir=out, run_id="r", track="t",
                      milestone_stem="s", realized_tokens=1, global_step=1)
    bad_docs = (
        {**doc, "extra": 1}, {**doc, "checkpoint_relpath": "../x.pt"}, {**doc, "global_step": -1},
        {**doc, "run_id": ""}, {**doc, "run_id": "r'; rm -rf x"}, {**doc, "track": "a/b"},
    )
    for bad in bad_docs:
        with pytest.raises(ValueError):
            validate_request(bad)

    # The trainer hook path must stay stdlib-only (no torch import on the training node).
    code = (
        "import sys; from scripts.panmodal_arena.eval_flagship_milestone import main; "
        f"rc = main(['request', '--checkpoint-path', {str(out / 'checkpoints' / 'x.pt')!r}, '--output-dir', {str(out)!r}, "
        f"'--milestones-dir', {str(out / 'milestones')!r}, '--run-id', 'r', '--track', 't', '--milestone-stem', 'ckpt_tok_002b', "
        "'--realized-tokens', '2', '--global-step', '3']); print(rc, 'torch' in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert proc.stdout.split()[-2:] == ["0", "False"]
    assert (out / "milestones" / "t_ckpt_tok_002b.eval_request.json").is_file()


class _LocalDev(watch.DevMachine):
    """Runs the watcher's remote shell locally, so listing and receipt staging are exercised on real files."""

    def argv(self, script: str) -> list[str]:
        return ["bash", "-c", script]


class _FakeJobs:
    def __init__(self) -> None:
        self.jobs: list[dict] = []
        self.specs: dict[str, dict] = {}

    def list_jobs(self) -> list[dict]:
        return [dict(j) for j in self.jobs]

    def submit(self, name: str, spec: dict) -> None:
        self.jobs.append({"name": name, "state": "Queuing"})
        self.specs[name] = spec

    def finish_all(self, state: str) -> None:
        for job in self.jobs:
            job["state"] = state


def _write_sealed_json(path: Path, doc: dict, *, sidecar_digest: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    Path(f"{path}.sha256").write_text(f"{sidecar_digest or sha256_file(path)}  {path.name}\n", encoding="utf-8")


def test_watcher_creates_one_job_per_verified_request_retries_and_stages_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = tmp_path / "storage"
    monkeypatch.setattr(watch.xirang, "STORAGE_ROOT", str(storage))
    # Run dir "run" under the storage root; an epoch milestone's stem is its exact realized-token count
    out, doc = _marker(storage, stem="ckpt_tok_123456789012")
    write_request(out / "milestones", doc)
    (out / "milestones" / "bad.eval_request.json").write_text("{}", encoding="utf-8")
    ckpt = out / doc["checkpoint_relpath"]
    ckpt.write_bytes(b"weights" * 1000)
    Path(f"{ckpt}.sha256").write_text(f"{sha256_file(ckpt)}  {ckpt.name}\n", encoding="utf-8")

    jobs = _FakeJobs()
    args = watch.parse_args([
        "--run-dir", "run", "--bundle", "_bundles/code.tar", "--key-stems", doc["milestone_stem"],
        "--results-root", str(tmp_path / "results"), "--log", str(tmp_path / "watch.log"),
    ])
    watcher = watch.Watcher(args, _LocalDev(), jobs)
    uploads = out / "logs" / "milestone_uploads.jsonl"
    uploads.parent.mkdir(parents=True)

    # No job until the boot has read the stored checkpoint back and found the sidecar digest
    assert watcher.cycle() and jobs.jobs == []
    uploads.write_text(json.dumps({"file": ckpt.name, "sha256": "0" * 64, "verified": True}) + "\n", encoding="utf-8")
    assert watcher.cycle() and jobs.jobs == []
    with uploads.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"file": ckpt.name, "sha256": sha256_file(ckpt), "verified": True}) + "\n")
    assert watcher.cycle()
    [first] = jobs.jobs
    base = watch.job_base_name(doc)
    assert first["name"] == f"{base}-a1" and watch.xirang.JOB_NAME.match(f"{base}-a9")  # any allowed attempt
    spec = jobs.specs[first["name"]]
    eval_dir = out / "milestone_evals" / f"{doc['track']}_{doc['milestone_stem']}"
    assert spec["run_dir"] == f"run/milestone_evals/{eval_dir.name}" and spec["gpus_per_node"] == 4
    assert spec["milestone_eval"]["checkpoint"] == f"run/{doc['checkpoint_relpath']}"
    assert spec["milestone_eval"]["preset"] == "key"

    # One job per request while it runs; a job that ends without a complete summary leaves the request retryable
    jobs.jobs[0]["state"] = "Running"
    assert watcher.cycle() and len(jobs.jobs) == 1
    _write_sealed_json(eval_dir / "milestone_summary.json", {"status": "incomplete"})
    jobs.finish_all("Failed")
    assert watcher.cycle() and [j["name"] for j in jobs.jobs] == [f"{base}-a1", f"{base}-a2"]
    jobs.finish_all("Failed")
    assert watcher.cycle() and len(jobs.jobs) == 2  # attempt cap: reported, not resubmitted
    lines = (tmp_path / "watch.log").read_text(encoding="utf-8")
    assert "ALERT malformed marker bad.eval_request.json" in lines and f"ALERT {eval_dir.name}: 2 attempts" in lines

    # Receipts of an ended evaluation are staged (the incomplete one above already was) and replaced only by a
    # copy whose every receipt matches its sidecar
    dest = tmp_path / "results" / doc["run_id"] / eval_dir.name
    assert json.loads((dest / "milestone_summary.json").read_text(encoding="utf-8")) == {"status": "incomplete"}
    _write_sealed_json(eval_dir / "tiers.json", {"status": "complete", "delta_h_shared_cal": 0.3}, sidecar_digest="0" * 64)
    _write_sealed_json(eval_dir / "milestone_summary.json", {"status": "complete"})
    (eval_dir / "milestone_eval.log").write_text("log\n", encoding="utf-8")
    assert not watcher.cycle() and not (dest / "tiers.json").exists()
    tiers = {"Delta_cal": 0.0131, "delta_h_shared_cal": 0.3, "delta_h_family": 0.04, "delta_h_individual": 0.01,
             "H_unseen_homolog": 3.9, "optimal_temperature": 1.4, "guardrail_violated": False}
    _write_sealed_json(eval_dir / "tiers.json", {"status": "complete", "stage": "tiers",
                                                "metrics": {"three_tier": tiers}})
    assert watcher.cycle()
    assert sorted(f.name for f in dest.iterdir()) == [
        "milestone_summary.json", "milestone_summary.json.sha256", "tiers.json", "tiers.json.sha256"
    ]
    assert sha256_file(dest / "tiers.json") == sha256_file(eval_dir / "tiers.json") and len(jobs.jobs) == 2

    # Every milestone's calibration error and gains reach the watcher's log, and leaving the floor raises an alert
    lines = (tmp_path / "watch.log").read_text(encoding="utf-8")
    assert f"readout {eval_dir.name}: Delta_cal=0.0131 delta_h_shared_cal=0.3 delta_h_family=0.04" in lines
    assert f"ALERT {eval_dir.name}: Delta_cal 0.0131 bits/res is above the" in lines
    watcher.report_tier_readouts(tmp_path / "absent")
    assert f"readout absent: no {watch.TIER_RECEIPT_FILENAME} staged" in (
        tmp_path / "watch.log").read_text(encoding="utf-8")
