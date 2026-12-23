"""Run the Cuihu study or an offline CPU integration smoke test."""

import argparse
from collections import Counter
import gzip
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from infosd.capacity_scaling.data import SequenceSplit, load_archive
from infosd.capacity_scaling.explicit_priors import fit_local_biophysics_prior
from infosd.capacity_scaling.staging import seal
from infosd.capacity_scaling.trainer import valid_receipt
from infosd.core.io import sha256_file, write_json_with_sha256
from infosd.mechanistic_physics import backbone_dissection as bb, symbolic_distillation as sd
from infosd.mechanistic_physics.automated_circuit_pipeline import run_pipeline_sanity_controls


def log(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def plain(obj):
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [plain(v) for v in obj]
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def receipt(path, run):
    if valid_receipt(path):
        return json.loads(path.read_text())
    log(path.stem)
    result = plain(run())
    write_json_with_sha256(path, result)
    return result


def join(folds):
    lengths = torch.cat([s.lengths for s in folds])
    return SequenceSplit(
        torch.cat([s.tokens_flat for s in folds]),
        torch.nn.functional.pad(lengths.cumsum(0), (1, 0)),
        lengths,
        np.concatenate([s.cluster_ids for s in folds]),
        np.concatenate([s.seq_ids for s in folds]),
    )


def describe(model, tau, split, cfg, smoke):
    kwargs = dict(temperature=tau, max_seqs=None)
    relp = bb.bit_rooted_relp_attribution(model, split, fp64_rms=True, **kwargs)
    if relp["max_conservation_error"] >= 1e-5:
        raise ArithmeticError(f"RelP conservation failed: max_error={relp['max_conservation_error']:.3e}")
    stats = bb.dissect_swiglu_neurons(model, split, **kwargs, relp=relp)
    stats.pop("write")
    sample = cfg["probe_sequences"]
    results = dict(
        relp=relp,
        neurons=stats,
        ablations=bb.ablate_heads_and_top_neurons(
            model, split, temperature=tau, max_seqs=sample, top_k=cfg["top_k"], relp=relp
        ),
        harmonics=bb.analyze_rope_harmonics_and_ablations(model, split, temperature=tau, max_seqs=sample),
        jacobian=bb.compute_categorical_jacobian(
            model,
            split.prefix(min(cfg["jacobian_sequences"], split.n_sequences)),
            max_len=8 if smoke else 128,
            batch_size=64 if smoke else 256,
            retain_matrices=False,
        ),
        probes=bb.run_counterfactual_sequence_probes(
            model, split, temperature=tau, max_seqs=sample, n_group_draws=2 if smoke else 32
        ),
    )
    if model.config.rung == "p0056k":
        results["taylor"] = bb.compute_p0056k_taylor_ladder(model, split, temperature=tau)
    return results


def kernel_report(model):
    k = bb.extract_layer0_rope_kernel(model)
    return dict(
        amp_by_freq=k.amp_by_freq,
        gain_bound=k.gain_bound,
        copy_diag_excess=k.copy_diag_excess,
        ov_singular_values=k.ov_singular_values,
        match_excess=k.match_excess(range(65)).mean(-1),
    )


def summary(path, rows):
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    seal(path)


def load_model(path, device, prior=None, *, train_digest=None):
    m, meta = bb.load_final_checkpoint(path, device=device, base_prior=prior)
    if train_digest and meta["train_sha256"] != train_digest:
        raise ValueError("Checkpoint training archive differs from study input")
    if meta["calibration_status"] != "ok" or not meta["temperature"]:
        raise ValueError("Uncalibrated checkpoint")
    return m, meta["temperature"]


def run(cfg, out, smoke, storage):
    device = "cpu" if smoke else "cuda"
    root, existing = Path(cfg["dataset_root"]), Path(cfg["checkpoint_root"])
    storage.mkdir(parents=True, exist_ok=True)

    def folds(pattern):
        return [load_archive(str(pattern).format(fold=i)) for i in range(3)]

    def natural(seed):
        return cfg["natural"].format(seed=seed)

    if smoke:
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)

        def toy(n):
            return bb._split(rng.integers(3, size=(n, 8)))

        train = toy(96)
        tests = [toy(4) for _ in range(3)]
        denovo = toy(4)
        mega = digest = None
        cfg.update(top_k=1, jacobian_sequences=1, probe_sequences=2, anchor_sequences=4)
    else:
        train_file = root / cfg["structural_train"]
        train = load_archive(train_file)
        digest = sha256_file(train_file)
        tests = folds(root / cfg["structural_folds"])
        denovo = join(folds(root / cfg["denovo_folds"]))
        mega = root / cfg["megascale"]
        with gzip.open(mega, "rt") as stream:
            domains = Counter(row["stratum"] for row in json.load(stream)["domains"])
        if sorted(domains[k] for k in ("de_novo_design", "seen_pool_natural")) != [130, 226]:
            raise ValueError("Unexpected MegaScale stratum sizes")
    structural = {"F_struct": join(tests), "F_denovo": denovo}
    local = fit_local_biophysics_prior(train)

    def fit(rung, obj="ar", prior=None):
        arm = prior.meta["kind"] if prior else "baseline"
        path = storage / arm / obj / (rung + ".final.pt")
        if not path.exists():
            log(f"Train {arm} {obj} {rung}")
            sd.train_residual_backbone(
                train,
                tests,
                rung=rung,
                objective=obj,
                device=device,
                base_prior=prior,
                max_steps=1 if smoke else None,
                save_path=path,
                train_sha256=digest,
            )
        return load_model(path, device, prior, train_digest=digest)

    models = {}
    for rung in ["p0056k"] if smoke else cfg["structural_rungs"]:
        for obj in ("ar", "mlm_15"):
            key = obj + "_" + rung
            if smoke or rung == "p0646k":
                models[key] = fit(rung, obj)
            else:
                models[key] = load_model(
                    existing / cfg["structural_models"].format(objective=obj, rung=rung), device
                )
        models["local_" + rung] = fit(rung, prior=local)
    panels = {"structural": (train, structural, models)}
    natural_models = {}
    if not smoke:
        for seed in cfg["seeds"]:
            panel = root / natural(seed)
            arm = {
                f"ar_{rung}": load_model(
                    existing / natural(seed) / cfg["natural_models"].format(rung=rung), device
                )
                for rung in cfg["natural_rungs"]
            }
            natural_models[seed] = arm
            natural_train = None
            if seed == 0:
                raw_nat = load_archive(panel / "train.npz")
                cap = cfg.get("symbolic_max_train_seqs")
                natural_train = raw_nat.prefix(min(cap, raw_nat.n_sequences)) if cap else raw_nat
            panels[f"natural_seed_{seed}"] = (
                natural_train,
                {"F": join(folds(panel / cfg["natural_folds"])), "F_denovo": denovo},
                arm,
            )
    ladder_rows = []
    for panel, (training, splits, arm) in panels.items():
        if training is None:
            continue
        artifact = storage / panel / "distilled_biophysics.npz"
        artifact.parent.mkdir(parents=True, exist_ok=True)

        def ladder():
            refs = {
                name: {
                    m.config.rung: bb._evaluate(m, s, t, None)
                    for key, (m, t) in arm.items()
                    if key.startswith("ar_") and m.config.rung != "p0110k"
                }
                for name, s in splits.items()
            }
            return sd.fit_symbolic_distillation_ladder(
                training,
                splits,
                megascale_path=mega,
                neural_refs=refs,
                device=device,
                artifact_path=artifact,
                progress=log,
            )

        file = out / (panel + "_ladder.json")
        if valid_receipt(file) and valid_receipt(artifact):
            result = json.loads(file.read_text())
        else:
            result = plain(ladder())
            write_json_with_sha256(file, result)
        prior = sd.load_symbolic_prior(artifact, result["distilled_biophysics"]["sha256"])
        if panel == "structural":
            distilled = prior
        for kind, row in result.items():
            for name, score in row["eval"].items():
                ladder_rows.append(
                    dict(
                        panel=panel,
                        kind=kind,
                        split=name,
                        k=row["n_free_params"],
                        bic_bits=row["bic_bits"],
                        **score,
                    )
                )
    summary(out / "symbolic.csv", ladder_rows)
    models["distilled_p0056k"] = fit("p0056k", prior=distilled)
    rows = []
    retained = {}
    for panel, (_, splits, arm) in panels.items():
        for key, (m, tau) in arm.items():
            prefix = panel + "_" + key
            receipt(out / (prefix + "_kernel.json"), lambda: kernel_report(m))
            for name, s in splits.items():
                report = receipt(out / (prefix + "_" + name + ".json"), lambda: describe(m, tau, s, cfg, smoke))
                attr = report["relp"]
                rows.append(
                    dict(
                        panel=panel,
                        model=key,
                        split=name,
                        L_base=attr["L_base"],
                        L_cal=attr["L_cal"],
                        gain=attr["total_bit_gain"],
                        max_error=attr["max_conservation_error"],
                        spearman=report["neurons"]["spearman_relp_ablation"],
                    )
                )
                if name != "F_denovo":
                    retained[panel, key] = report
            if mega:
                measures = retained[panel, key]["neurons"]
                comp = {
                    i: np.argsort(-np.array(v))[: cfg["top_k"]].tolist()
                    for i, v in enumerate(measures["composition_correlation"])
                }
                receipt(
                    out / (prefix + "_megascale.json"),
                    lambda: bb.evaluate_megascale_decomposition(
                        m, mega, temperature=tau, compositional_neurons=comp
                    ),
                )
    summary(out / "dissection.csv", rows)

    def compare(arms, anchors, reports):
        masses = {
            key: {
                kind: torch.as_tensor(report["relp"][kind], device=device)
                for kind in ("neuron_relp_bits", "head_relp_bits")
            }
            for key, report in reports.items()
        }
        return bb.match_seeds_hungarian(
            arms, anchors.prefix(min(cfg["anchor_sequences"], anchors.n_sequences)), bit_masses=masses
        )

    def absorption():
        raw, loc, res = "ar_p0056k", "local_p0056k", "distilled_p0056k"
        before, before_loc, after = [retained["structural", key] for key in (raw, loc, res)]
        matching = compare(
            {key: models[key][0] for key in (raw, res)}, structural["F_struct"], {raw: before, res: after}
        )[res]
        pairs = matching["neuron"][0]
        idx = pairs["matched"].cpu().numpy()
        mass = float(np.abs(before["neurons"]["dL_total"])[idx].sum())
        remaining = float(np.abs(after["neurons"]["dL_total"])[pairs["indices"][idx]].sum())
        head_drop = 0.0
        if matching["head"][0]["matched"][0]:
            head_drop = abs(before["ablations"]["head_delta_L"]["0.0"]) - abs(
                after["ablations"]["head_delta_L"]["0.0"]
            )
        gain = before["relp"]["total_bit_gain"]
        l_local_prior = before_loc["relp"]["L_base"]
        l_distilled_prior = after["relp"]["L_base"]
        g_sym = l_local_prior - l_distilled_prior
        l_local_model = before_loc["relp"]["L_cal"]
        l_distilled_model = after["relp"]["L_cal"]
        kappa_vs_local = (
            1.0 - (l_local_model - l_distilled_model) / g_sym if abs(g_sym) > 1e-12 else None
        )
        return dict(
            kappa_abs=1 - after["relp"]["total_bit_gain"] / gain if gain else None,
            kappa_abs_vs_local=kappa_vs_local,
            g_sym_above_local=g_sym,
            L_local_p0056k=l_local_model,
            L_distilled_p0056k=l_distilled_model,
            L_ar_p0056k=before["relp"]["L_cal"],
            residual_gain_after_distilled=after["relp"]["total_bit_gain"],
            definition="kappa_abs = 1 - residual_gain_over_distilled / baseline_gain_over_uniform; kappa_abs_vs_local = 1 - (L[p0056k|H2] - L[p0056k|H2+]) / (L[H2] - L[H2+])",
            matched_neuron_ablation_mass_before=mass,
            matched_neuron_ablation_mass_after=remaining,
            matched_neuron_ablation_mass_drop=mass - remaining,
            matched_neuron_ablation_mass_drop_frac=(mass - remaining) / mass if mass > 0 else None,
            matched_head_ablation_mass_drop=head_drop,
            matched_ablation_mass_drop=mass - remaining + head_drop,
            matching=matching,
        )

    receipt(out / "absorption.json", absorption)
    for rung in [] if smoke else cfg["natural_rungs"]:
        arm = {f"seed_{seed}": values["ar_" + rung][0] for seed, values in natural_models.items()}
        reports = {f"seed_{seed}": retained[f"natural_seed_{seed}", "ar_" + rung] for seed in natural_models}
        receipt(
            out / (rung + "_replication.json"), lambda: compare(arm, panels["natural_seed_0"][1]["F"], reports)
        )
    receipt(out / "sanity.json", run_pipeline_sanity_controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/mechanistic_physics/pure_physics_study.json"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "study.json"
    identity = dict(smoke=args.smoke_cpu, config_sha256=sha256_file(args.config))
    if manifest.exists():
        if not valid_receipt(manifest) or json.loads(manifest.read_text()) != identity:
            raise ValueError("Incompatible study output directory")
    else:
        write_json_with_sha256(manifest, identity)
    log("Start offline smoke test" if args.smoke_cpu else "Start Cuihu study")
    if args.smoke_cpu:
        with tempfile.TemporaryDirectory() as storage:
            run(cfg, out, True, Path(storage))
    else:
        if not torch.cuda.is_available():
            parser.error("CUDA is required for the full study")
        run(cfg, out, False, Path(cfg["new_checkpoints"]))
    log("Complete")


if __name__ == "__main__":
    main()
