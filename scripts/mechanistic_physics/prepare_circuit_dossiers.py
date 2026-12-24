"""Fit frozen priors and export train-only calibration data for offline refinement."""

import argparse
from collections import defaultdict
import fcntl
import gc
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from infosd.capacity_scaling.data import load_archive
from infosd.capacity_scaling.explicit_priors import evaluate_frozen_base_prior
from infosd.capacity_scaling.staging import seal
from infosd.capacity_scaling.trainer import valid_receipt
from infosd.core.io import sha256_file, write_json_with_sha256
from infosd.mechanistic_physics import automated_circuit_pipeline as discovery
from infosd.mechanistic_physics import backbone_dissection as bb
from infosd.mechanistic_physics import symbolic_distillation as sd
from infosd.mechanistic_physics import circuit_study as study
from infosd.mechanistic_physics.circuit_dsl import dsl_schema_sha256


def prepare_prior(train, name, work, device, digest):
    path = work / (name + ".npz")
    # Workers for different rungs of one objective share the same sealed fit.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            sd.save_symbolic_prior(
                path, sd.fit_symbolic_prior(train, name, device=device, train_sha256=digest)
            )
    prior = sd.load_symbolic_prior(path).to(device)
    if prior.meta["kind"] != name or prior.meta.get("train_sha256") != digest:
        raise ValueError("Incompatible prior in working directory")
    return prior, sha256_file(path)


def prepare_bases(train, config, work, device, smoke):
    digest = study.digest_split(train)
    priors, hashes = {}, {}
    for name in study.STUDY_PRIORS:
        if name == study.BASES["mlm_15"] and torch.device(device).type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        priors[name], hashes[name] = prepare_prior(train, name, work, device, digest)
    archives = {}
    if not smoke:
        files = study.evaluation_files(config)
        for key, path in files.items():
            # Prefer published checksums. An unsealed file is hashed as opaque bytes.
            sidecar = Path(str(path) + ".sha256")
            archives[key] = sidecar.read_text().split()[0] if sidecar.exists() else sha256_file(path)
        structural = study.join([load_archive(files[f"F_struct_{i}"]) for i in range(3)])
        value = sd.evaluate_symbolic_prior_ar(priors[study.BASES["ar"]], structural, device=device)["L_bits"]
        if abs(value - 3.97384678602386) > 5e-6 or not np.isfinite(value):
            raise ArithmeticError("Saturated AR replication gate failed")
    return priors, hashes, archives


def model_roster(config, work, train, priors, device, smoke, skip, train_filter=None):
    models, specs = {}, {}
    archive_hashes = {}
    if not smoke and not train_filter:
        root = Path(config["dataset_root"])
        archive_hashes["structural", 0] = sha256_file(root / config["structural_train"])
        for seed in config["seeds"]:
            archive_hashes["natural", seed] = sha256_file(
                root / config["natural"].format(seed=seed) / "train.npz"
            )
    digest = study.digest_split(train)

    def register(arm, objective, rung, panel="structural", seed=0):
        name = f"{panel}_{arm}_{objective}_{rung}_{seed}"
        spec = dict(arm=arm, objective=objective, rung=rung, panel=panel, seed=seed)
        if arm != "random":
            prior = priors.get(arm)
            spec.update(source="existing", prior_digest=bb._prior_digest(prior) if prior else None)
            if panel == "structural":
                if arm == "local_biophysics" or (
                    arm == "baseline" and not study.checkpoint_path(config, work, spec).exists()
                ):
                    spec["source"] = "legacy"
                if smoke or arm in study.BASES.values():
                    spec.update(source="pilot", train_sha256=digest)
                    path = study.checkpoint_path(config, work, spec)
                    if not path.exists():
                        if skip:
                            raise FileNotFoundError(f"Missing pilot checkpoint for {name}")
                        path.parent.mkdir(exist_ok=True, parents=True)
                        sd.train_residual_backbone(
                            train,
                            None,
                            rung=rung,
                            objective=objective,
                            selection_tier="T_pilot",
                            train_sha256=digest,
                            device=device,
                            base_prior=prior,
                            save_path=path,
                            max_steps=1 if smoke else None,
                        )
                        seal(path)
                    if not valid_receipt(path):
                        raise ValueError("Unsealed pilot checkpoint")
            path = study.checkpoint_path(config, work, spec)
            if spec["source"] != "pilot":
                spec["train_sha256"] = archive_hashes[panel, seed]
                if Path(str(path) + ".sha256").exists() and not valid_receipt(path):
                    raise ValueError("Invalid existing checkpoint checksum")
            spec["checkpoint_sha256"] = sha256_file(path)
        models[name] = study.load_model(config, work, spec, priors, device)
        specs[name] = spec

    if train_filter:
        objective, rung = train_filter
        register(study.BASES[objective], objective, rung)
        return specs, models
    for objective, base in study.BASES.items():
        for rung in ["p0056k"] if smoke else config["structural_rungs"]:
            for arm in ("baseline", base):
                register(arm, objective, rung)
            if objective == "ar":
                register("local_biophysics", objective, rung)
        register("random", objective, "p0056k", seed=73)
    if not smoke:
        register("baseline", "mlm_15", "p01p07m")
        for rung in config["natural_rungs"]:
            for seed in config["seeds"]:
                register("baseline", "ar", rung, "natural", seed)
    return specs, models


def rank_units(models, specs, parts, limit, smoke, unigram):
    stats, attributions, groups, controls = {}, {}, defaultdict(list), []
    for key, (model, tau) in models.items():
        spec = specs[key]
        panel, arm, obj = spec["panel"], spec["arm"], spec["objective"]
        if arm == "random":
            controls.append(
                dict(model=key, unit=dict(kind="neuron", layer=0, index=0, scale=1.0), tier="null")
            )
            for name, (objective, _) in discovery.PLANTED_RULES.items():
                if obj == objective and (not smoke or name in ("composition", "charge_contrast")):
                    controls.append(
                        dict(
                            model=key,
                            unit=dict(kind="neuron", layer=0, index=0, scale=1.0),
                            tier="planted",
                            planted=name,
                        )
                    )
                    if smoke:
                        break
            continue
        roster, relp, measures = study.rank_model(
            model,
            parts[panel][0],
            tau,
            nonlocal_units=panel == "structural"
            and arm == "baseline"
            and spec["rung"] in ("p0163k", "p0646k", "p01p07m"),
        )
        attributions[key], stats[key] = relp, measures
        if panel == "natural" and spec["seed"] != 0:
            continue
        for unit in roster:
            tier = "residual" if arm in study.BASES.values() else "canonical"
            for reason in ("downstream_gain", "closed_gate", "nonlocal", "gain"):
                if reason in unit["reasons"] and panel == "structural" and tier != "residual":
                    tier = reason
                    break
            groups[tier, panel, obj].append(dict(model=key, unit=unit, tier=tier))

    def compare(keys):
        panel = specs[keys[0]]["panel"]
        return bb.match_seeds_hungarian(
            {k: models[k][0] for k in keys},
            study.sample(parts[panel][0], 16),
            null_draws=4 if smoke else 999,
            bit_masses=attributions,
            sequence_null=True,
        )

    # The unigram prior sees no context. Disjoint masking scores each residue once.
    unigram_loss = evaluate_frozen_base_prior(unigram, parts["structural"][0])
    absorption = {}
    for key, spec in specs.items():
        if spec["arm"] not in study.BASES.values():
            continue
        obj, rung = spec["objective"], spec["rung"]
        raw = f"structural_baseline_{obj}_{rung}_0"
        base, full = attributions[raw], attributions[key]
        matched = compare([raw, key])[key]["neuron"][-1]
        keep = matched["matched"].cpu().numpy()
        before = stats[raw]["dL_total"][keep].abs().sum()
        after = stats[key]["dL_total"][matched["indices"][keep]].abs().sum()

        def absorption_ratio(gain, reference):
            return 1 - gain / reference if abs(reference) > 1e-12 else None

        row = dict(
            kappa_abs=absorption_ratio(full["total_bit_gain"], base["total_bit_gain"]),
            matched_ablation_mass_drop=float(before - after),
            matched_fraction=matched["matched_fraction"],
            kappa_vs_local=None,
            kappa_mlm=None,
            kappa_vs_unigram_mlm=None,
        )
        if obj == "ar":
            local = attributions[f"structural_local_biophysics_{obj}_{rung}_0"]
            row["kappa_vs_local"] = absorption_ratio(
                local["L_cal"] - full["L_cal"], local["L_base"] - full["L_base"]
            )
        else:
            row["kappa_mlm"] = absorption_ratio(full["total_bit_gain"], unigram_loss - base["L_cal"])
            row["kappa_vs_unigram_mlm"] = absorption_ratio(
                base["L_cal"] - full["L_cal"], unigram_loss - full["L_base"]
            )
        absorption[key] = row
    matches = {}
    for record in groups.get(("canonical", "natural", "ar"), []):
        key, unit = record["model"], record["unit"]
        if key not in matches:
            matches[key] = compare([key[:-1] + str(i) for i in range(3)])
        replicas = []
        for other, mapping in matches[key].items():
            i, j = unit["layer"], unit["index"]
            matched = mapping[unit["kind"]][i]
            if matched["matched"][j]:
                index = int(matched["indices"][j])
                replica = dict(kind=unit["kind"], layer=i, index=index)
                if unit["kind"] == "neuron":
                    replica["scale"] = float(stats[other]["up_scale"][i, index])
                replicas.append(dict(model=other, unit=replica))
        record["replicas"] = replicas

    for key, group in groups.items():
        group[:] = sorted(
            (r for r in group if len(r.get("replicas", [0, 1])) == 2), key=lambda r: -r["unit"]["leverage"]
        )
    # Round-robin across tier, panel and objective keeps the smaller tiers represented.
    chosen = []
    while any(groups.values()) and len(chosen) < limit:
        for group in groups.values():
            if group and len(chosen) < limit:
                chosen.append(group.pop(0))
    return chosen + controls, absorption


def export_unit(record, models, specs, parts, priors, work):
    key, unit = record["model"], record["unit"]
    model, tau = models[key]
    spec = specs[key]
    objective = spec["objective"]
    dossier, fit, val, select = parts[spec["panel"]]
    prior = priors[study.BASES[objective]]
    identifier = f"{key}_{unit['kind']}_{unit['layer']}_{unit['index']}"
    if "planted" in record:
        identifier += "_" + record["planted"]
    directory = work / "bundles" / identifier
    directory.mkdir(parents=True, exist_ok=True)

    def orient(m, u):
        if u["kind"] == "head":
            u["axis"], u["attention"] = study.head_axis(m, dossier, u["layer"], u["index"])

    orient(model, unit)

    def bundle(split, **kwargs):
        return study.calibration_bundle(
            model, split, unit, prior, tau, planted=record.get("planted"), **kwargs
        )

    summary = bundle(dossier)
    description = dict(
        layer=unit["layer"],
        index=unit["index"],
        unit_kind_id=int(unit["kind"] == "head"),
        n_layers=len(model.layers),
        d_model=model.config.d_model,
    )
    data = discovery.build_circuit_dossier(
        summary,
        objective=objective,
        unit=description,
        effects=unit.get("effects"),
        j_lens=unit.get("j_lens"),
        attention=unit.get("attention"),
    )
    dossier_path = directory / "dossier.json"
    dossier_path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))
    seal(dossier_path)
    hashes = {"dossier": sha256_file(dossier_path)}
    grid = summary["y"].mean() + np.array([-4.0, -1.0, 0.0, 1.0, 4.0]) * max(summary["y"].std(), 1e-8)
    for label, split in (("fit", fit), ("val", val), ("select", select)):
        hashes[label] = study.save_bundle(
            directory / (label + ".npz"), bundle(split, grid=grid, edits=label != "fit")
        )
    for replica in record.get("replicas", []):
        other = models[replica["model"]][0]
        orient(other, replica["unit"])
    return dict(
        record,
        circuit_id=identifier,
        objective=objective,
        bundles=hashes,
        checkpoint_sha256=spec.get("checkpoint_sha256"),
        prior_digest=spec.get("prior_digest"),
        target_splits=["F"] if spec["panel"] == "natural" else ["F_struct", "F_denovo"],
    )


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=study.CONFIG)
    training = parser.add_mutually_exclusive_group()
    training.add_argument("--skip-training", action="store_true")
    training.add_argument(
        "--train-filter", metavar="OBJECTIVE:RUNG",
        help="Train only this saturated residual and exit. Run one worker per GPU, then use --skip-training.",
    )
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--max-units", type=int, default=54)
    parser.add_argument("--calibration-sequences", type=int, default=128)
    args = parser.parse_args()
    work, smoke = args.work_dir, args.smoke_cpu
    if not smoke and not torch.cuda.is_available():
        parser.error("Full preparation requires a GPU")
    if smoke:
        torch.set_num_threads(1)
    work.mkdir(parents=True, exist_ok=True)
    device = "cpu" if smoke else "cuda"
    config = json.loads(args.config.read_text())
    if args.train_filter:
        objective, _, rung = args.train_filter.partition(":")
        if objective not in study.BASES or rung not in (["p0056k"] if smoke else config["structural_rungs"]):
            parser.error("Expected a structural objective:rung for --train-filter")
    train = study.train_panel(config, "structural", smoke)
    if args.train_filter:
        name = study.BASES[objective]
        prior, _ = prepare_prior(train, name, work, device, study.digest_split(train))
        model_roster(config, work, train, {name: prior}, device, smoke, False, (objective, rung))
        return
    controls = discovery.run_upgraded_sanity_controls()
    priors, hashes, archives = prepare_bases(train, config, work, device, smoke)
    specs, models = model_roster(config, work, train, priors, device, smoke, args.skip_training)
    parts, partitions = {}, {}
    for panel in ["structural"] if smoke else ["structural", "natural"]:
        full = train if panel == "structural" else study.train_panel(config, panel, smoke)
        splits = discovery.partition_train_clusters(full)
        partitions[panel] = [study.digest_split(s) for s in splits]
        parts[panel] = [
            study.sample(s, 16 if smoke else 2048 if i == 0 else args.calibration_sequences)
            for i, s in enumerate(splits)
        ]
    if not smoke:
        for seed in (1, 2):
            replica_train = study.train_panel(config, "natural", False, seed)
            partitions[f"natural_{seed}"] = [
                study.digest_split(s) for s in discovery.partition_train_clusters(replica_train)
            ]
    roster, absorption = rank_units(models, specs, parts, 4 if smoke else args.max_units, smoke, priors["unigram"])
    records = [export_unit(row, models, specs, parts, priors, work) for row in roster]
    write_json_with_sha256(work / "absorption.json", absorption)
    write_json_with_sha256(
        work / "preparation.json",
        dict(
            smoke=smoke,
            controls=controls,
            config_sha256=sha256_file(args.config),
            dsl_schema_sha256=dsl_schema_sha256(),
            partitions=partitions,
            priors=hashes,
            archives=archives,
            models=specs,
            units=records,
            calibration_sequences=args.calibration_sequences,
        ),
    )


if __name__ == "__main__":
    main()
