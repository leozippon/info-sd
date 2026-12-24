"""Verify the precommitment, freeze train-only compiler fits, then test the held-out endpoints."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from infosd.capacity_scaling.data import load_archive
from infosd.capacity_scaling.staging import seal
from infosd.core.amino_acids import AA20
from infosd.core.io import sha256_file, write_json_with_sha256
from infosd.mechanistic_physics import automated_circuit_pipeline as pipeline
from infosd.mechanistic_physics import backbone_dissection as bb
from infosd.mechanistic_physics import symbolic_distillation as sd
from infosd.mechanistic_physics import circuit_study as study
from infosd.mechanistic_physics import circuit_statistics as stats
from infosd.mechanistic_physics import circuit_intervention as intervention
from infosd.mechanistic_physics import circuit_dsl as dsl
from infosd.mechanistic_physics._benchmark import component_summary, score_panel
from infosd.mechanistic_physics._circuit_refinement import event_rule


def compile_extensions(manifest, work, priors, train, splits, device):
    """Freeze every eligible single and portfolio before computing any held-out p-value."""
    extensions, digests, failures = {}, {}, {}
    options = dict(device=device, train_sha256=study.digest_split(train))
    for obj, name in study.BASES.items():
        base = priors[name]
        records = [
            r
            for r in manifest["roster"]
            if r["eligible"]
            and r["objective"] == obj
            and (r["tier"] not in ("planted", "null") or manifest["smoke"] and r["tier"] == "planted")
        ]
        arms, failures[obj] = {}, {}
        for record in records:
            label = record["circuit_id"]
            try:
                arms[label] = sd.fit_compiled_circuit_prior(base, [record], train, **options)
            except sd.CircuitFitError as exc:
                failures[obj][label] = dict(status="failed", reason=str(exc))
        try:
            portfolio = sd.select_and_fit_compiled_circuit_portfolio(
                base,
                [r for r in records if r["circuit_id"] in arms],
                splits[1],
                splits[3],
                train,
                max_circuits=manifest["statistical_test_spec"]["max_circuits"],
                **options,
            )
            if portfolio is not None:
                arms["portfolio"] = portfolio
        except sd.CircuitFitError as exc:
            failures[obj]["portfolio"] = dict(status="failed", reason=str(exc))
        extensions[obj], digests[obj] = {}, {}
        for label, prior in arms.items():
            path = work / "compiled" / obj / (label + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = sd.save_symbolic_prior(path, prior)
            extensions[obj][label] = sd.load_symbolic_prior(path, digest).to(device)
            digests[obj][label] = digest
    return extensions, digests, failures


def heldout(config, manifest, work):
    if manifest["smoke"]:
        split = study.toy_split(311, 32)
        denovo = study.toy_split(312, 12)
        denovo.component_ids = np.arange(12) // 3
        panel = work / "mock_panel.json.gz"
        domains = [
            dict(
                wt_name=f"toy_{i}",
                wildtype="".join(AA20[a] for a in seq),
                stratum="de_novo_design",
                variants=[
                    [j, AA20[a], alt, float(j + k)]
                    for j, a in enumerate(seq[:3])
                    for k, alt in enumerate("HKM")
                ],
            )
            for i, seq in enumerate(bb._sequences(denovo))
        ]
        with gzip.open(panel, "wt") as stream:
            json.dump(dict(domains=domains), stream)
        return dict(F_struct=split, F_denovo=denovo), panel
    files = study.evaluation_files(config)
    if set(files) != set(manifest["archives"]):
        raise ValueError("Evaluation panel mismatch")
    for key, path in files.items():
        if sha256_file(path) != manifest["archives"][key]:
            raise ValueError(f"Archive checksum mismatch for {key}")
    panels = {
        key: study.join([load_archive(files[f"{key}_{fold}"]) for fold in range(3)])
        for key in ("F_struct", "F_denovo", "natural_0", "natural_1", "natural_2")
    }
    return panels, files["megascale"]


def component_metadata(split):
    labels = split.component_ids
    if labels is None:
        return {}
    return {
        "".join(AA20[a] for a in seq): str(label)
        for seq, label in zip(bb._sequences(split), labels, strict=True)
    }


def replica_link(record, model, unit, split, prior):
    """Keep the AST, training standardization and knot fixed. Fit just the output slope and intercept."""
    link = dsl.CalibratedLink.from_dict(record["frozen_link_params"])
    basis = replace(link, a=1.0, b=0.0)
    predict = intervention.predictor(dict(record, frozen_link_params=basis.to_dict()), prior)
    zs, ys = [], []
    for ids, mask, _, _ in intervention.scored_batches(model, split):
        trace = bb.instrumented_forward(model, ids, fp64_rms=True)
        zs.append(predict(ids, mask)[mask].cpu().numpy())
        ys.append(intervention.unit_values(trace, unit)[0][mask].cpu().numpy())
    z, y = np.concatenate(zs), np.concatenate(ys)
    a, b = dsl._fit_line(z, y)
    center, threshold, sparse = event_rule(y, record["unit_regime"] == "sparse")
    return dict(
        record,
        unit=unit,
        ablation_mean_hex=float(y.mean()).hex(),
        sigma_y_hex=float(y.std()).hex(),
        event_center_hex=center.hex(),
        event_threshold_hex=threshold.hex(),
        unit_regime="sparse" if sparse else "dense",
        frozen_link_params=replace(link, a=a, b=b).to_dict(),
    )


def test_unit(record, model_pair, split, prior, draws, max_edit_sites=intervention.DEFAULT_MAX_EDIT_SITES):
    model, tau = model_pair
    if split.component_ids is not None:
        split = replace(split, cluster_ids=split.component_ids)
    measurement = intervention.bidirectional_unit_measurement(
        model, split, record, temperature=tau, observable_prior=prior, max_edit_sites=max_edit_sites
    )
    options = dict(
        edit_predictions=record["edit_predictions"],
        sigma_y=float.fromhex(record["sigma_y_hex"]),
        event_center=float.fromhex(record["event_center_hex"]),
        draws=draws,
    )
    if record["unit_regime"] == "sparse":
        options["event_threshold"] = float.fromhex(record["event_threshold_hex"])
    result = stats.adjudicate_committed_circuit(measurement, **options)
    if split.component_ids is not None:
        # In addition to the cluster bootstrap, test the paired linear fidelity margin.
        contrast = 0.5 * (measurement["abl_mean"] - measurement["clean"]) - (
            measurement["repl"] - measurement["clean"]
        )
        result["component_sensitivity"] = component_summary(contrast, measurement["cluster_ids"])
    return result


def unit_megascale(record, pair, prior, mega, metadata, draws, clean_cache=None):
    model, tau = pair
    predict = intervention.predictor(record, prior)
    mlm = record["objective"] == "mlm_15"

    def score(ids, arm):
        trace = bb.instrumented_forward(model, ids, fp64_rms=True)
        if arm != "clean":
            mask = (ids == 21) if mlm else (ids != 20)
            replacement = (
                predict(ids, mask) if arm == "replacement" else float.fromhex(record["ablation_mean_hex"])
            )
            trace = intervention.intervene(model, ids, trace, record["unit"], mask, replacement)
        return trace.base_offset + trace.logits_nn / tau

    scorers = {arm: (lambda ids, key=arm: score(ids, key)) for arm in ("clean", "abl_mean", "replacement")}
    result = score_panel(
        mega,
        bb._device(model),
        scorers,
        mlm=mlm,
        strata=("de_novo_design",),
        clean_cache=clean_cache,
        component_sensitivity=False,
        bootstrap_draws=0,
        return_per_domain=True,
        domain_metadata=metadata,
        batch_tokens=4096,
    )["de_novo_design"]
    for name in ("abl_mean", "replacement"):
        arm = result["interventions"][name]
        paired = [r for r in arm["per_domain"] if r["delta_rho"] is not None]
        delta = [r["delta_rho"] for r in paired]
        labels = [r["component_id"] for r in paired]
        sensitivity = component_summary(delta, labels, two_sided=True) if None not in labels else None
        yield dict(
            name=record["circuit_id"],
            arm=name,
            delta_rho=arm["delta_rho"],
            component_sensitivity=sensitivity,
            p=stats.paired_cluster_sign_flip(delta, draws=draws, two_sided=True) if delta else 1.0,
        )


def mechanism_endpoints(
    manifest, models, panels, priors, replica_records, draws, mega, metadata, work, manifest_sha256
):
    spec = manifest["statistical_test_spec"]
    limit = spec["max_edit_sites"]
    clean_scores = defaultdict(dict)
    cache_dir = work / "adjudication_cache" / manifest_sha256

    def measure(record):
        key, unit = record["circuit_id"], record["unit"]
        secondary = defaultdict(list)
        row = dict(
            circuit_id=key,
            eligible=record["eligible"],
            tier=record["tier"],
            predicate_src=record.get("predicate_src"),
            p_mech=1.0,
        )
        if not record["eligible"]:
            return row, secondary
        pair = models[record["model"]]
        model, tau = pair
        prior = priors[study.BASES[record["objective"]]]
        natural = manifest["models"][record["model"]]["panel"] == "natural"
        split = panels["natural_0" if natural else "F_struct"]
        row.update(test_unit(record, pair, split, prior, draws, limit))
        cache = clean_scores[record["model"], record["objective"]]
        secondary["megascale"].extend(unit_megascale(record, pair, prior, mega, metadata, draws, cache))
        if natural:
            replicas = []
            for seed in (1, 2):
                match = replica_records.get((key, seed))
                if match:
                    other, frozen = match
                    replicas.append(
                        test_unit(frozen, models[other], panels[f"natural_{seed}"], prior, draws, limit)
                    )
                else:
                    replicas.append(dict(p_mech=1.0))
            replication = stats.partial_conjunction_pvalue([row["p_mech"], *(r["p_mech"] for r in replicas)])
            row.update(replicas=replicas, p_replication=replication, p_mech=max(row["p_mech"], replication))
            row["replicated_seeds"] = [
                seed for seed, result in enumerate(replicas, 1) if result["p_mech"] <= spec["mechanism_alpha"]
            ]
            secondary["replication"].append(dict(name=key, p=replication))
        else:
            transfer = test_unit(record, pair, panels["F_denovo"], prior, draws, limit)
            secondary["transfer"].append(dict(name=key, p=transfer["p_mech"], **transfer))
        if record["tier"] == "closed_gate":
            m = intervention.bidirectional_unit_measurement(
                model,
                split,
                record,
                temperature=tau,
                observable_prior=prior,
                quadrant_only=True,
                max_edit_sites=limit,
            )
            _, group = np.unique(m["cluster_ids"], return_inverse=True)
            for arm in ("abl_zero", "repl"):
                delta = m[arm] - m["clean"]
                p = stats.paired_cluster_sign_flip(
                    np.bincount(group, weights=delta), two_sided=True, draws=draws
                )
                secondary["intervention"].append(dict(name=key, arm=arm, p=p, delta_L=float(delta.mean())))
        if record["tier"] in ("gain", "downstream_gain"):
            effect = gain_intervention(model, tau, split, unit, draws)
            secondary["intervention"].append(dict(name=key, **effect))
        return row, secondary

    rows, secondary = [], defaultdict(list)
    for record in manifest["roster"]:
        if record["tier"] in ("planted", "null"):
            continue
        key = record["circuit_id"]
        path = cache_dir / (key + ".json")
        if path.with_suffix(".json.sha256").exists():
            saved = study.read_receipt(path)
            row, families = saved["row"], saved["secondary"]
            if saved["manifest_sha256"] != manifest_sha256 or row["circuit_id"] != key:
                raise ValueError("Mismatched unit checkpoint")
        else:
            row, families = measure(record)
            write_json_with_sha256(path, dict(manifest_sha256=manifest_sha256, row=row, secondary=families))
        rows.append(row)
        for family, values in families.items():
            secondary[family].extend(values)
    # Apply family corrections only after replaying the complete roster.
    for row, p in zip(rows, stats.holm_bonferroni([r["p_mech"] for r in rows]), strict=True):
        row.update(p_holm=float(p), validated=bool(p <= manifest["statistical_test_spec"]["mechanism_alpha"]))
    return rows, secondary


def gain_intervention(model, tau, split, unit, draws):
    groups, delta = [], []
    for ids, mask, y, clusters in intervention.scored_batches(model, split):
        clean = bb.instrumented_forward(model, ids, fp64_rms=True)
        losses = []
        for frozen in (None, clean):
            c = bb.instrumented_forward(
                model, ids, fp64_rms=True, frozen_rms=frozen, neuron_ablate={unit["layer"]: [unit["index"]]}
            )
            losses.append(bb._loss(c.base_offset[mask] + c.logits_nn[mask] / tau, y))
        delta.append((losses[0] - losses[1]).cpu().numpy())
        groups.append(clusters)
    _, group = np.unique(np.concatenate(groups), return_inverse=True)
    values = np.concatenate(delta)
    return dict(
        dL_downstream_rms_mediated=float(values.mean()),
        p=stats.paired_cluster_sign_flip(np.bincount(group, weights=values), two_sided=True, draws=draws),
    )


def compiler_endpoints(extensions, priors, panels, mega, metadata, train, device, draws, secondary):
    reports, primary = {}, []
    for obj, arms in extensions.items():
        base = priors[study.BASES[obj]]
        results = {label: dict(n_free_params=prior.meta["n_free_params"]) for label, prior in arms.items()}
        for name in ("F_struct", "F_denovo"):
            split = panels[name]
            groups = split.cluster_ids if split.component_ids is None else split.component_ids
            ids = np.repeat(groups, split.lengths.cpu().numpy())
            baseline = sd.evaluate_symbolic_prior_sites(base, split, device=device)
            for label, prior in arms.items():
                gain = baseline - sd.evaluate_symbolic_prior_sites(prior, split, device=device)
                row = stats.compiler_test(gain, ids, train.total_tokens, len(prior.records), draws=draws)
                if split.component_ids is not None:
                    row["component_sensitivity"] = component_summary(gain - row["bic_margin"], ids)
                results[label][name] = row
                if name == "F_denovo":
                    secondary["transfer"].append(dict(name=label + "_" + obj, p=row["p_bic"]))
        if arms:
            panel = score_panel(
                mega,
                device,
                dict(clean=base, **arms),
                mlm=obj == "mlm_15",
                strata=("de_novo_design",),
                return_per_domain=True,
                domain_metadata=metadata,
                batch_tokens=4096,
            )["de_novo_design"]
            for label in arms:
                result = panel["interventions"][label]
                delta = [d["delta_rho"] for d in result["per_domain"] if d["delta_rho"] is not None]
                p = stats.paired_cluster_sign_flip(delta, draws=draws) if delta else 1.0
                results[label]["megascale"] = dict(
                    delta_rho=result["delta_rho"], p=p, component_sensitivity=result["component_sensitivity"]
                )
                secondary["megascale"].append(dict(name=label + "_" + obj, p=p))
        reports[obj] = results
        primary.append(
            dict(objective=obj, p=results.get("portfolio", {}).get("F_struct", {}).get("p_bic", 1.0))
        )
    for row, p in zip(primary, stats.holm_bonferroni([r["p"] for r in primary]), strict=True):
        row.update(p_holm=float(p), validated=bool(p <= 0.01))
    return dict(arms=reports, primary=primary)


def adjudicate(args):
    manifest = pipeline.verify_precommitment_manifest(args.manifest, args.manifest_sha256)
    work, smoke = args.work_dir, args.smoke_cpu
    out = args.output_dir or (work if smoke else study.RESULTS)
    if manifest["smoke"] != smoke or manifest["config_sha256"] != sha256_file(args.config):
        raise ValueError("Incompatible study configuration")
    if manifest["dsl_schema_sha256"] != dsl.dsl_schema_sha256():
        raise ValueError("DSL schema mismatch")
    if sha256_file(work / "preparation.json") != manifest["preparation_sha256"]:
        raise ValueError("Preparation checksum mismatch")
    receipt = out / "circuit_adjudication.json"
    commitment = out / "compiler_commitment.json"
    frozen = study.read_receipt(commitment) if commitment.exists() else None
    if frozen and frozen["manifest_sha256"] != args.manifest_sha256:
        raise ValueError("Conflicting compiler commitment")
    if receipt.exists():
        if study.read_receipt(receipt)["manifest_sha256"] != args.manifest_sha256:
            raise ValueError("Conflicting receipt")
        if not frozen or not study.valid_receipt(out / "circuit_adjudication.csv"):
            raise ValueError("Incomplete adjudication receipts")
        return
    if smoke:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("Full adjudication requires a GPU")
    device = "cpu" if smoke else "cuda"
    config = json.loads(args.config.read_text())
    if not smoke and manifest["refinement_controls"]["planted_recovery"] < 0.8:
        raise ValueError("Blind relay recovery below 80 percent. Held-out archives remain closed.")
    spec = manifest["statistical_test_spec"]
    draws = spec["draws"]
    if type(spec["max_edit_sites"]) is not int or spec["max_edit_sites"] <= 0:
        raise ValueError("Invalid edit site limit")
    keys = [record["circuit_id"] for record in manifest["roster"]]
    if len(set(keys)) != len(keys) or any(not k or k == "portfolio" or Path(k).name != k for k in keys):
        raise ValueError("Invalid or duplicate circuit identifier")
    if not smoke and draws + 1 < 10 * len(manifest["roster"]) / spec["mechanism_alpha"]:
        raise ValueError("Insufficient resampling resolution")
    train = study.train_panel(config, "structural", smoke)
    priors = study.load_priors(work, train, manifest["priors"], device)
    models = {
        key: study.load_model(config, work, options, priors, device)
        for key, options in manifest["models"].items()
    }
    partitions = {}
    for panel, digests in manifest["partitions"].items():
        seed = int(panel.split("_")[-1]) if panel.startswith("natural_") else 0
        data = train if panel == "structural" else study.train_panel(config, panel, smoke, seed)
        partitions[panel] = pipeline.partition_train_clusters(data)
        if [study.digest_split(s) for s in partitions[panel]] != digests:
            raise ValueError("Training partition mismatch")
    replicas = {}
    for record in manifest["roster"]:
        if not record["eligible"]:
            continue
        base = priors[study.BASES[record["objective"]]]
        intervention.predictor(record, base)
        if frozen is None:
            for match in record.get("replicas", []):
                key = match["model"]
                seed = manifest["models"][key]["seed"]
                transfer = replica_link(
                    record, models[key][0], match["unit"], partitions[f"natural_{seed}"][1], base
                )
                replicas[record["circuit_id"], seed] = key, transfer
    if frozen is None:
        extensions, digests, failures = compile_extensions(
            manifest, work, priors, train, partitions["structural"], device
        )
        write_json_with_sha256(
            commitment,
            dict(
                manifest_sha256=args.manifest_sha256,
                priors=digests,
                failures=failures,
                replicas=[dict(key=key, record=r, seed=seed) for (_, seed), (key, r) in replicas.items()],
            ),
        )
    else:
        failures = frozen["failures"]
        extensions = {
            obj: {
                label: sd.load_symbolic_prior(work / "compiled" / obj / (label + ".npz"), digest).to(device)
                for label, digest in arms.items()
            }
            for obj, arms in frozen["priors"].items()
        }
        for row in frozen["replicas"]:
            replicas[row["record"]["circuit_id"], row["seed"]] = row["key"], row["record"]
    panels, mega = heldout(config, manifest, work)
    metadata = component_metadata(panels["F_denovo"])
    rows, secondary = mechanism_endpoints(
        manifest, models, panels, priors, replicas, draws, mega, metadata, work, args.manifest_sha256
    )
    compiler = compiler_endpoints(extensions, priors, panels, mega, metadata, train, device, draws, secondary)
    for obj, failed in failures.items():
        compiler["arms"][obj].update(failed)
    if not smoke:
        from infosd.mechanistic_physics.circuit_transition import scale_transition

        for obj in study.BASES:
            scale = {
                s["rung"]: models[k]
                for k, s in manifest["models"].items()
                if s["panel"] == "structural"
                and s["arm"] == "baseline"
                and s["objective"] == obj
                and s["rung"] != "p0056k"
            }
            secondary["intervention"].extend(scale_transition(scale, mega, metadata, draws=draws))
    for family in secondary.values():
        p = [r["p"] for r in family]
        for row, bh, by in zip(
            family, stats.benjamini_hochberg(p), stats.benjamini_yekutieli(p), strict=True
        ):
            row.update(q_bh=float(bh), q_by=float(by), discovery=bool(bh <= spec["secondary_fdr"]))
    controls = [
        dict(circuit_id=r["circuit_id"], tier=r["tier"], eligible=r["eligible"])
        for r in manifest["roster"]
        if r["tier"] in ("planted", "null")
    ]
    table = out / "circuit_adjudication.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["circuit_id", "eligible", "skill", "fidelity_mean", "p_mech", "p_holm", "validated"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    seal(table)
    write_json_with_sha256(
        receipt,
        dict(
            smoke=smoke,
            manifest_sha256=args.manifest_sha256,
            circuits=rows,
            secondary=secondary,
            compiler=compiler,
            controls=controls,
            null_false_accept_rate=manifest["refinement_controls"]["null_false_accept_rate"],
            f_selected_models=[k for k, m in manifest["models"].items() if m.get("selection_tier") == "F"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=study.CONFIG)
    parser.add_argument("--smoke-cpu", action="store_true")
    adjudicate(parser.parse_args())


if __name__ == "__main__":
    main()
