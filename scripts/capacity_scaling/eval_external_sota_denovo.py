"""Evaluate local ESM checkpoints on the sequence-only MegaScale and ProteinGym panels."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.denovo_showdown import (
    _audit_digest, external_sota_summaries, load_showdown_audit, load_showdown_sidecar, save_showdown_sidecar,
    score_external_masked_lm, summarize_external_sota_payload,
)
from src.infosd.capacity_scaling.study import DENOVO_SHOWDOWN_CONFIG, load_config, read_sealed_json
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256


class _SequenceESMC(torch.nn.Module):
    """Expose the EvolutionaryScale sequence head through the masked LM interface."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *, input_ids, attention_mask):
        # The scorer never pads within a batch.
        return SimpleNamespace(logits=self.model(sequence_tokens=input_ids).sequence_logits)


def load_model(spec, device):
    family, path = spec["family"], Path(spec["path"])
    if family == "esmc" and not (path / "config.json").is_file():
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from src.infosd.open_model_audit.evaluators import (
            _infer_esmc_dims, _load_raw_state_dict_from_dir, _normalize_esmc_sdk_keys,
        )

        state = (torch.load(path, map_location="cpu", weights_only=True) if path.is_file()
                 else _load_raw_state_dict_from_dir(path))
        state = _normalize_esmc_sdk_keys(state)
        width, heads, layers, _ = _infer_esmc_dims(state)
        tokenizer = get_esmc_model_tokenizers()
        model = ESMC(d_model=width, n_heads=heads, n_layers=layers, tokenizer=tokenizer, use_flash_attn=False)
        model.load_state_dict(state)
        return _SequenceESMC(model).to(device).eval(), tokenizer

    from transformers import AutoTokenizer

    if family == "esm2":
        from transformers import EsmForMaskedLM as MaskedLM
    elif family == "esmc":
        from transformers import EsmcForMaskedLM as MaskedLM
    else:
        raise ValueError(f"Unknown external model family: {family}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = MaskedLM.from_pretrained(path, local_files_only=True)
    return model.to(device).eval(), tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DENOVO_SHOWDOWN_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--megascale", type=Path)
    parser.add_argument("--proteingym", type=Path)
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.study)
    root = args.output_dir or Path(config["output_root"])
    output = root / "external_sota"
    models = config["external_sota_models"]
    names = args.models or list(models)
    if unknown := set(names) - models.keys():
        parser.error(f"Unknown models: {sorted(unknown)}")
    audit = load_showdown_audit(config, root, args.audit)
    expected_audit = _audit_digest(audit)
    for name in names:
        sidecar = output / f"{name}.benchmarks.npz"
        summary = output / f"{name}.json"
        if not args.force and valid_receipt(sidecar):
            if valid_receipt(summary) and read_sealed_json(summary).get("audit_sha256") == expected_audit:
                continue
            result = summarize_external_sota_payload(load_showdown_sidecar(sidecar), audit=audit)
            write_json_with_sha256(summary, result)
            continue
        spec = models[name]
        model, tokenizer = load_model(spec, args.device)
        payload = score_external_masked_lm(
            model, tokenizer, args.megascale or config["megascale_path"], args.proteingym or config["proteingym_path"],
            model_name=name, family=spec["family"], batch_tokens=args.batch_tokens,
        )
        del model
        result = summarize_external_sota_payload(payload, audit=audit)
        save_showdown_sidecar(sidecar, payload)
        write_json_with_sha256(summary, result)
    write_json_with_sha256(output / "summary.json", external_sota_summaries(root))


if __name__ == "__main__":
    main()
