"""Quarantined proposals and independent held-out circuit tests."""

import ast
import hashlib
from http.client import HTTPException
import json
import operator
import os
import re
import time
from pathlib import Path
from threading import Lock, local
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from scipy.special import expit
import torch

from ..capacity_scaling.backbones import build_backbone
from ..capacity_scaling.explicit_priors import AA_PHYSICOCHEMICAL_5D
from .backbone_dissection import _encode, _sequences, _loss, _permutation, _synthetic, instrumented_forward

from ._circuit_controls import (
    PLANTED_RULES as PLANTED_RULES,
    planted_values as planted_values,
    run_upgraded_sanity_controls as run_upgraded_sanity_controls,
)
from ._circuit_refinement import (
    EDIT_NAMES as EDIT_NAMES,
    QuarantinedDossier as QuarantinedDossier,
    RoundFeedback as RoundFeedback,
    build_circuit_dossier as build_circuit_dossier,
    build_round_feedback as build_round_feedback,
    evaluate_candidate_on_calibration as evaluate_candidate_on_calibration,
    extract_json_payload as extract_json_payload,
    partition_train_clusters as partition_train_clusters,
    run_three_round_refinement as run_three_round_refinement,
    seal_precommitment_manifest as seal_precommitment_manifest,
    verify_precommitment_manifest as verify_precommitment_manifest,
)
from .circuit_intervention import (
    counterfactual_edits as counterfactual_edits,
    bidirectional_unit_measurement as bidirectional_unit_measurement,
    holm_bonferroni as holm_bonferroni,
    benjamini_hochberg as benjamini_hochberg,
    benjamini_yekutieli as benjamini_yekutieli,
    cluster_bootstrap_pvalue as cluster_bootstrap_pvalue,
    paired_cluster_sign_flip as paired_cluster_sign_flip,
    tost_equivalence as tost_equivalence,
    partial_conjunction_pvalue as partial_conjunction_pvalue,
    adjudicate_committed_circuit as adjudicate_committed_circuit,
)

PREFERRED_MODELS = (
    "gpt-6.3-astra",
    "gemini-4-carbon",
    "claude-fable-5-2",
    "claude-opus-5-6",
    "DeepSeek-V4-Pro-0813",
    "gemini-4-neon",
)
_KEYS = ("LIGHTING_API_KEY", "LIGHTING_API_KEY_ALT")


def load_dotenv_defaults(path=None):
    """Opt-in literal assignments only. Never expand shell expressions or replace existing values."""
    path = Path(".env" if path is None else path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
            continue
        if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _require(*names):
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise EnvironmentError("Missing environment variables " + ", ".join(missing))


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Never send authorization to a different origin or allow an HTTPS downgrade."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if (
            code not in (301, 302, 303, 307, 308)
            or new.scheme != "https"
            or not new.hostname
            or new.username is not None
        ):
            return None
        same = (old.scheme, old.hostname, old.port or 443) == (new.scheme, new.hostname, new.port or 443)
        preserve = code in (307, 308)
        data = req.data if preserve else None
        copied = {
            k: v
            for k, v in req.header_items()
            if k.lower() not in ("host", "content-length")
            and (preserve or k.lower() != "content-type")
            and (same or k.lower() not in ("authorization", "x-api-key", "cookie"))
        }
        # A POST body can itself contain a private prompt. Do not replay it across origins.
        if not same and data is not None:
            return None
        return Request(newurl, data=data, headers=copied, method=req.get_method() if preserve else "GET")


def _request(url, headers, payload=None, *, timeout=180):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; InfoSD-CircuitDiscovery/1.0)",
            "Accept": "application/json",
            **headers,
        },
    )
    with build_opener(_SafeRedirectHandler()).open(req, timeout=timeout) as response:
        data = response.read(4_000_001)
    if len(data) > 4_000_000:
        raise ValueError("Oversized service response")
    for name in (*_KEYS, "TAVILY_API_KEY", "S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"):
        value = os.environ.get(name)
        if value and len(value) >= 6 and value.encode() in data:
            raise ValueError("Unsafe service response")
    return json.loads(data)


_TRANSIENT_ERRORS = (URLError, TimeoutError, OSError, HTTPException, json.JSONDecodeError, UnicodeDecodeError)


def _model_ids(data):
    rows = data.get("data")
    if not isinstance(rows, list):
        return set()
    return {r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"].strip()}


def _completion_text(data):
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("refusal") or choice.get("finish_reason") == "length":
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type", "text") in ("text", "output_text")
            and isinstance(part.get("text"), str)
        )
    return content if isinstance(content, str) and content.strip() else None


class LightingRelayClient:
    def __init__(self, base_url=None, *, backoff=0.25):
        _require(*_KEYS, *(() if base_url else ("LIGHTING_BASE_URL",)))
        self.base = (base_url or os.environ["LIGHTING_BASE_URL"]).rstrip("/").removesuffix("/v1")
        self.backoff = backoff
        self.model = None
        self.fallback_models = []
        self._thread = local()

    @property
    def last_model(self):
        """The relay client is shared across refinement workers."""
        return getattr(self._thread, "last_model", None)

    def _send(self, path, payload=None):
        for attempt, key in enumerate(_KEYS * (2 if payload is None else 1)):
            if attempt:
                time.sleep(self.backoff * 2 ** (attempt - 1))
            headers = {"Authorization": "Bearer " + os.environ[key]}
            while True:
                try:
                    data = _request(self.base + "/v1/" + path, headers, payload)
                except HTTPError as exc:
                    if payload and exc.code in (400, 422) and "temperature" in payload:
                        payload = {k: v for k, v in payload.items() if k != "temperature"}
                        continue
                    if payload and 400 <= exc.code < 500 and exc.code not in (401, 403, 429):
                        return None
                    break
                except _TRANSIENT_ERRORS:
                    break
                if not isinstance(data, dict):
                    break
                if payload is None:
                    if ids := _model_ids(data):
                        return ids
                elif (answer := _completion_text(data)) is not None:
                    model = data.get("model")
                    self._thread.last_model = (
                        model if isinstance(model, str) and model.strip() else payload["model"]
                    )
                    return answer
                break
        if payload is None:
            raise RuntimeError("Relay model probe exhausted")
        return None

    def _discover_models(self):
        ids = self._send("models")
        self.fallback_models = [m for m in PREFERRED_MODELS if m in ids] or sorted(
            ids, key=lambda s: (not re.search(r"reason|think|o[134]|r1|gpt-5", s, re.I), s)
        )
        self.model = self.fallback_models[0]
        return self.model

    def probe_models(self):
        self._discover_models()
        self.chat_completion([dict(role="user", content="Reply with OK.")])
        self.model = self._thread.route
        return self.model

    def chat_completion(self, messages, *, model=None, temperature=0.0, max_tokens=8192):
        self._thread.last_model = None
        first = model or self.model or self._discover_models()
        for candidate in dict.fromkeys([first, *self.fallback_models]):
            payload = dict(model=candidate, temperature=temperature, max_tokens=max_tokens, messages=messages)
            answer = self._send("chat/completions", payload)
            if answer is not None:
                self._thread.route = candidate
                return answer
        raise RuntimeError("Relay retries exhausted")


class TavilyS2LiteratureGrounder:
    def __init__(
        self,
        *,
        tavily_base_url="https://api.tavily.com",
        s2_base_url="https://api.semanticscholar.org",
        s2_min_interval=1.25,
        backoff=1.0,
    ):
        _require("TAVILY_API_KEY", *([] if os.environ.get("S2_API_KEY") else ["SEMANTIC_SCHOLAR_API_KEY"]))
        self.tavily = tavily_base_url.rstrip("/")
        self.s2 = s2_base_url.rstrip("/")
        self.s2_min_interval, self.backoff = s2_min_interval, backoff
        self._next_s2 = 0.0
        self._lock = Lock()

    def _fetch(self, url, headers, payload=None):
        for attempt in range(5):
            if payload is None:
                with self._lock:
                    delay = self._next_s2 - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    self._next_s2 = time.monotonic() + self.s2_min_interval
            try:
                return _request(url, headers, payload)
            except HTTPError as exc:
                if attempt == 4 or (exc.code != 429 and not 500 <= exc.code < 600):
                    raise RuntimeError(f"Literature service HTTP error {exc.code}") from None
                hdr = getattr(exc, "headers", None) or {}
                retry_after = float(hdr.get("Retry-After", 0) or 0)
            except _TRANSIENT_ERRORS:
                if attempt == 4:
                    raise RuntimeError("Literature service retries exhausted") from None
                retry_after = 0.0
            time.sleep(max(self.backoff * 2**attempt, retry_after))

    def search(self, query, *, limit=5):
        web = self._fetch(
            self.tavily + "/search",
            {"Authorization": "Bearer " + os.environ["TAVILY_API_KEY"]},
            dict(query=query, max_results=limit),
        )
        params = urlencode(
            dict(query=query, limit=limit, fields="title,authors,year,url,externalIds,abstract")
        )
        papers = self._fetch(
            self.s2 + "/graph/v1/paper/search?" + params,
            {"x-api-key": os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or os.environ["S2_API_KEY"]},
        )
        return [
            dict(
                source=source,
                title=r["title"],
                url=r.get("url"),
                year=r.get("year"),
                authors=r.get("authors"),
                doi=(r.get("externalIds") or {}).get("DOI"),
                excerpt=(r.get("abstract") or r.get("content") or "")[:1200],
            )
            for source, rows in (("tavily", web["results"]), ("semantic_scholar", papers["data"]))
            for r in rows[:limit]
        ]

    def search_multi(self, queries, limit=5):
        groups = []
        for query in dict.fromkeys(queries):
            for ref in self.search(query, limit=limit):
                keys = {
                    (kind, value)
                    for kind, value in (
                        (
                            "doi",
                            re.sub(
                                r"^(?:https?://(?:dx\.)?doi.org/|doi:\s*)",
                                "",
                                (ref.get("doi") or "").casefold(),
                            ),
                        ),
                        ("title", re.sub(r"[\W_]+", "", ref["title"].casefold())),
                        ("url", (ref.get("url") or "").casefold().rstrip("/")),
                    )
                    if value
                }
                merged = dict(ref)
                for i in reversed(range(len(groups))):
                    previous, record = groups[i]
                    if keys & previous:
                        keys |= previous
                        merged.update({k: v for k, v in record.items() if v and not merged.get(k)})
                        groups.pop(i)
                groups.append((keys, merged))
        return [ref for _, ref in groups]

    @staticmethod
    def classify_circuit_novelty(circuit_summary, citations):
        return classify_circuit_novelty(circuit_summary, citations)


def classify_circuit_novelty(circuit_summary, citations):
    """Keep quantitative evidence with each result. Only motif overlap determines the lexical triage."""
    aliases = {
        "helix": r"helix|helical|hcos|hsin|hmom|hcross|ridge|groove",
        "strand": r"strand|beta.sheet|scos",
        "salt bridge": r"salt[ -]?bridge|ion pair|\bsalt\(",
        "charge": r"charge|electrostatic|dipole|qprod",
        "hydropathy": r"hydro(?:pathy|phobic)?|amphipathi",
        "composition": r"composition|frequenc|frac\(|cnt\(",
        "volume": r"volume|steric|bulkiness|side.chain size",
        "polarity": r"polar(?:ity)?\b",
        "turn": r"\bturns?\b|beta.turn",
        "residue identity": r"\baa\s*\(|(?:amino.acid|residue) (?:identity|specificity|type)",
        "residue group": r"\bgrp\s*\(|(?:amino.acid|residue) (?:group|class)|physicochemical group",
        "residue pair": r"\bpair\s*\(|(?:amino.acid|residue) pair|pairwise|dipeptide",
        "entropy": r"entrop|ent\(|uncertainty|gini|diversity",
        "variance": r"\bwvar\s*\(|variance|variability",
        "masking": r"\bnmask\s*\(|\bmask(?:ed|ing|s)?\b",
        "repeat": r"repeat|\bsame\s*\(|identical residues?",
        "terminal": r"\btermin(?:al|us|i)|[nc]_ramp|cdist|[nc]cap",
        "position": r"\b(?:rel)?pos\b|\bposition",
    }

    def concepts(text):
        return {name for name, pattern in aliases.items() if re.search(pattern, text, re.I)}

    if isinstance(circuit_summary, str):
        circuit_summary = dict(predicate_src=circuit_summary)
    terms = concepts(circuit_summary.get("predicate_src", "") + " " + circuit_summary.get("summary", ""))
    fields = (
        "predicate_src",
        "skill",
        "fidelity_mean",
        "p_holm",
        "compiled_delta_L_F_struct",
        "compiled_delta_rho",
        "replicated_seeds",
    )
    ranked = []
    for ref in citations:
        content = ref["title"] + " " + (ref.get("excerpt") or "")
        overlap = terms & concepts(content)
        direct = bool(
            terms and overlap == terms and re.search(r"protein|peptide|residue|amino acid", content, re.I)
        )
        ranked.append((direct, len(overlap), dict(ref, matched_terms=sorted(overlap))))
    ranked.sort(key=lambda item: item[:2], reverse=True)
    matches = [ref for hit, _, ref in ranked if hit]
    return dict(
        **{key: circuit_summary.get(key) for key in fields},
        category="echoed_canonical" if matches else "candidate_uncatalogued",
        matched_citations=matches,
        closest_citations=[ref for _, _, ref in ranked[:3]],
        novelty_criteria=dict(
            required_concepts=sorted(terms),
            method="All recognized concepts in one protein-related title or excerpt",
        ),
        rationale=(
            "A retrieved reference describes the same set of recognized motifs."
            if matches
            else "No retrieved reference met the motif overlap criterion. This is not evidence of priority."
        ),
    )


_ALLOWED_DOSSIER_KEYS = frozenset(
    {
        "id",
        "head",
        "heads",
        "neuron",
        "neurons",
        "unit",
        "layer",
        "layers",
        "activation",
        "mean",
        "mean_activation",
        "rms_write",
        "prevalence",
        "bits",
        "relp",
        "direct_bits",
        "relp_bits",
        "quadrant",
        "quadrants",
        "double_negative_leak_share",
        "threshold",
        "theta",
        "beta",
        "dark_space_frac",
        "dark_dim",
        "j_share",
        "j_lens",
        "j_control",
        "j_k",
        "composition_correlation",
        "kernel",
        "amp_by_freq",
        "gain_bound",
        "match_excess",
        "copy_diag_excess",
        "ov",
        "ov_singular_values",
        "dft_power",
        "attn_entropy_by_decile",
        "bos_share_by_decile",
        "dL_total",
        "dL_direct",
        "dL_gain",
        "quadrant_dL_total",
        "quadrant_dL_direct",
        "quadrant_dL_gain",
        "head_delta_L",
        "neuron_delta_L",
        "ablations",
        "relabel",
        "bits_copy",
        "bits_class",
        "bits_residue",
        "seed_match",
        "matched_fraction",
        "bit_mass_replication",
        "taylor",
        "harmonics",
    }
)


def build_quarantined_dossier(dossier):
    """Retain allowlisted quantitative mechanistic observations only. Free text and held-out labels are excluded."""

    def clean(value):
        if isinstance(value, dict):
            cleaned = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    continue
                if k not in _ALLOWED_DOSSIER_KEYS:
                    continue
                item = clean(v)
                if item is not None:
                    cleaned[k] = item
            return cleaned
        if isinstance(value, (np.ndarray, torch.Tensor)):
            value = value.tolist()
        if isinstance(value, (tuple, list)):
            return [item for item in (clean(v) for v in value) if item is not None]
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            return float(value)
        return None

    return clean(dossier)


def _feature_reduce(fn):
    def wrapped(x):
        arr = np.asarray(x)
        if arr.ndim < 3:
            raise ValueError("Reductions may only aggregate per-position feature axes, not sequence time")
        return fn(arr, axis=-1)

    return wrapped


_NAMES = set(
    "prev_aa lag_aa prefix_counts prefix_frac pos seq_len hydro charge volume polarity turn cos_helix sin_helix cos_strand sin_strand is_repeat_1 is_repeat_2 is_repeat_3".split()
)
_FUNCS = dict(
    abs=np.abs,
    min=np.minimum,
    max=np.maximum,
    clip=np.clip,
    where=np.where,
    sum=_feature_reduce(np.sum),
    mean=_feature_reduce(np.mean),
    exp=np.exp,
    log=np.log,
    tanh=np.tanh,
    sqrt=np.sqrt,
    cos=np.cos,
    sin=np.sin,
    sigmoid=expit,
    silu=lambda x: x * expit(x),
)
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.And: np.logical_and,
    ast.Or: np.logical_or,
    ast.Not: np.logical_not,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def compile_restricted_predicate(expr):
    """Compile a small numerical expression into closures. No Python eval or attribute access."""
    if not isinstance(expr, str) or len(expr) > 1024:
        raise ValueError("Invalid predicate length")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError) as e:
        raise ValueError("Invalid predicate") from e
    if len(list(ast.walk(tree))) > 64:
        raise ValueError("Predicate exceeds 64 AST nodes")

    def build(node):
        if isinstance(node, ast.Name) and node.id in _NAMES:
            return lambda d: d[node.id]
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float, bool)
            and abs(node.value) <= 1e6
        ):
            return lambda d: node.value
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("prefix_counts", "prefix_frac", "lag_aa")
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int
            and 0 <= node.slice.value < 20
        ):
            return lambda d: d[node.value.id][..., node.slice.value]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            name = node.func.id
            arity = {"min": 2, "max": 2, "clip": 3, "where": 3}.get(name, 1)
            if len(node.args) != arity:
                raise ValueError("Wrong function arity")
            op, args = _FUNCS[name], node.args
        elif isinstance(node, ast.UnaryOp):
            op, args = _OPS.get(type(node.op)), [node.operand]
        elif isinstance(node, ast.BinOp):
            op, args = _OPS.get(type(node.op)), [node.left, node.right]
        elif isinstance(node, ast.BoolOp):
            op, args = _OPS.get(type(node.op)), node.values
            parts = list(map(build, args))
            return lambda d: op.reduce([f(d) for f in parts])
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            op, args = _OPS.get(type(node.ops[0])), [node.left, node.comparators[0]]
        else:
            raise ValueError("Forbidden predicate syntax")
        if op is None:
            raise ValueError("Forbidden operator")
        parts = list(map(build, args))
        return lambda d: op(*(f(d) for f in parts))

    run = build(tree.body)

    def predicate(bindings=None, **kwargs):
        values = dict(bindings or {}, **kwargs)
        if values.keys() - _NAMES:
            raise ValueError("Unknown variable")
        with np.errstate(all="raise"):
            result = np.asarray(run(values), dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite predicate")
        return result

    return predicate


def hash_hypothesis_commitment(predicate_src, predictions_dict):
    raw = json.dumps(
        [predicate_src, predictions_dict], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _bindings(rows):
    """All fields at t depend only on positions before t."""
    rows = np.asarray(rows, dtype=int)
    n, length = rows.shape
    pos = np.broadcast_to(np.arange(length), rows.shape)
    prev = np.pad(rows[:, :-1], ((0, 0), (1, 0)), constant_values=20)
    desc = np.vstack((AA_PHYSICOCHEMICAL_5D, np.zeros(5)))[prev]
    counts = np.eye(21)[prev][..., :20].cumsum(1)
    lag = np.arange(length)[:, None] - np.arange(length)
    history = np.stack([np.where(pos >= k, np.roll(rows, k, axis=1), 20) for k in range(1, 21)], -1)
    values = dict(
        prev_aa=prev,
        lag_aa=history,
        prefix_counts=counts,
        prefix_frac=counts / np.maximum(pos[..., None], 1),
        pos=pos,
        seq_len=np.full_like(pos, length),
    )
    for i, name in enumerate(("hydro", "charge", "volume", "polarity", "turn")):
        values[name] = desc[..., i]
    for name, degree in (("helix", 100), ("strand", 180)):
        for trig in (np.cos, np.sin):
            kernel = (lag > 0) * np.exp(-lag.clip(min=0) / 12) * trig(np.deg2rad(degree) * lag)
            values[trig.__name__ + "_" + name] = AA_PHYSICOCHEMICAL_5D[rows, 0] @ kernel.T
    for k in range(1, 4):
        values[f"is_repeat_{k}"] = (pos > k) & (prev == history[..., k])
    return values


def _edits(rows, rng):
    shuffled = rng.permuted(rows, axis=1)
    mapping = _permutation(rng, True)
    disrupt = rows.copy()
    i, j = np.nonzero(rows[:, 1:] == rows[:, :-1])
    disrupt[i, j + 1] = (disrupt[i, j + 1] + 1) % 20
    edits = dict(
        shuffle=shuffled,
        relabel=mapping[rows],
        both=mapping[shuffled],
        repeat=disrupt,
        insertion=np.insert(rows, rows.shape[1] // 2, 0, axis=1),
    )
    for name, degree in (("helix", 100), ("strand", 180)):
        edits[name] = _synthetic(degree, rng)["periodic"][None]
    return edits


def _effect_sign(value, tolerance=1e-7):
    return 0 if abs(value) <= tolerance else int(np.sign(value))


def _performance(actual, pred):
    truth, guess = actual > 0, pred > 0
    p = float(truth.mean())
    if p > 0.30:
        var = float(actual.var())
        return dict(prevalence=p, r2=1 - float(((actual - pred) ** 2).mean()) / var if var else None)
    tp, tn, fp, fn = (
        float(v.sum()) for v in (truth & guess, ~truth & ~guess, ~truth & guess, truth & ~guess)
    )
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(
        prevalence=p, f1=2 * tp / max(1, 2 * tp + fp + fn), mcc=(tp * tn - fp * fn) / den if den else 0.0
    )


def evaluate_hypothesis_predicate(
    predicate, *, sequences, measure, predictions, replicas=(), bootstrap_draws=2000, seed=0
):
    """measure(rows, replacement) returns true activations and per-sequence clean, ablated, replaced losses."""
    if isinstance(predicate, str):
        predicate = compile_restricted_predicate(predicate)
    groups = {}
    for seq in _sequences(sequences):
        data = _encode(seq, "cpu").numpy()
        if data.ndim != 1 or not len(data) or data.min() < 0 or data.max() >= 20:
            raise ValueError("Expected unpadded AA20 sequences")
        groups.setdefault(len(data), []).append(data)
    if not groups:
        raise ValueError("Missing held-out sequences")

    def predict(data):
        return np.broadcast_to(predicate(_bindings(data)), data.shape)

    records = []
    effects = {}
    rng = np.random.default_rng(seed)
    for length, group in groups.items():
        size = max(1, 16384 // length)
        for start in range(0, len(group), size):
            rows = np.stack(group[start : start + size])
            pred = predict(rows)
            true, clean, abl, repl = measure(rows, pred)
            records.append((true.ravel(), pred.ravel(), length * clean, length * abl, length * repl))
            for name, edited in _edits(rows, rng).items():
                guess = predict(edited)
                observed = measure(edited, guess)[0]
                effects.setdefault(name, np.zeros(3))[:] += [observed.sum(), guess.sum(), guess.size]
    true, pred, clean, abl, repl = (np.concatenate(col) for col in zip(*records, strict=True))
    metrics = _performance(true, pred)
    skill = metrics.get("r2", min(metrics.get("f1", 0), metrics.get("mcc", 0)))
    loss = np.stack((repl - clean, abl - clean))
    den = loss[1].mean()
    fidelity = float(1 - loss[0].mean() / den) if abs(den) > 1e-12 else None
    rng = np.random.default_rng(seed)
    draws = loss[:, rng.integers(len(clean), size=(bootstrap_draws, len(clean)))].mean(-1)
    valid = np.abs(draws[1]) > 1e-12
    ci = np.quantile(1 - draws[0, valid] / draws[1, valid], [0.025, 0.975]).tolist() if valid.any() else None
    signs, leaks = {}, []
    for name, (observed, guess, count) in effects.items():
        change = observed / count - true.mean()
        expected = predictions.get(name)
        signs[name] = bool(_effect_sign(change) == expected == _effect_sign(guess / count - pred.mean()))
        if expected == 0:
            leaks.append(float(abs(change)))
    sign_rate = sum(signs.values()) / len(signs)
    accepted = bool(
        skill is not None
        and skill >= 0.8
        and fidelity is not None
        and fidelity >= 0.8
        and ci
        and ci[0] >= 0.5
        and sign_rate >= 0.8
    )
    if replicas:
        results = [accepted] + [
            evaluate_hypothesis_predicate(
                predicate,
                sequences=sequences,
                measure=m,
                predictions=predictions,
                bootstrap_draws=bootstrap_draws,
                seed=seed,
            )["accepted"]
            for m in replicas
        ]
        metrics["replication"] = sum(results) / len(results)
        accepted = accepted and metrics["replication"] >= 2 / 3
    return dict(
        metrics,
        accepted=accepted,
        fidelity=fidelity,
        fidelity_ci=ci,
        sign_pass_rate=sign_rate,
        signs=signs,
        invariance_leak=max(leaks, default=0.0),
    )


def neuron_measurement(model, layer, neuron, *, temperature=1.0):
    return _measurement(model, layer, neuron, None, temperature)


def head_measurement(model, layer, head, direction, *, temperature=1.0):
    """Measure and replace one fixed direction in a head's pre-projection output."""
    axis = torch.as_tensor(direction, device=model.tok_emb.weight.device, dtype=model.tok_emb.weight.dtype)
    if axis.shape != (64,) or not axis.isfinite().all() or not axis.norm():
        raise ValueError("Expected a nonzero 64-dimensional direction")
    return _measurement(model, layer, head, axis / axis.norm(), temperature)


def _measurement(model, layer, index, axis, temperature):
    if model.config.objective != "ar":
        raise ValueError("Causal replacement requires AR")

    @torch.no_grad()
    def measure(rows, pred):
        y = torch.as_tensor(rows, device=model.tok_emb.weight.device)
        x = torch.nn.functional.pad(y[:, :-1], (1, 0), value=21)
        z = torch.tensor(pred, device=y.device)
        clean = instrumented_forward(model, x)

        def loss(c):
            return _loss(c.base_offset + c.logits_nn / temperature, y).mean(-1).cpu().numpy()

        if axis is None:
            actual = clean.layers[layer].act[..., index]

            def change(value):
                return instrumented_forward(model, x, neuron_replace={layer: {index: value}})
        else:
            values = clean.layers[layer].head_values[:, index]
            actual = values @ axis

            def change(value):
                changed = values + (value - actual)[..., None] * axis
                return instrumented_forward(model, x, head_replace={layer: {index: changed}})

        return actual.cpu().numpy(), loss(clean), loss(change(0.0)), loss(change(z))

    return measure


def _planted_measurement(rule):
    def measure(rows, pred):
        truth = rule(_bindings(rows)).astype(float)

        def loss(logits):
            target = rows == 0
            return (np.logaddexp(0, logits) - target * logits).mean(1)

        return truth, loss(truth), loss(np.zeros_like(truth)), loss(pred)

    return measure


def run_pipeline_sanity_controls(*, seed=0, proposals=None):
    """Use independent target generators and the same held-out judge for both controls."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(20, size=(32, 32))
    rows[:, 4:7] = rows[:, 3:4]
    rules = {
        "bigram": ("prev_aa == 0", lambda d: d["prev_aa"] == 0),
        "composition": ("prefix_frac[0]", lambda d: d["prefix_counts"][..., 0] / np.maximum(1, d["pos"])),
        "periodic": ("cos_helix", lambda d: d["cos_helix"]),
        "repeat": ("is_repeat_1", lambda d: (d["pos"] > 1) & (d["lag_aa"][..., 1] == d["prev_aa"])),
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        random_model = build_backbone("dense_transformer", "p0056k", "ar").eval()
    recoveries, accepted = [], []
    for i, (name, (src, rule)) in enumerate(rules.items()):
        if proposals is not None:
            src = proposals[name]
        fn = compile_restricted_predicate(src)
        mean = fn(_bindings(rows)).mean()
        predictions = {
            k: _effect_sign(fn(_bindings(v)).mean() - mean)
            for k, v in _edits(rows, np.random.default_rng(seed)).items()
        }

        def judge(measure):
            return evaluate_hypothesis_predicate(
                fn, sequences=rows, measure=measure, predictions=predictions, bootstrap_draws=256, seed=seed
            )["accepted"]

        recoveries.append(judge(_planted_measurement(rule)))
        accepted.append(judge(neuron_measurement(random_model, 0, i)))
    recovery, false_accept = np.mean(recoveries), np.mean(accepted)
    if recovery < 0.8 or false_accept > 0:
        raise RuntimeError("Circuit discovery failed sanity controls")
    return dict(
        planted_recovery_rate=float(recovery),
        random_false_accept_rate=float(false_accept),
        n_rules=len(rules),
    )


def run_automated_circuit_discovery(
    dossiers, heldout, *, ground=False, base_url=None, client=None, grounder=None
):
    """heldout maps each circuit key to judge arguments sourced independently from the prompt."""
    if client is None:
        required = [*_KEYS]
        if not base_url:
            required.append("LIGHTING_BASE_URL")
        if ground and grounder is None:
            required.append("TAVILY_API_KEY")
            if not os.environ.get("S2_API_KEY"):
                required.append("SEMANTIC_SCHOLAR_API_KEY")
        _require(*required)
    controls = run_pipeline_sanity_controls()
    client = client or LightingRelayClient(base_url)
    if ground:
        grounder = grounder or TavilyS2LiteratureGrounder()
    edits = {"shuffle", "relabel", "both", "repeat", "insertion", "helix", "strand"}
    instruction = (
        "Return JSON with predicate, predictions and optional query. Predict mean activation change "
        "as -1, 0 or 1 for each edit "
        + ", ".join(sorted(edits))
        + ". Use numerical expressions with variables "
        + ", ".join(sorted(_NAMES))
        + " and functions "
        + ", ".join(sorted(_FUNCS))
        + ". AA indices are zero based."
    )
    records = []
    for key, dossier in dossiers.items():
        safe = build_quarantined_dossier(dossier)
        messages = [
            dict(role="system", content=instruction),
            dict(role="user", content=json.dumps(safe, allow_nan=False)),
        ]
        proposal = extract_json_payload(client.chat_completion(messages))
        src, pred = proposal["predicate"], proposal["predictions"]
        if (
            not isinstance(src, str)
            or not isinstance(pred, dict)
            or set(pred) != edits
            or any(type(v) is not int or v not in (-1, 0, 1) for v in pred.values())
            or not isinstance(proposal.get("query", ""), str)
        ):
            raise ValueError("Malformed hypothesis")
        commitment = hash_hypothesis_commitment(src, pred)
        fn = compile_restricted_predicate(src)
        result = evaluate_hypothesis_predicate(fn, predictions=pred, **heldout[key])
        record = dict(circuit=key, commitment=commitment, predicate=src, predictions=pred, result=result)
        if ground and result["accepted"]:
            record["citations"] = grounder.search(proposal.get("query") or src)
        records.append(record)
    return dict(controls=controls, hypotheses=records)
