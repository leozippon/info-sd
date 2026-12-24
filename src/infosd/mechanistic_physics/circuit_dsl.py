"""Compile observable AA20 predicates and calibrate them on training clusters.

The compiler lowers Python expression syntax to immutable tuples. No names,
attributes, indices or functions are resolved dynamically from proposal text.
"""

import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import inspect
import json
import math
import operator

import numpy as np
import torch
import torch.nn.functional as F

from ..capacity_scaling.explicit_priors import AA_PHYSICOCHEMICAL_5D
from ..core.amino_acids import AA20
from .backbone_dissection import _GROUPS


@dataclass(frozen=True, slots=True)
class ObservableContext:
    """Padded objective inputs and their physical layout, never clean labels.

    valid_mask is authoritative for which outputs exist. In particular, a
    self-blindness probe can replace a token by PAD while retaining its site.
    """

    input_ids: np.ndarray | torch.Tensor
    valid_mask: np.ndarray | torch.Tensor
    scored_mask: np.ndarray | torch.Tensor
    positions: np.ndarray | torch.Tensor
    lengths: np.ndarray | torch.Tensor
    objective: str
    prior_ent: np.ndarray | torch.Tensor | None = None
    prior_probs: np.ndarray | torch.Tensor | None = None

    def __post_init__(self):
        ids = self.input_ids
        if self.objective not in ("ar", "mlm_15") or ids.ndim != 2:
            raise ValueError("Expected padded ar or mlm_15 inputs")
        if torch.is_tensor(ids):
            if ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError("Expected integer input tokens")
        elif not np.issubdtype(ids.dtype, np.integer):
            raise TypeError("Expected integer input tokens")
        batch, length = ids.shape
        backend = torch.Tensor if torch.is_tensor(ids) else np.ndarray
        boolean = torch.bool if torch.is_tensor(ids) else np.bool_
        for field in (
            self.valid_mask,
            self.scored_mask,
            self.positions,
            self.lengths,
            self.prior_ent,
            self.prior_probs,
        ):
            if field is not None and not isinstance(field, backend):
                raise TypeError("Mixed observable backends")
        if any(
            mask.shape != ids.shape or mask.dtype != boolean for mask in (self.valid_mask, self.scored_mask)
        ):
            raise ValueError("Expected boolean valid and scored masks matching input_ids")
        if self.positions.shape not in ((length,), (1, length), ids.shape) or self.lengths.shape not in (
            (batch,),
            (batch, 1),
        ):
            raise ValueError("Invalid position or length shape")
        if self.prior_ent is not None and self.prior_ent.shape != ids.shape:
            raise ValueError("Expected sitewise prior entropy")
        if self.prior_probs is not None and self.prior_probs.shape != (*ids.shape, 20):
            raise ValueError("Expected sitewise AA20 probabilities")

    @classmethod
    def from_input_ids(cls, input_ids, objective, scored_mask=None, *, prior_ent=None, prior_probs=None):
        valid = input_ids != 20
        width = input_ids.shape[-1]
        if torch.is_tensor(input_ids):
            pos = torch.arange(width, device=input_ids.device)
        else:
            pos = np.arange(width)
        # An interior unobserved token never shortens the sequence.
        lengths = ((pos + 1) * valid).amax(-1) if torch.is_tensor(input_ids) else ((pos + 1) * valid).max(-1)
        return cls(
            input_ids,
            valid,
            valid if scored_mask is None else scored_mask,
            pos,
            lengths,
            objective,
            prior_ent,
            prior_probs,
        )


_PHYS = ("hydro", "charge", "volume", "polarity", "turn")
_FIELDS = ("pos", "len", "cdist", "relpos")
_MLM_ONLY = {"len", "cdist", "relpos", "c_ramp", "hcross", "hcross_perp", "nmask", "contrast"}
_PAIR = {"same", "pair", "salt", "dipole", "qprod"}
_TAUS = (2, 4, 8, 12, 16, 32)
_RAMPS = (4, 8, 16, 32)
# One signature table drives both prompt generation and literal validation.
_LITERAL = {
    **dict.fromkeys((*_PHYS, "seen", "brk", "ncap_ctx", "ccap_ctx"), "o"),
    "aa": "o a",
    "grp": "o g",
    "ph": "o j",
    "prior_ent": "",
    "prior_p": "a",
    **dict.fromkeys(("wsum", "wmean", "wvar", "hmom"), "j lo hi"),
    **dict.fromkeys(("cnt", "frac"), "a lo hi"),
    **dict.fromkeys(("nobs", "cov", "ent", "gini", "nmask"), "lo hi"),
    **dict.fromkeys(("ewma", "hcos", "hsin", "scos"), "j dir tau"),
    **dict.fromkeys(("ridge", "groove", "ridge_groove"), "dir tau"),
    "contrast": "j w",
    "hcross": "j tau",
    "hcross_perp": "j tau",
    "n_ramp": "r",
    "c_ramp": "r",
    **dict.fromkeys(_PAIR, "o o"),
    "pair": "o a o a",
}
_ELEMENTWISE = {
    **dict.fromkeys(("relu", "sigmoid", "silu", "abs", "tanh", "sq", "sqrt_pos", "exp", "log"), "x"),
    **dict.fromkeys(("min", "max", "prod2", "safe_div"), "x y"),
    "prod3": "x y z",
    "hinge": "x c",
    "clip": "x low high",
    "where_gt": "x c u v",
}
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "safe_div"}
_UNARY = {ast.USub: "neg", ast.UAdd: "pos", ast.Not: "not"}
_COMPARE = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}


def _bounds(objective):
    if objective == "ar":
        return -48, -1
    if objective == "mlm_15":
        return -32, 32
    raise ValueError("Unknown objective")


def dsl_prompt(objective):
    lo, hi = _bounds(objective)

    def legal(name):
        return objective == "mlm_15" or name not in _MLM_ONLY

    calls = ", ".join(
        f"{name}({', '.join(args.split())})"
        for name, args in sorted({**_LITERAL, **_ELEMENTWISE}.items())
        if legal(name)
    )
    offsets = f"{lo}..-1" + (f", +1..+{hi}" if hi > 0 else "")
    masked = (
        "MLM only: len is sequence length, cdist=len-1-pos, relpos=pos/max(1,len-1), "
        "c_ramp=relu(1-cdist/r). nmask counts masked positions in the window. "
        "contrast is future minus past descriptor mean over [1,w] and [-w,-1], zero if either side empty. "
        "For future (C_f,S_f) and past (C_p,S_p) hcos/hsin pairs, hcross=C_f*C_p+S_f*S_p "
        "and hcross_perp=C_f*S_p-S_f*C_p.\n"
        if hi > 0 else ""
    )
    return (
        f"{objective}. Fields {', '.join(filter(legal, _FIELDS))}. Calls {calls}.\n"
        f"At target t use o = j - t for residue position j, negative N-terminal/past, positive "
        f"C-terminal/future. Allowed offsets {offsets}. Inclusive windows [lo, hi] require lo <= hi "
        "strictly on one side of zero. "
        f"Integer literals for offsets, windows, w (1..32), dir ({'-1' if hi < 0 else '-1 or 1'}), "
        f"tau {_TAUS}, r {_RAMPS}, indices a ({AA20}), g {_GROUPS}, descriptor j {_PHYS}, all zero based.\n"
        "aa and grp indicate residue and group matches. ph returns the AA20-standardized descriptor "
        "(named aliases in j order). seen indicates an observed AA20 residue. Unobserved lookups return zero. "
        "pos is zero-based target position. n_ramp=relu(1-pos/r). "
        "prior_ent and prior_p give frozen prior entropy in bits and probability of a at t.\n"
        "nobs counts observed residues, cov=nobs/window width. cnt counts a, frac=cnt/max(1,nobs). "
        "wsum, wmean, wvar give observed descriptor sum, mean, population variance (zero when empty). "
        "ent is Shannon bits, gini=1-sum(p^2), p=(cnt+0.05)/(nobs+1).\n"
        "ewma averages the descriptor over observed offsets in dir with weights exp(-(|o|-1)/tau). "
        "hcos, hsin, scos multiply the descriptor before averaging by cos(100 degrees * o), "
        "sin(100 degrees * o), (-1)^o respectively. hmom is the magnitude of the unweighted window "
        "mean of (descriptor*cos, descriptor*sin) at that helix angle. ridge and groove average hydro "
        "with decay weights multiplied by positive and negative cosine parts respectively (both nonnegative). "
        "ridge_groove is their product.\n"
        "For distinct offsets, same indicates identical observed residues, pair requires both aa matches, "
        "qprod is negative charge product. salt indicates DE/KR in either order, dipole is +1 for DE then KR "
        "in argument order, -1 reversed, else zero. Both require separation 3 or 4. brk indicates P or G. "
        "ncap_ctx and ccap_ctx require brk plus three observed non-PG residues immediately after or before o "
        "respectively, all offsets legal.\n"
        f"{masked}"
        "prod2/prod3 multiply arguments, relu=max(x,0), hinge=relu(x-c), sigmoid is logistic, "
        "silu=x*sigmoid(x), where_gt returns u if x>c else v. sq squares, sqrt_pos takes sqrt(relu(x)). "
        "abs, min, max, clip, tanh are elementwise. exp clamps input to [-40,40], log is natural "
        "with floor 1e-12. safe_div and / floor denominator magnitude at 1e-9. "
        "Only + - * / not < <= > >= and finite numbers up to 1e6. "
        "Limit 2048 ASCII bytes, 96 AST nodes, depth 10, 24 calls, 16 distinct lookups and order 3. "
        "Multiplication adds orders. same/pair/salt/dipole/qprod count twice."
    )


def _integer(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) is not int:
        raise ValueError("Expected an integer literal")
    return sign * node.value


def _check_literals(name, args, bounds, lookups):
    minimum, maximum = bounds
    domains = {
        "j": range(5),
        "g": range(5),
        "a": range(20),
        "w": range(1, 33),
        "dir": (-1,) if maximum < 0 else (-1, 1),
        "tau": _TAUS,
        "r": _RAMPS,
    }

    def offset(o):
        if o == 0 or not minimum <= o <= maximum:
            raise ValueError("Offset outside observable context")

    for key, value in zip(_LITERAL[name].split(), args, strict=True):
        if key in ("o", "lo", "hi"):
            offset(value)
            if key == "o":
                lookups.add(value)
        elif value not in domains[key]:
            raise ValueError(f"Invalid {key} in {name}")
    if name in _PAIR:
        other = args[2] if name == "pair" else args[1]
        distance = abs(other - args[0])
        if not distance or (name in ("salt", "dipole") and distance not in (3, 4)):
            raise ValueError("Invalid pair separation")
    if name in ("ncap_ctx", "ccap_ctx"):
        direction = 1 if name == "ncap_ctx" else -1
        for i in range(1, 4):
            offset(args[0] + direction * i)
            lookups.add(args[0] + direction * i)
    if _LITERAL[name].endswith("lo hi"):
        lo, hi = args[-2:]
        if lo > hi or lo * hi <= 0:
            raise ValueError("Invalid one-sided window")
        lookups.add((lo, hi))
    if "dir" in _LITERAL[name]:
        lookups.add(("decay", *args[-2:]))
    if name in ("hcross", "hcross_perp"):
        lookups.update(("decay", direction, args[-1]) for direction in (-1, 1))
    if name == "contrast":
        lookups.update(((-args[-1], -1), (1, args[-1])))


def compile_predicate(source, objective):
    """Validate every branch once, including unreachable arms of where_gt."""
    bounds = _bounds(objective)
    if not isinstance(source, str) or len(source) > 2048 or not source.isascii():
        raise ValueError("Expected at most 2048 ASCII bytes")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid predicate syntax") from exc
    nodes = list(ast.walk(tree))

    def depth(node):
        return 1 + max((depth(child) for child in ast.iter_child_nodes(node)), default=0)

    if len(nodes) > 96 or depth(tree) > 10 or sum(isinstance(n, ast.Call) for n in nodes) > 24:
        raise ValueError("Predicate exceeds AST complexity limits")
    lookups = set()

    def lower(node):
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float) or not abs(node.value) <= 1e6:
                raise ValueError("Invalid numeric literal")
            return ("constant", float(node.value)), 0
        if isinstance(node, ast.Name) and node.id in _FIELDS:
            if objective == "ar" and node.id in _MLM_ONLY:
                raise ValueError("AR cannot observe sequence extent")
            return ("field", node.id), 1
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            op, args = node.func.id, node.args
            if objective == "ar" and op in _MLM_ONLY:
                raise ValueError("MLM-only operation")
            signature = _LITERAL.get(op, _ELEMENTWISE.get(op))
            if signature is None or len(args) != len(signature.split()):
                raise ValueError("Unknown function or wrong arity")
            if op in _LITERAL:
                values = tuple(map(_integer, args))
                _check_literals(op, values, bounds, lookups)
                return (op, *values), (2 if op in _PAIR else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op, args = _BINARY[type(node.op)], (node.left, node.right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            op, args = _UNARY[type(node.op)], (node.operand,)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            op, args = _COMPARE[type(node.ops[0])], (node.left, node.comparators[0])
        else:
            raise ValueError("Forbidden predicate syntax")
        children, orders = zip(*(lower(arg) for arg in args))
        order = sum(orders) if op in ("mul", "prod2", "prod3") else max(orders)
        return (op, *children), order

    code, order = lower(tree.body)
    if len(lookups) > 16 or order > 3:
        raise ValueError("Too many distinct lookups or excessive interaction order")
    canonical = ast.unparse(tree)
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    return CompiledPredicate(objective, canonical, digest, len(nodes), order, code)


class _Evaluation:
    """Only the input adapter and dtype conversions differ between backends."""

    def __init__(self, ctx, track):
        self.ctx, self.track = ctx, track
        self.xp = torch if torch.is_tensor(ctx.input_ids) else np
        self.width = 48 if ctx.objective == "ar" else 32
        self.start = 48 + int(ctx.objective == "ar")
        self.pos = self.xp.broadcast_to(self.double(ctx.positions), ctx.input_ids.shape)
        self.length = self.double(ctx.lengths).reshape(-1, 1)
        self.present = ctx.valid_mask & (self.pos < self.length)
        ids = self.xp.where(self.present, ctx.input_ids, 20)
        if self.xp is torch:
            self.padded = F.pad(ids.long(), (48, 48), value=20)
        else:
            self.padded = np.pad(ids, ((0, 0), (48, 48)), constant_values=20)
        if track:
            self.saturation = self.xp.zeros_like(self.present)
            self.small = self.xp.zeros_like(self.present)
        self.table = None

    def double(self, array):
        return array.double() if self.xp is torch else np.asarray(array, dtype=np.float64)

    def token(self, offset):
        start = self.start + offset
        return self.padded[:, start : start + self.pos.shape[1]]

    def seen(self, offset):
        return self.double(self.token(offset) < 20)

    def ph(self, offset, j):
        if self.table is None:
            table = np.pad(AA_PHYSICOCHEMICAL_5D, ((0, 2), (0, 0)))
            self.table = self.pos.new_tensor(table) if self.xp is torch else table
        return self.table[self.token(offset), j]

    def group(self, offset, letters):
        tok = self.token(offset)
        return sum(self.double(tok == AA20.index(letter)) for letter in letters)

    def entropy(self, probs):
        return -sum(p * self.xp.log2(self.xp.where(p > 0, p, 1.0)) for p in probs)

    def window(self, name, *args):
        lo, hi = args[-2:]
        offsets = range(hi, lo - 1, -1) if hi < 0 else range(lo, hi + 1)
        if name == "nmask":
            return sum(self.double(self.token(o) == 21) for o in offsets)
        n = sum(self.seen(o) for o in offsets)
        if name == "nobs":
            return n
        if name == "cov":
            return n / len(offsets)
        denom = n.clip(min=1)
        if name in ("ent", "gini"):
            # One histogram per site. The two unobserved bins are discarded.
            if self.xp is torch:
                hist = self.padded.new_zeros((*n.shape, 22))
                ones = torch.ones_like(self.token(lo))
                for o in offsets:
                    hist.scatter_add_(-1, self.token(o)[..., None], ones[..., None])
            else:
                hist = np.zeros((*n.shape, 22), dtype=np.uint8)
                rows = np.arange(n.size).reshape(n.shape)
                for o in offsets:
                    hist.reshape(-1, 22)[rows, self.token(o)] += 1
            probs = ((self.double(hist[..., a]) + 0.05) / (n + 1) for a in range(20))
            return self.entropy(probs) if name == "ent" else 1 - sum(p * p for p in probs)
        j = args[0]
        if name in ("cnt", "frac"):
            count = sum(self.double(self.token(o) == j) for o in offsets)
            return count if name == "cnt" else count / denom
        if name == "hmom":
            cos = sum(math.cos(math.radians(100 * o)) * self.ph(o, j) for o in offsets) / denom
            sin = sum(math.sin(math.radians(100 * o)) * self.ph(o, j) for o in offsets) / denom
            return self.xp.sqrt(cos * cos + sin * sin)
        total = sum(self.ph(o, j) for o in offsets)
        if name == "wsum":
            return total
        mean = total / denom
        if name == "wvar":
            return sum(self.seen(o) * (self.ph(o, j) - mean) ** 2 for o in offsets) / denom
        return mean

    def directional(self, name, j, direction, tau):
        numerator = denominator = 0
        for distance in range(1, self.width + 1):
            o = direction * distance
            decay = math.exp(-(distance - 1) / tau)
            angle = math.radians(100 * o)
            phase = 1
            if name == "hcos":
                phase = math.cos(angle)
            elif name == "hsin":
                phase = math.sin(angle)
            elif name == "scos":
                phase = (-1) ** o
            elif name in ("ridge", "groove"):
                decay *= max(0, (1 if name == "ridge" else -1) * math.cos(angle))
            numerator = numerator + decay * phase * self.ph(o, j)
            denominator = denominator + decay * self.seen(o)
        return numerator / denominator.clip(min=1e-9)

    def lookup(self, name, *args):
        if name == "prior_ent":
            if self.ctx.prior_ent is not None:
                return self.double(self.ctx.prior_ent)
            if self.ctx.prior_probs is None:
                raise ValueError("Missing frozen prior entropy or probabilities")
            return self.entropy(self.double(self.ctx.prior_probs[..., a]) for a in range(20))
        if name == "prior_p":
            if self.ctx.prior_probs is None:
                raise ValueError("Missing frozen prior probabilities")
            return self.double(self.ctx.prior_probs[..., args[0]])
        if name in ("n_ramp", "c_ramp"):
            distance = self.pos if name == "n_ramp" else self.length - 1 - self.pos
            return (1 - distance / args[0]).clip(min=0)
        if _LITERAL[name].endswith("lo hi"):
            return self.window(name, *args)
        if name == "contrast":
            j, w = args
            past, future = (-w, -1), (1, w)
            both = (self.window("nobs", *past) > 0) & (self.window("nobs", *future) > 0)
            return both * (self.window("wmean", j, *future) - self.window("wmean", j, *past))
        if name in ("hcross", "hcross_perp"):
            j, tau = args
            cp, sp, cf, sf = (self.directional(op, j, d, tau) for d in (-1, 1) for op in ("hcos", "hsin"))
            return cf * cp + sf * sp if name == "hcross" else cf * sp - sf * cp
        if name == "ridge_groove":
            return self.directional("ridge", 0, *args) * self.directional("groove", 0, *args)
        if name in ("ridge", "groove"):
            return self.directional(name, 0, *args)
        if name in ("ewma", "hcos", "hsin", "scos"):
            return self.directional(name, *args)

        o = args[0]
        if name in _PHYS:
            return self.ph(o, _PHYS.index(name))
        if name == "ph":
            return self.ph(*args)
        if name == "grp":
            return self.group(o, _GROUPS[args[1]])
        if name == "aa":
            return self.token(o) == args[1]
        if name == "seen":
            return self.seen(o)
        if name == "pair":
            return (self.token(o) == args[1]) & (self.token(args[2]) == args[3])
        if name == "same":
            return (self.token(o) < 20) & (self.token(o) == self.token(args[1]))
        if name == "qprod":
            return -self.ph(o, 1) * self.ph(args[1], 1)
        if name in ("salt", "dipole"):
            first = self.group(o, "DE") * self.group(args[1], "KR")
            second = self.group(o, "KR") * self.group(args[1], "DE")
            return first + second if name == "salt" else first - second
        if name in ("brk", "ncap_ctx", "ccap_ctx"):
            value = self.group(o, "PG")
            if name != "brk":
                for i in range(1, 4):
                    k = o + i if name == "ncap_ctx" else o - i
                    value = value * (self.seen(k) - self.group(k, "PG"))
            return value
        raise ValueError("Unknown lookup")

    def elementwise(self, name, x, *args):
        xp = self.xp
        if name in ("add", "sub", "mul", "neg", "pos", "lt", "le", "gt", "ge"):
            return getattr(operator, name)(x, *args)
        if name == "not":
            return x == 0
        if name == "safe_div":
            b = args[0]
            small = abs(b) < 1e-9
            if self.track:
                self.small |= small
            return x / xp.where(small, xp.copysign(xp.full_like(b, 1e-9), b), b)
        if name == "prod2":
            return x * args[0]
        if name == "prod3":
            return x * args[0] * args[1]
        if name == "abs":
            return abs(x)
        if name == "min":
            return xp.minimum(x, args[0])
        if name == "max":
            return xp.maximum(x, args[0])
        if name == "clip":
            return xp.minimum(xp.maximum(x, args[0]), args[1])
        if name == "relu":
            return x.clip(min=0)
        if name == "hinge":
            return (x - args[0]).clip(min=0)
        if name in ("sigmoid", "silu"):
            z = xp.exp(-abs(x))
            sigmoid = xp.where(x >= 0, 1.0, z) / (1 + z)
            return sigmoid if name == "sigmoid" else x * sigmoid
        if name == "where_gt":
            return xp.where(x > args[0], args[1], args[2])
        if name == "tanh":
            return xp.tanh(x)
        if name == "sq":
            return x * x
        if name == "sqrt_pos":
            return xp.sqrt(x.clip(min=0))
        if name == "exp":
            return xp.exp(x.clip(-40, 40))
        if name == "log":
            return xp.log(x.clip(min=1e-12))
        raise ValueError("Unknown operator")

    def evaluate(self, code):
        name, *args = code
        if name == "constant":
            return self.xp.full_like(self.pos, args[0])
        if name == "field":
            if args[0] == "pos":
                return self.pos
            if args[0] == "len":
                return self.xp.broadcast_to(self.length, self.pos.shape)
            if args[0] == "cdist":
                return self.length - 1 - self.pos
            return self.pos / (self.length - 1).clip(min=1)
        if name in _LITERAL:
            value = self.lookup(name, *args)
        else:
            value = self.elementwise(name, *(self.evaluate(child) for child in args))
        value = self.double(value)
        if self.track:
            self.saturation |= abs(value) > 1e9
        return value.clip(-1e9, 1e9)


def iter_observable_tokens(ctx):
    """Yield raw shifted slices by increasing distance, past before future."""
    runtime = _Evaluation(ctx, track=False)
    for distance in range(1, runtime.width + 1):
        yield -distance, runtime.token(-distance)
        if ctx.objective == "mlm_15":
            yield distance, runtime.token(distance)


@dataclass(frozen=True, slots=True)
class CompiledPredicate:
    objective: str
    canonical_src: str
    ast_sha256: str
    node_count: int
    interaction_order: int
    _code: tuple

    def _run(self, ctx, diagnostics, training):
        if ctx.objective != self.objective:
            raise ValueError("Predicate objective mismatch")
        runtime = _Evaluation(ctx, training or diagnostics is not None)
        values = runtime.evaluate(self._code)
        if runtime.track:
            scored = ctx.scored_mask & runtime.present
            count = int(scored.sum())
            rates = dict(
                saturation_frac=int((scored & runtime.saturation).sum()) / max(count, 1),
                small_denom_frac=int((scored & runtime.small).sum()) / max(count, 1),
            )
            if diagnostics is not None:
                diagnostics.update(rates)
            if training:
                if not count or max(rates.values()) > 1e-3:
                    raise ValueError("Empty scores or excessive numeric flags")
                selected = values[scored]
                sigma = selected.std(unbiased=False) if torch.is_tensor(values) else selected.std()
                _check_moments(float(selected.mean()), float(sigma))
        return runtime.xp.where(runtime.present, values, 0.0)

    def eval_numpy(self, ctx, *, diagnostics=None, training=False):
        if not isinstance(ctx.input_ids, np.ndarray):
            raise TypeError("Expected NumPy observables")
        with np.errstate(under="ignore"):
            return self._run(ctx, diagnostics, training)

    def eval_torch(self, ctx, *, diagnostics=None, training=False):
        if not torch.is_tensor(ctx.input_ids):
            raise TypeError("Expected PyTorch observables")
        with torch.no_grad(), torch.autocast(ctx.input_ids.device.type, enabled=False):
            return self._run(ctx, diagnostics, training)


@lru_cache(maxsize=1)
def dsl_schema_sha256():
    """Bind the vocabulary, descriptor table, grammar, caps and evaluation semantics."""
    schema = [
        AA20,
        _GROUPS,
        AA_PHYSICOCHEMICAL_5D.tolist(),
        _PHYS,
        _FIELDS,
        sorted(_MLM_ONLY),
        sorted(_PAIR),
        _TAUS,
        _RAMPS,
        _LITERAL,
        _ELEMENTWISE,
        [{op.__name__: name for op, name in ops.items()} for ops in (_BINARY, _UNARY, _COMPARE)],
    ]
    for part in (_bounds, _integer, _check_literals, compile_predicate, _Evaluation, CompiledPredicate):
        schema.append(ast.dump(ast.parse(inspect.getsource(part))))
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _check_moments(mu, sigma):
    if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 1e-8 * max(1, abs(mu)):
        raise ValueError("Nonfinite or degenerate predicate")


_RIDGE = 1e-4


@dataclass(frozen=True, slots=True)
class CalibratedLink:
    """Frozen transformation of a predicate into a canonical unit activation."""

    mu_f: float
    sigma_f: float
    a: float
    b: float
    s: int = 1
    c: float = 0.0
    link_type: str = "affine"
    ridge: float = _RIDGE

    def __post_init__(self):
        _check_moments(self.mu_f, self.sigma_f)
        if (
            self.link_type not in ("affine", "hinge")
            or type(self.s) is not int
            or self.s not in (-1, 1)
            or self.ridge != _RIDGE
            or not all(map(math.isfinite, (self.a, self.b, self.c)))
        ):
            raise ValueError("Invalid calibrated link")

    def predict(self, x):
        f = x.double() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
        z = ((f - self.mu_f) / self.sigma_f).clip(-8, 8)
        if self.link_type == "hinge":
            z = (self.s * (z - self.c)).clip(min=0)
        return self.a * z + self.b

    def to_dict(self):
        return dict(
            link_type=self.link_type,
            s=self.s,
            **{k: float(getattr(self, k)).hex() for k in ("mu_f", "sigma_f", "a", "b", "c", "ridge")},
        )

    @classmethod
    def from_dict(cls, data):
        fields = ("mu_f", "sigma_f", "a", "b", "c", "ridge")
        if set(data) != {"s", "link_type", *fields}:
            raise ValueError("Unexpected calibrated link fields")
        return cls(s=data["s"], link_type=data["link_type"], **{k: float.fromhex(data[k]) for k in fields})


def _sites(f, y):
    f, y = (np.asarray(x, dtype=np.float64) for x in (f, y))
    if f.shape != y.shape or not f.size or not np.isfinite(f).all() or not np.isfinite(y).all():
        raise ValueError("Expected aligned finite calibration observations")
    return f.ravel(), y.ravel()


def _fit_line(z, y):
    centered = z - z.mean()
    a = np.mean(centered * (y - y.mean())) / (np.mean(centered**2) + _RIDGE)
    return float(a), float(y.mean() - a * z.mean())


def fit_link_candidates(f_fit, y_fit, cluster_ids=None):
    """Fit ridge OLS and select the hinge knot and orientation by four-fold cluster CV."""
    f, y = _sites(f_fit, y_fit)
    mu, sigma = float(f.mean()), float(f.std())
    _check_moments(mu, sigma)
    z = ((f - mu) / sigma).clip(-8, 8)
    affine = CalibratedLink(mu, sigma, *_fit_line(z, y))
    if cluster_ids is None:
        return affine, None
    ids = np.asarray(cluster_ids)
    if ids.ndim == 1 and np.ndim(f_fit) == 2 and ids.size == np.shape(f_fit)[0]:
        ids = np.repeat(ids, np.shape(f_fit)[1])
    if ids.size != f.size:
        raise ValueError("Expected a cluster id per calibration site")
    unique, inverse = np.unique(ids.ravel(), return_inverse=True)
    if len(unique) < 4 or len(f) < 512:
        return affine, None
    folds = inverse % 4
    best = hinge = None
    for knot in np.unique(np.quantile(z, np.arange(1, 20) / 20)):
        for sign in (1, -1):
            active = (sign * (z - knot)).clip(min=0)
            n = np.count_nonzero(active)
            if min(n, len(z) - n) < max(256, 0.02 * len(z)):
                continue
            error = 0.0
            for fold in range(4):
                test = folds == fold
                a, b = _fit_line(active[~test], y[~test])
                error += np.sum((a * active[test] + b - y[test]) ** 2)
            score = (error, abs(knot), -sign)
            if best is None or score < best:
                best = score
                hinge = CalibratedLink(mu, sigma, *_fit_line(active, y), sign, float(knot), "hinge")
    return affine, hinge


def select_calibrated_link(affine, hinge, f_val, y_val):
    """Validation selects the family only. It never adjusts a fitted coefficient."""
    f, y = _sites(f_val, y_val)
    if hinge is not None and y.var() > 0:
        gain = np.mean((affine.predict(f) - y) ** 2 - (hinge.predict(f) - y) ** 2) / y.var()
        if gain >= 0.02:
            return hinge
    return affine


def fit_calibrated_link(f_fit, y_fit, cluster_ids=None, f_val=None, y_val=None, *, allow_hinge=True):
    if (f_val is None) != (y_val is None):
        raise ValueError("Provide both validation inputs and responses")
    if f_val is None or not allow_hinge:
        return fit_link_candidates(f_fit, y_fit)[0]
    return select_calibrated_link(*fit_link_candidates(f_fit, y_fit, cluster_ids), f_val, y_val)
