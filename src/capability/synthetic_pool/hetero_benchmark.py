"""Heterogeneous Multi-Hamiltonian Protein Benchmark Generator & Exact Ground-Truth Evaluator.

Implements the ``synthetic_gt_hetero`` internal architecture-screening benchmark, replacing
homogeneous fixed-length (``L=256``) single-Hamiltonian synthetic screening with realistic
multi-domain structural and functional heterogeneity while preserving an **exact** closed-form
partition function ``log Z(F)``:

1. **Why Homogeneous Synthetic Data Under-Predicted Sparse Specialization**:
   Homogeneous fixed-length chains governed by one uniform factor template allow a single shared
   dense FFN dictionary to fit all superfamilies uniformly. Real proteins exhibit conflicting
   local and non-local biophysical grammars across secondary/tertiary classes, membrane vs.
   aqueous vs. disordered environments, variable-length loop/linker insertions and deletions,
   and sparse epistatic catalytic/binding pockets.

2. **Heterogeneous Multi-Hamiltonian Generative Process**:
   - **Variable-Length Multi-Segment Chains (``L in [96, 512]``)**:
     Each superfamily ``F`` samples a canonical architecture of ``1-3`` structural segments
     separated by flexible ``6-18`` residue inter-domain linkers, realized across ``R`` distinct
     loop/linker indel morphs ``96 <= L_0 < L_1 < ... < L_{R-1} <= 512``.
   - **5 Orthogonal Biophysical Microenvironment Hamiltonians**:
     ``alpha_bundle``, ``beta_barrel``, ``alpha_beta_rossmann``, ``transmembrane_helix``, and
     ``disordered_idr`` (mixed across segments in multi-domain families).
   - **Exact Closed-Form Partition Function via Bipartite Factor-Tree + Coarse-Hub Cutset**:
     Combines 1-body biophysical & hotspot site fields, an acyclic spanning factor-tree of full
     ``V x V`` local (``i->i+1, i+2, i+3, i+4``) and long-range (``|i-j| >= 24``) 3D contact
     couplings plus full ``V x V x V`` 3-body epistatic functional hotspot triads, and a small
     greedy vertex-cover cutset of ``K <= 3`` coarse physicochemical hubs covering remaining
     cyclic 3D contact shells. Dual-number upward belief propagation yields exact ``log Z``,
     exact analytical expected energy ``E[E_tot]``, exact Bayes-optimal ``H_GT`` (``bits/res``),
     and zero-burn-in vectorized ancestor sampling ``S ~ P_GT(. | F)``.
   - **Consistent 4-Atom ``(N, CA, C, O)`` + ``C_beta`` 3D Coordinates**:
     Synthesized with crystallographic bond geometry per regime so ``< 8.0 A``, ``|i-j| >= 24``
     ``C_beta`` contacts align with Hamiltonian long-range couplings at ``AUROC > 0.85``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..core.amino_acids import AA20
from ..multimodal.data import (
    compute_virtual_cb,
    discretize_local_3di_fallback,
    encode_3di_sequence,
)
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import (
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    save_packed_split_npz,
    seq_sha256,
    sha256_file,
)
from ..supply_demand.objectives import PackedSequenceStore, encode_aa_sequence
from ..supply_demand.spec import assert_no_forbidden_infra_strings
from .evaluation import binary_auroc, pearson_corr, spearman_corr

HETERO_BENCHMARK_SCHEMA: str = "synthetic_gt_hetero_bundle"
HETERO_MUTATIONAL_PANEL_SCHEMA: str = "synthetic_gt_hetero_mutational_panel"
HETERO_DEFAULT_ARM_ID: str = "hetero_full"
HETERO_MEGASCALE_TARGET_SIGN_CONVENTION: str = "stability_positive_neg_delta_e"

VOCAB_AA: int = 20
LN2: float = math.log(2.0)
LOG2_20: float = math.log2(20.0)

MIN_CHAIN_LEN: int = 96
MAX_CHAIN_LEN: int = 512
MIN_LINKER_LEN: int = 6
MAX_LINKER_LEN: int = 18

CA_BOND_ANGSTROM: float = 3.80
CONTACT_MIN_SEQ_SEP: int = 24
CONTACT_CUTOFF_ANGSTROM: float = 8.0
ATOM_ORDER: tuple[str, str, str, str] = ("N", "CA", "C", "O")

BIOPHYSICAL_REGIMES: tuple[str, ...] = (
    "alpha_bundle",
    "beta_barrel",
    "alpha_beta_rossmann",
    "transmembrane_helix",
    "disordered_idr",
)
REGIME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(BIOPHYSICAL_REGIMES)}
ID_TO_REGIME: dict[int, str] = {idx: name for idx, name in enumerate(BIOPHYSICAL_REGIMES)}

# AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(AA20)}
_IDX_TO_ASCII: np.ndarray = np.frombuffer(AA20.encode("ascii"), dtype=np.uint8)


def _aa_indices(chars: str) -> np.ndarray:
    return np.array([_AA_TO_IDX[c] for c in chars], dtype=np.int64)


# Physicochemical residue subsets in AA20 alphabetical indexing
_AA_HYDROPHOBIC_CORE = _aa_indices("AILMFV")
_AA_TM_APOLAR = _aa_indices("LIVFAM")
_AA_AROMATIC_BELT = _aa_indices("WY")
_AA_BETA_BRANCHED_AROM = _aa_indices("VIFYWLT")
_AA_BETA_SURFACE = _aa_indices("TSQNKERY")
_AA_HELIX_POLAR = _aa_indices("EKRQA")
_AA_HELIX_BREAKER = _aa_indices("PG")
_AA_NCAP = _aa_indices("NDST")
_AA_CCAP = _aa_indices("GNH")
_AA_BETA_TURN = _aa_indices("GPDNS")
_AA_POS_CHARGED = _aa_indices("KR")
_AA_NEG_CHARGED = _aa_indices("DE")
_AA_ALL_CHARGED_POLAR = _aa_indices("DEKRHNQ")
_AA_SMALL_PACK = _aa_indices("GAS")
_AA_IDR_ENRICHED = _aa_indices("EKRSPQDGT")
_AA_IDR_DEPLETED = _aa_indices("WFIYVLC")
_AA_ROSSMANN_LOOP = _aa_indices("GSTDHKN")

# Coarse hub partitions for AA20:
# 2-class HP partition: 0 = hydrophobic/aromatic {A,C,F,I,L,M,V,W,Y}, 1 = polar/small/ionizable {D,E,G,H,K,N,P,Q,R,S,T}
AA20_TO_HUB_CLASS2: np.ndarray = np.array(
    [0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    dtype=np.int64,
)
# 3-class partition: 0 = hydrophobic {A,C,F,I,L,M,V,W}, 1 = polar/turn {G,N,P,Q,S,T,Y}, 2 = ionizable {D,E,H,K,R}
AA20_TO_HUB_CLASS3: np.ndarray = np.array(
    [0, 0, 2, 2, 0, 1, 2, 0, 2, 0, 0, 1, 1, 1, 2, 1, 1, 0, 0, 1],
    dtype=np.int64,
)

# Canonical catalytic / binding hotspot triad motifs (WT triad, compensatory double-swap rescue triad)
_CANONICAL_CATALYTIC_TRIADS_AA: tuple[tuple[str, str], ...] = (
    ("SHD", "THD"),
    ("CHN", "SHN"),
    ("KEY", "RDY"),
    ("RDW", "KEW"),
    ("HHE", "DKE"),
    ("SYK", "TYR"),
    ("DHK", "EHR"),
)

# Canonical 4-7 residue Short Linear Motifs (SLiMs) embedded in disordered_idr segments
_SLIM_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("P", "AST", "GSP", "P"),                     # SH3 PxxP motif (4 res)
    ("R", "KRS", "LI", "FY", "DE"),               # Cyclin RxLFx docking SLiM (5 res)
    ("DE", "STG", "ST", "P", "KR"),               # Phospho-degron [D/E]x[S/T]Px (5 res)
    ("L", "AEQ", "KRQ", "LI", "LV", "DS"),        # Nuclear receptor LxxLL box (6 res)
    ("KR", "KR", "ST", "P", "AST", "FY", "DE"),   # NLS/kinase 7-res composite SLiM (7 res)
)


def resolve_aa_to_hub_class(vocab_size: int = VOCAB_AA, n_hub_classes: int = 2) -> np.ndarray:
    """Return deterministic mapping ``0..vocab_size-1 -> 0..eff_classes-1`` with every class non-empty."""
    v = int(vocab_size)
    if v < 2 or v > VOCAB_AA:
        raise ValueError(f"vocab_size must be in [2, {VOCAB_AA}], got {v}")
    if v == VOCAB_AA and int(n_hub_classes) == 2:
        return AA20_TO_HUB_CLASS2.copy()
    if v == VOCAB_AA and int(n_hub_classes) == 3:
        return AA20_TO_HUB_CLASS3.copy()
    c_eff = min(int(n_hub_classes), v)
    return (np.arange(v, dtype=np.int64) % c_eff).astype(np.int64)


def decode_tokens_to_aa_string(tokens: np.ndarray | Sequence[int]) -> str:
    """Decode uint8/int token sequence in ``0..19`` into an ``AA20`` uppercase string."""
    arr = np.asarray(tokens, dtype=np.uint8).reshape(-1)
    if arr.size == 0:
        return ""
    return _IDX_TO_ASCII[arr].tobytes().decode("ascii")


def encode_sequence_variable(seq: str | np.ndarray | Sequence[int], *, vocab_size: int = VOCAB_AA) -> np.ndarray:
    """Encode an ``AA20`` string or integer sequence into ``uint8[L]``."""
    if isinstance(seq, str):
        arr = encode_aa_sequence(seq.strip().upper())
    else:
        arr = np.asarray(seq, dtype=np.int64).reshape(-1)
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= int(vocab_size)):
            raise ValueError(f"Token out of range [0, {vocab_size - 1}]")
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


@dataclass(frozen=True)
class HeteroBenchmarkConfig:
    """Configuration governing ``synthetic_gt_hetero`` superfamily, 3D, and Hamiltonian synthesis."""

    seed: int = 20261208
    vocab_size: int = VOCAB_AA
    min_chain_len: int = MIN_CHAIN_LEN
    max_chain_len: int = MAX_CHAIN_LEN
    n_morphs_per_family: int = 4
    families_per_fold: int = 2
    unseen_fold_fraction: float = 0.20
    max_hubs_per_morph: int = 6
    n_hub_classes: int = 2
    contact_min_seq_sep: int = CONTACT_MIN_SEQ_SEP
    contact_cutoff_angstrom: float = CONTACT_CUTOFF_ANGSTROM
    field_scale: float = 1.0
    local_coupling_scale: float = 1.0
    contact_coupling_scale: float = 1.0
    hotspot_scale: float = 1.0


@dataclass(frozen=True)
class _BlockTemplate:
    """Internal alignment block in a superfamily's multi-segment template."""

    kind: str  # "helix", "strand", "turn", "active_loop", "tm_helix", "tm_loop_in", "tm_loop_out", "idr_coil", "idr_slim", "linker", "tail"
    regime: str
    base_len: int
    indel_eligible: bool
    segment_idx: int
    meta_index: int = 0


# --------------------------------------------------------------------------- #
# Disjoint-Set Union-Find & Bipartite Factor-Tree Exact Solver
# --------------------------------------------------------------------------- #


class _UnionFind:
    """Fast Union-Find over ``0..n-1`` to guarantee acyclic factor-tree construction."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.n_components = n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        curr = x
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.n_components -= 1
        return True


@dataclass
class _FactorTreePlan:
    """Precomputed rooted BFS execution plan for exact upward dual-number DP and downward sampling."""

    root_var: int
    # Ordered from root down to leaves (reverse for upward elimination, forward for ancestor sampling).
    # Each step is ("pair", edge_idx, parent_var, child_var, flip_matrix)
    # or ("triad", triad_idx, parent_var, child1_var, child2_var, perm_axes).
    bfs_steps: tuple[tuple[Any, ...], ...]
    c_grid: np.ndarray  # int64[M_cut, K_hub]
    aa_to_class: np.ndarray  # int64[V]


@dataclass
class HeteroMorphHamiltonian:
    """Exact tractable Hamiltonian & consistent 4-atom 3D scaffold for one fixed-length indel morph."""

    length: int
    vocab_size: int
    n_hub_classes: int
    # 1-body energy fields: float32[L, V] (lower energy = higher probability)
    site_fields_fold: np.ndarray
    site_fields_hotspot: np.ndarray
    # Acyclic spanning factor-tree pairwise potentials: edges int16[E2, 2], potentials float32[E2, V, V]
    tree_pair_edges: np.ndarray
    tree_pair_potentials: np.ndarray
    # Acyclic spanning factor-tree 3-body epistatic hotspot triads: nodes int16[T, 3], potentials float32[T, V, V, V]
    triad_nodes: np.ndarray
    triad_potentials: np.ndarray
    hotspot_positions: np.ndarray  # int16[N_hot]
    # Coarse-hub cutset potentials: hub_positions int16[K], shell hub_idx int16[Eh], targets int16[Eh],
    # shell potentials float32[Eh, C, V], multi-hub potential float32[C^K]
    hub_positions: np.ndarray
    hub_shell_hub_idx: np.ndarray
    hub_shell_targets: np.ndarray
    hub_shell_potentials: np.ndarray
    w_hub: np.ndarray
    # Paired 3D backbone & structural annotations
    coords_ncaco: np.ndarray        # float32[L, 4, 3] (N, CA, C, O)
    cb_coords: np.ndarray           # float32[L, 3]
    burial: np.ndarray              # float32[L] in [0, 1]
    z1_3di: np.ndarray              # uint8[L] in 0..19
    ss_regime_ids: np.ndarray       # uint8[L] in 0..4 (per-residue biophysical regime)
    contact_edges_sep24: np.ndarray  # int16[N_c, 2] with i < j and j - i >= min_sep
    # Exact analytical thermodynamic quantities (computed in float64)
    log_z: float = 0.0
    expected_energy: float = 0.0
    h_gt_bits_per_res: float = 0.0
    contact_coupling_auroc: float = 1.0

    _plan_cache: _FactorTreePlan | None = None
    _upward_cache: tuple[np.ndarray, np.ndarray] | None = None

    def _build_plan(self) -> _FactorTreePlan:
        if self._plan_cache is not None:
            return self._plan_cache

        L = int(self.length)
        v_sz = int(self.vocab_size)
        aa_to_cls = resolve_aa_to_hub_class(v_sz, self.n_hub_classes)
        c_eff = int(aa_to_cls.max()) + 1
        k_hub = int(self.hub_positions.shape[0])

        if k_hub == 0:
            c_grid = np.zeros((1, 0), dtype=np.int64)
        else:
            axes = [np.arange(c_eff, dtype=np.int64) for _ in range(k_hub)]
            meshes = np.meshgrid(*axes, indexing="ij")
            c_grid = np.stack([m.reshape(-1) for m in meshes], axis=-1)

        # Build bipartite adjacency over variables 0..L-1 and factors
        adj: list[list[tuple[str, int]]] = [[] for _ in range(L)]
        n_pairs = int(self.tree_pair_edges.shape[0])
        for e_idx in range(n_pairs):
            u = int(self.tree_pair_edges[e_idx, 0])
            w = int(self.tree_pair_edges[e_idx, 1])
            if u == w:
                raise ValueError(f"Self-loop in tree_pair_edges at index {e_idx}: ({u}, {w})")
            adj[u].append(("pair", e_idx))
            adj[w].append(("pair", e_idx))

        n_triads = int(self.triad_nodes.shape[0])
        for t_idx in range(n_triads):
            a, b, c = (int(x) for x in self.triad_nodes[t_idx])
            if len({a, b, c}) != 3:
                raise ValueError(f"Degenerate triad at index {t_idx}: ({a}, {b}, {c})")
            adj[a].append(("triad", t_idx))
            adj[b].append(("triad", t_idx))
            adj[c].append(("triad", t_idx))

        if n_pairs + 2 * n_triads != L - 1:
            raise ValueError(
                f"Factor graph is not a spanning tree over L={L}: "
                f"n_pairs={n_pairs} + 2*n_triads={2 * n_triads} != {L - 1}"
            )

        root_var = L // 2
        visited_var = [False] * L
        visited_pair = [False] * n_pairs
        visited_triad = [False] * n_triads
        visited_var[root_var] = True
        queue = [root_var]
        bfs_steps: list[tuple[Any, ...]] = []

        head = 0
        while head < len(queue):
            p_var = queue[head]
            head += 1
            for f_kind, f_idx in adj[p_var]:
                if f_kind == "pair":
                    if visited_pair[f_idx]:
                        continue
                    visited_pair[f_idx] = True
                    u = int(self.tree_pair_edges[f_idx, 0])
                    w = int(self.tree_pair_edges[f_idx, 1])
                    child_var = w if u == p_var else u
                    if visited_var[child_var]:
                        raise ValueError(f"Cycle detected in factor tree at pair factor {f_idx}")
                    visited_var[child_var] = True
                    flip = u != p_var
                    bfs_steps.append(("pair", f_idx, p_var, child_var, flip))
                    queue.append(child_var)
                else:
                    if visited_triad[f_idx]:
                        continue
                    visited_triad[f_idx] = True
                    nodes = [int(x) for x in self.triad_nodes[f_idx]]
                    p_pos = nodes.index(p_var)
                    other_pos = [idx for idx in range(3) if idx != p_pos]
                    c1_var = nodes[other_pos[0]]
                    c2_var = nodes[other_pos[1]]
                    if visited_var[c1_var] or visited_var[c2_var]:
                        raise ValueError(f"Cycle detected in factor tree at triad factor {f_idx}")
                    visited_var[c1_var] = True
                    visited_var[c2_var] = True
                    perm = (p_pos, other_pos[0], other_pos[1])
                    bfs_steps.append(("triad", f_idx, p_var, c1_var, c2_var, perm))
                    queue.append(c1_var)
                    queue.append(c2_var)

        if not all(visited_var):
            raise ValueError("Factor graph is disconnected; failed to reach all residue variables")

        self._plan_cache = _FactorTreePlan(
            root_var=root_var,
            bfs_steps=tuple(bfs_steps),
            c_grid=c_grid,
            aa_to_class=aa_to_cls,
        )
        return self._plan_cache

    def solve_exact_partition(self, *, cache_messages: bool = False) -> tuple[float, float, float]:
        """Run exact float64 dual-number upward belief propagation over factor-tree + hub cutset.

        Returns ``(log_z, expected_energy, h_gt_bits_per_res)``.
        """
        plan = self._build_plan()
        L = int(self.length)
        v_sz = int(self.vocab_size)
        c_grid = plan.c_grid
        m_cut = int(c_grid.shape[0])
        k_hub = int(c_grid.shape[1])

        base_site = (
            self.site_fields_fold.astype(np.float64) + self.site_fields_hotspot.astype(np.float64)
        )  # [L, V]
        e_site = np.broadcast_to(base_site[None, :, :], (m_cut, L, v_sz)).copy()

        # Add coarse-hub shell couplings conditioned on each cutset branch c in 0..M_cut-1
        n_shell = int(self.hub_shell_targets.shape[0])
        if k_hub > 0 and n_shell > 0:
            shell_pot = self.hub_shell_potentials.astype(np.float64)  # [Eh, C, V]
            for m in range(n_shell):
                h_i = int(self.hub_shell_hub_idx[m])
                tgt = int(self.hub_shell_targets[m])
                cls_per_branch = c_grid[:, h_i]  # [M_cut]
                e_site[:, tgt, :] += shell_pot[m, cls_per_branch, :]

        phi = -e_site
        dphi = -e_site.copy()

        # Apply hard hub-class partition indicator masks (zero temperature-derivative on domain boundary)
        for h_i in range(k_hub):
            u_pos = int(self.hub_positions[h_i])
            allowed = plan.aa_to_class[None, :] == c_grid[:, h_i : h_i + 1]  # [M_cut, V]
            phi[:, u_pos, :] = np.where(allowed, phi[:, u_pos, :], -np.inf)
            dphi[:, u_pos, :] = np.where(allowed, dphi[:, u_pos, :], 0.0)

        pair_pots_f64 = self.tree_pair_potentials.astype(np.float64)
        triad_pots_f64 = self.triad_potentials.astype(np.float64)

        # Reverse BFS order: contract leaves into parents
        for step in reversed(plan.bfs_steps):
            if step[0] == "pair":
                _, e_idx, p_var, c_var, flip = step
                j_mat = pair_pots_f64[e_idx].T if flip else pair_pots_f64[e_idx]  # [a_p, a_c]
                # log_w[c, a_p, a_c] = phi[c, c_var, a_c] - j_mat[a_p, a_c]
                log_w = phi[:, c_var, :][:, None, :] - j_mat[None, :, :]
                dlog_w = dphi[:, c_var, :][:, None, :] - j_mat[None, :, :]

                m_max = np.max(log_w, axis=-1, keepdims=True)
                w_exp = np.exp(log_w - m_max)
                w_sum = np.sum(w_exp, axis=-1, keepdims=True)
                probs = w_exp / w_sum

                msg_phi = m_max[..., 0] + np.log(w_sum[..., 0])
                msg_dphi = np.sum(probs * np.where(np.isfinite(log_w), dlog_w, 0.0), axis=-1)
                phi[:, p_var, :] += msg_phi
                dphi[:, p_var, :] += msg_dphi
            else:
                _, t_idx, p_var, c1_var, c2_var, perm = step
                w_ten = np.transpose(triad_pots_f64[t_idx], axes=perm)  # [a_p, a_1, a_2]
                log_w = (
                    phi[:, c1_var, :][:, None, :, None]
                    + phi[:, c2_var, :][:, None, None, :]
                    - w_ten[None, :, :, :]
                ).reshape(m_cut, v_sz, v_sz * v_sz)
                dlog_w = (
                    dphi[:, c1_var, :][:, None, :, None]
                    + dphi[:, c2_var, :][:, None, None, :]
                    - w_ten[None, :, :, :]
                ).reshape(m_cut, v_sz, v_sz * v_sz)

                m_max = np.max(log_w, axis=-1, keepdims=True)
                w_exp = np.exp(log_w - m_max)
                w_sum = np.sum(w_exp, axis=-1, keepdims=True)
                probs = w_exp / w_sum

                msg_phi = m_max[..., 0] + np.log(w_sum[..., 0])
                msg_dphi = np.sum(probs * np.where(np.isfinite(log_w), dlog_w, 0.0), axis=-1)
                phi[:, p_var, :] += msg_phi
                dphi[:, p_var, :] += msg_dphi

        # Contract root variable
        r_var = plan.root_var
        r_phi = phi[:, r_var, :]
        r_dphi = dphi[:, r_var, :]
        r_max = np.max(r_phi, axis=-1, keepdims=True)
        r_exp = np.exp(r_phi - r_max)
        r_sum = np.sum(r_exp, axis=-1, keepdims=True)
        r_probs = r_exp / r_sum

        w_hub_f64 = self.w_hub.astype(np.float64).reshape(m_cut)
        log_z_c = (r_max[:, 0] + np.log(r_sum[:, 0])) - w_hub_f64
        dlog_z_c = np.sum(r_probs * np.where(np.isfinite(r_phi), r_dphi, 0.0), axis=-1) - w_hub_f64

        c_max = float(np.max(log_z_c))
        c_exp = np.exp(log_z_c - c_max)
        c_sum = float(np.sum(c_exp))
        c_probs = c_exp / c_sum

        log_z = c_max + math.log(c_sum)
        dlog_z = float(np.sum(c_probs * dlog_z_c))
        expected_energy = -dlog_z
        entropy_nats = log_z + expected_energy
        h_gt_bits_per_res = entropy_nats / (float(L) * LN2)

        self.log_z = float(log_z)
        self.expected_energy = float(expected_energy)
        self.h_gt_bits_per_res = float(h_gt_bits_per_res)
        if cache_messages:
            self._upward_cache = (phi, log_z_c)
        return self.log_z, self.expected_energy, self.h_gt_bits_per_res

    def _ensure_upward_cache(self) -> tuple[_FactorTreePlan, np.ndarray, np.ndarray]:
        plan = self._build_plan()
        if self._upward_cache is None:
            self.solve_exact_partition(cache_messages=True)
        assert self._upward_cache is not None
        return plan, self._upward_cache[0], self._upward_cache[1]

    def sample_sequences(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Exact vectorized zero-burn-in ancestor sampling ``S ~ P_GT(. | morph)`` -> ``uint8[N, L]``."""
        n = int(n_samples)
        L = int(self.length)
        v_sz = int(self.vocab_size)
        if n <= 0:
            return np.empty((0, L), dtype=np.uint8)

        plan, phi, log_z_c = self._ensure_upward_cache()
        m_cut = int(log_z_c.shape[0])

        # 1. Sample cutset branch c_idx for each sequence
        c_max = float(np.max(log_z_c))
        c_probs = np.exp(log_z_c - c_max)
        c_probs /= np.sum(c_probs)
        c_idx = _sample_categorical_batch(c_probs[None, :], rng, n_draws=n) if m_cut > 1 else np.zeros(n, dtype=np.int64)

        seqs = np.zeros((n, L), dtype=np.int64)
        # 2. Sample root variable S[:, root_var]
        r_var = plan.root_var
        seqs[:, r_var] = _sample_from_log_weights_2d(phi[c_idx, r_var, :], rng)

        pair_pots_f64 = self.tree_pair_potentials.astype(np.float64)
        triad_pots_f64 = self.triad_potentials.astype(np.float64)

        # 3. Forward BFS ancestor sampling from root down to leaves
        for step in plan.bfs_steps:
            if step[0] == "pair":
                _, e_idx, p_var, c_var, flip = step
                j_mat = pair_pots_f64[e_idx].T if flip else pair_pots_f64[e_idx]
                p_vals = seqs[:, p_var]
                log_w = phi[c_idx, c_var, :] - j_mat[p_vals, :]  # [N, V]
                seqs[:, c_var] = _sample_from_log_weights_2d(log_w, rng)
            else:
                _, t_idx, p_var, c1_var, c2_var, perm = step
                w_ten = np.transpose(triad_pots_f64[t_idx], axes=perm)
                p_vals = seqs[:, p_var]
                log_w2 = (
                    phi[c_idx, c1_var, :][:, :, None]
                    + phi[c_idx, c2_var, :][:, None, :]
                    - w_ten[p_vals, :, :]
                ).reshape(n, v_sz * v_sz)
                joint_idx = _sample_from_log_weights_2d(log_w2, rng)
                seqs[:, c1_var] = joint_idx // v_sz
                seqs[:, c2_var] = joint_idx % v_sz

        return seqs.astype(np.uint8)

    def evaluate_energies(self, sequences: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact float64 ``e_fold``, ``e_hotspot``, ``e_total``, and ``log_p_given_len`` for ``[N, L]``."""
        arr = np.asarray(sequences, dtype=np.int64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.length:
            raise ValueError(f"Expected sequences of shape (N, {self.length}), got {arr.shape}")

        n = arr.shape[0]
        pos_idx = np.arange(self.length, dtype=np.int64)[None, :]

        # 1. Site fields
        e_fold = np.sum(self.site_fields_fold.astype(np.float64)[pos_idx, arr], axis=1)
        e_hot = np.sum(self.site_fields_hotspot.astype(np.float64)[pos_idx, arr], axis=1)

        # 2. Pairwise tree potentials (purely part of E_fold)
        if self.tree_pair_edges.shape[0] > 0:
            u_idx = self.tree_pair_edges[:, 0].astype(np.int64)
            v_idx = self.tree_pair_edges[:, 1].astype(np.int64)
            e_idx = np.arange(self.tree_pair_edges.shape[0], dtype=np.int64)[None, :]
            su = arr[:, u_idx]  # [N, E2]
            sv = arr[:, v_idx]  # [N, E2]
            e_fold += np.sum(self.tree_pair_potentials.astype(np.float64)[e_idx, su, sv], axis=1)

        # 3. Coarse-hub shell & multi-hub potentials (part of E_fold)
        k_hub = int(self.hub_positions.shape[0])
        if k_hub > 0:
            aa_to_cls = resolve_aa_to_hub_class(self.vocab_size, self.n_hub_classes)
            c_eff = int(aa_to_cls.max()) + 1
            hub_pos = self.hub_positions.astype(np.int64)
            hub_cls = aa_to_cls[arr[:, hub_pos]]  # [N, K]

            if self.hub_shell_targets.shape[0] > 0:
                sh_h = self.hub_shell_hub_idx.astype(np.int64)
                sh_t = self.hub_shell_targets.astype(np.int64)
                sh_m = np.arange(self.hub_shell_targets.shape[0], dtype=np.int64)[None, :]
                c_at_h = hub_cls[:, sh_h]  # [N, Eh]
                s_at_t = arr[:, sh_t]      # [N, Eh]
                e_fold += np.sum(
                    self.hub_shell_potentials.astype(np.float64)[sh_m, c_at_h, s_at_t],
                    axis=1,
                )

            strides = (c_eff ** np.arange(k_hub - 1, -1, -1, dtype=np.int64))[None, :]
            flat_c = np.sum(hub_cls * strides, axis=1)
            e_fold += self.w_hub.astype(np.float64)[flat_c]
        else:
            e_fold += np.full(n, float(self.w_hub.reshape(-1)[0]), dtype=np.float64)

        # 4. 3-body epistatic hotspot triads (part of E_hotspot)
        if self.triad_nodes.shape[0] > 0:
            ta = self.triad_nodes[:, 0].astype(np.int64)
            tb = self.triad_nodes[:, 1].astype(np.int64)
            tc = self.triad_nodes[:, 2].astype(np.int64)
            t_idx = np.arange(self.triad_nodes.shape[0], dtype=np.int64)[None, :]
            e_hot += np.sum(
                self.triad_potentials.astype(np.float64)[t_idx, arr[:, ta], arr[:, tb], arr[:, tc]],
                axis=1,
            )

        e_tot = e_fold + e_hot
        log_p = -e_tot - float(self.log_z)
        nll_bpr = (-log_p) / (float(self.length) * LN2)

        if single:
            return {
                "e_fold": e_fold[0],
                "e_hotspot": e_hot[0],
                "e_total": e_tot[0],
                "log_p_given_len": log_p[0],
                "nll_bits_per_res": nll_bpr[0],
            }
        return {
            "e_fold": e_fold,
            "e_hotspot": e_hot,
            "e_total": e_tot,
            "log_p_given_len": log_p,
            "nll_bits_per_res": nll_bpr,
        }

    def enumerate_exact_distribution(self, *, max_states: int = 500_000) -> dict[str, Any]:
        """Brute-force enumerate all ``V^L`` sequences (for unit-test verification on small ``(V, L)``)."""
        total_states = int(self.vocab_size) ** int(self.length)
        if total_states > int(max_states):
            raise ValueError(
                f"V^L = {self.vocab_size}^{self.length} = {total_states} exceeds max_states={max_states}"
            )
        axes = [np.arange(self.vocab_size, dtype=np.uint8) for _ in range(self.length)]
        meshes = np.meshgrid(*axes, indexing="ij")
        all_seqs = np.stack([m.reshape(-1) for m in meshes], axis=-1)
        eval_out = self.evaluate_energies(all_seqs)
        probs = np.exp(eval_out["log_p_given_len"])
        prob_sum = float(np.sum(probs))
        emp_expected_energy = float(np.sum(probs * eval_out["e_total"]))
        emp_entropy_bpr = float(
            -np.sum(np.where(probs > 0.0, probs * np.log2(np.maximum(probs, 1e-300)), 0.0))
            / float(self.length)
        )
        return {
            "n_states": total_states,
            "all_sequences": all_seqs,
            "probs": probs,
            "prob_sum": prob_sum,
            "brute_expected_energy": emp_expected_energy,
            "brute_h_gt_bits_per_res": emp_entropy_bpr,
            "analytic_log_z": float(self.log_z),
            "analytic_expected_energy": float(self.expected_energy),
            "analytic_h_gt_bits_per_res": float(self.h_gt_bits_per_res),
        }

    def contact_map_sep24(self, *, min_sep: int = CONTACT_MIN_SEQ_SEP) -> np.ndarray:
        """Return symmetric binary ``uint8[L, L]`` 3D ``C_beta`` contact map for ``|i-j| >= min_sep``."""
        cmap = np.zeros((self.length, self.length), dtype=np.uint8)
        if self.contact_edges_sep24.shape[0] > 0:
            ii = self.contact_edges_sep24[:, 0].astype(np.int64)
            jj = self.contact_edges_sep24[:, 1].astype(np.int64)
            keep = np.abs(jj - ii) >= int(min_sep)
            ii, jj = ii[keep], jj[keep]
            cmap[ii, jj] = 1
            cmap[jj, ii] = 1
        return cmap

    def coupling_strength_matrix(self) -> np.ndarray:
        """Return symmetric ``float32[L, L]`` Frobenius norm of direct Hamiltonian couplings."""
        mat = np.zeros((self.length, self.length), dtype=np.float32)
        for e_idx in range(self.tree_pair_edges.shape[0]):
            u = int(self.tree_pair_edges[e_idx, 0])
            v = int(self.tree_pair_edges[e_idx, 1])
            j_c = self.tree_pair_potentials[e_idx].astype(np.float64)
            j_c = j_c - j_c.mean(axis=0, keepdims=True) - j_c.mean(axis=1, keepdims=True) + j_c.mean()
            norm = float(np.linalg.norm(j_c))
            mat[u, v] += norm
            mat[v, u] += norm

        for m in range(self.hub_shell_targets.shape[0]):
            u = int(self.hub_positions[int(self.hub_shell_hub_idx[m])])
            v = int(self.hub_shell_targets[m])
            j_h = self.hub_shell_potentials[m].astype(np.float64)
            j_h = j_h - j_h.mean(axis=0, keepdims=True) - j_h.mean(axis=1, keepdims=True) + j_h.mean()
            norm = float(np.linalg.norm(j_h))
            mat[u, v] += norm
            mat[v, u] += norm

        for t_idx in range(self.triad_nodes.shape[0]):
            a, b, c = (int(x) for x in self.triad_nodes[t_idx])
            w = self.triad_potentials[t_idx].astype(np.float64)
            norm = float(np.linalg.norm(w - w.mean())) / math.sqrt(float(self.vocab_size))
            for u, v in ((a, b), (a, c), (b, c)):
                mat[u, v] += norm
                mat[v, u] += norm
        return mat


def _sample_from_log_weights_2d(log_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample categorical indices ``int64[N]`` from unnormalized ``float64[N, K]`` log-weights."""
    m_max = np.max(log_w, axis=-1, keepdims=True)
    probs = np.exp(log_w - m_max)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return _sample_categorical_batch(probs, rng, n_draws=probs.shape[0])


def _sample_categorical_batch(probs: np.ndarray, rng: np.random.Generator, *, n_draws: int) -> np.ndarray:
    """Vectorized inverse-CDF categorical sampler for ``probs`` of shape ``[N, K]`` or ``[1, K]``."""
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random(int(n_draws))[:, None]
    if cdf.shape[0] == 1 and n_draws > 1:
        return np.searchsorted(cdf[0], u[:, 0], side="right").astype(np.int64)
    return np.sum(u >= cdf, axis=-1).astype(np.int64)


# --------------------------------------------------------------------------- #
# Superfamily & Ensemble Containers
# --------------------------------------------------------------------------- #


@dataclass
class HeteroFamilyHamiltonian:
    """Variable-length multi-segment superfamily ``F`` with exact mixture over indel morphs."""

    family_id: int
    family_code: str
    fold_id: int
    fold_code: str
    split_role: str  # "seen" or "unseen_fold"
    primary_regime: str
    segment_regimes: tuple[str, ...]
    morph_probs: np.ndarray  # float64[R], sums to 1.0
    morphs: tuple[HeteroMorphHamiltonian, ...]

    def __post_init__(self) -> None:
        lengths = [int(m.length) for m in self.morphs]
        if len(set(lengths)) != len(lengths):
            raise ValueError(
                f"Superfamily {self.family_code} must have strictly distinct morph lengths, got {lengths}"
            )
        p = np.asarray(self.morph_probs, dtype=np.float64)
        if p.shape != (len(self.morphs),) or abs(float(p.sum()) - 1.0) > 1e-6 or np.any(p <= 0.0):
            raise ValueError(f"Invalid morph_probs for {self.family_code}: {p}")
        self.morph_probs = p / float(p.sum())
        self._len_to_morph: dict[int, int] = {int(m.length): idx for idx, m in enumerate(self.morphs)}

    @property
    def morph_lengths(self) -> tuple[int, ...]:
        return tuple(int(m.length) for m in self.morphs)

    @property
    def mean_length(self) -> float:
        return float(sum(float(p) * float(m.length) for p, m in zip(self.morph_probs, self.morphs)))

    @property
    def h_gt_given_len_bits_per_res(self) -> float:
        """Token-weighted exact conditional sequence entropy ``H(S | F, L)`` in ``bits/res``."""
        num = sum(
            float(p) * float(m.length) * float(m.h_gt_bits_per_res)
            for p, m in zip(self.morph_probs, self.morphs)
        )
        return float(num / max(self.mean_length, 1.0))

    @property
    def h_gt_bits_per_res(self) -> float:
        """Exact marginal superfamily entropy ``H(S | F) / E[L | F]`` in ``bits/res`` (includes length bits)."""
        len_bits = float(-np.sum(self.morph_probs * np.log2(np.maximum(self.morph_probs, 1e-300))))
        seq_bits = sum(
            float(p) * float(m.length) * float(m.h_gt_bits_per_res)
            for p, m in zip(self.morph_probs, self.morphs)
        )
        return float((len_bits + seq_bits) / max(self.mean_length, 1.0))

    @property
    def mean_contact_coupling_auroc(self) -> float:
        return float(np.mean([m.contact_coupling_auroc for m in self.morphs]))

    def morph_for_length(self, seq_len: int) -> tuple[int, HeteroMorphHamiltonian]:
        idx = self._len_to_morph.get(int(seq_len))
        if idx is None:
            raise KeyError(
                f"Length {seq_len} is not in superfamily {self.family_code} morph_lengths={self.morph_lengths}"
            )
        return idx, self.morphs[idx]

    def sample_sequences(
        self,
        n_samples: int,
        rng: np.random.Generator,
    ) -> list[tuple[np.ndarray, int]]:
        """Sample ``n_samples`` exact equilibrium variable-length sequences ``(uint8[L], morph_idx)``."""
        n = int(n_samples)
        if n <= 0:
            return []
        m_choices = _sample_categorical_batch(self.morph_probs[None, :], rng, n_draws=n)
        by_morph: dict[int, np.ndarray] = {}
        cursors: dict[int, int] = {}
        for m_idx in range(len(self.morphs)):
            cnt = int(np.sum(m_choices == m_idx))
            if cnt > 0:
                by_morph[m_idx] = self.morphs[m_idx].sample_sequences(cnt, rng)
                cursors[m_idx] = 0

        out: list[tuple[np.ndarray, int]] = []
        for m_idx_raw in m_choices.tolist():
            m_i = int(m_idx_raw)
            c = cursors[m_i]
            out.append((by_morph[m_i][c].copy(), m_i))
            cursors[m_i] = c + 1
        return out

    def evaluate_sequence(self, seq: str | np.ndarray | Sequence[int]) -> dict[str, float]:
        """Return exact ``e_fold``, ``e_hotspot``, ``e_total``, ``log_p_gt``, and ``nll_bits_per_res``."""
        arr = encode_sequence_variable(seq, vocab_size=self.morphs[0].vocab_size)
        m_idx, morph = self.morph_for_length(int(arr.shape[0]))
        res = morph.evaluate_energies(arr)
        log_p_len = math.log(float(self.morph_probs[m_idx]))
        log_p_gt = float(res["log_p_given_len"]) + log_p_len
        return {
            "morph_idx": float(m_idx),
            "length": float(arr.shape[0]),
            "e_fold": float(res["e_fold"]),
            "e_hotspot": float(res["e_hotspot"]),
            "e_total": float(res["e_total"]),
            "log_p_given_len": float(res["log_p_given_len"]),
            "log_p_gt": float(log_p_gt),
            "nll_bits_per_res": float((-log_p_gt) / (float(arr.shape[0]) * LN2)),
        }

    def evaluate_mutation(
        self,
        wt_seq: str | np.ndarray | Sequence[int],
        mut_seq: str | np.ndarray | Sequence[int],
    ) -> dict[str, float]:
        """Compute exact ``ddg_fold``, ``delta_e_hotspot``, ``delta_e_total``, and ``delta_log_p_gt``."""
        wt_arr = encode_sequence_variable(wt_seq, vocab_size=self.morphs[0].vocab_size)
        mut_arr = encode_sequence_variable(mut_seq, vocab_size=self.morphs[0].vocab_size)
        if wt_arr.shape != mut_arr.shape:
            raise ValueError(
                f"Substitution mutation must preserve length: {wt_arr.shape} vs {mut_arr.shape}"
            )
        _, morph = self.morph_for_length(int(wt_arr.shape[0]))
        pair_res = morph.evaluate_energies(np.stack([wt_arr, mut_arr], axis=0))
        ddg_fold = float(pair_res["e_fold"][1] - pair_res["e_fold"][0])
        d_hot = float(pair_res["e_hotspot"][1] - pair_res["e_hotspot"][0])
        d_tot = float(pair_res["e_total"][1] - pair_res["e_total"][0])
        d_logp = float(pair_res["log_p_given_len"][1] - pair_res["log_p_given_len"][0])
        return {
            "ddg_fold": ddg_fold,
            "delta_e_hotspot": d_hot,
            "delta_e_total": d_tot,
            "delta_log_p_gt": d_logp,
        }

    def evaluate_double_mutant_epistasis(
        self,
        wt_seq: str | np.ndarray | Sequence[int],
        pos_i: int,
        mut_a: int | str,
        pos_j: int,
        mut_b: int | str,
    ) -> dict[str, float]:
        """Compute exact single- and double-mutant ``ddG_fold``, ``delta_E_hotspot``, and non-additive epistasis."""
        if int(pos_i) == int(pos_j):
            raise ValueError(f"Double mutant requires distinct positions, got pos_i=pos_j={pos_i}")
        wt_arr = encode_sequence_variable(wt_seq, vocab_size=self.morphs[0].vocab_size)
        a_id = _AA_TO_IDX[mut_a] if isinstance(mut_a, str) else int(mut_a)
        b_id = _AA_TO_IDX[mut_b] if isinstance(mut_b, str) else int(mut_b)

        s_i = wt_arr.copy()
        s_i[int(pos_i)] = np.uint8(a_id)
        s_j = wt_arr.copy()
        s_j[int(pos_j)] = np.uint8(b_id)
        s_ij = wt_arr.copy()
        s_ij[int(pos_i)] = np.uint8(a_id)
        s_ij[int(pos_j)] = np.uint8(b_id)

        _, morph = self.morph_for_length(int(wt_arr.shape[0]))
        res = morph.evaluate_energies(np.stack([wt_arr, s_i, s_j, s_ij], axis=0))
        ef = res["e_fold"]
        eh = res["e_hotspot"]
        et = res["e_total"]

        ddg_i, ddg_j, ddg_ij = float(ef[1] - ef[0]), float(ef[2] - ef[0]), float(ef[3] - ef[0])
        hot_i, hot_j, hot_ij = float(eh[1] - eh[0]), float(eh[2] - eh[0]), float(eh[3] - eh[0])
        tot_i, tot_j, tot_ij = float(et[1] - et[0]), float(et[2] - et[0]), float(et[3] - et[0])

        return {
            "ddg_fold_i": ddg_i,
            "ddg_fold_j": ddg_j,
            "ddg_fold_ij": ddg_ij,
            "epistasis_fold": ddg_ij - (ddg_i + ddg_j),
            "delta_e_hotspot_i": hot_i,
            "delta_e_hotspot_j": hot_j,
            "delta_e_hotspot_ij": hot_ij,
            "epistasis_hotspot": hot_ij - (hot_i + hot_j),
            "delta_e_total_i": tot_i,
            "delta_e_total_j": tot_j,
            "delta_e_total_ij": tot_ij,
            "epistasis_total": tot_ij - (tot_i + tot_j),
        }


# --------------------------------------------------------------------------- #
# 4-Atom (N, CA, C, O) + C_beta 3D Backbone & 5-Regime Domain Synthesis
# --------------------------------------------------------------------------- #


def _normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(nrm, eps)


def _bridge_ca_loop(
    p_start: np.ndarray,
    p_end: np.ndarray,
    n_loop: int,
    outward_dir: np.ndarray,
    rng: np.random.Generator,
    *,
    bond_len: float = CA_BOND_ANGSTROM,
) -> np.ndarray:
    """Synthesize ``n_loop`` smooth arch ``CA`` coordinates between ``p_start`` and ``p_end`` at ``3.80 A`` step."""
    n = int(n_loop)
    if n <= 0:
        return np.empty((0, 3), dtype=np.float64)

    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    chord = p1 - p0
    chord_len = float(np.linalg.norm(chord))
    target_arc = float(n + 1) * float(bond_len)

    u_dir = chord / max(chord_len, 1e-6) if chord_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w_raw = np.asarray(outward_dir, dtype=np.float64)
    w_perp = w_raw - float(np.dot(w_raw, u_dir)) * u_dir
    if float(np.linalg.norm(w_perp)) < 1e-4:
        alt = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(u_dir[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
        w_perp = alt - float(np.dot(alt, u_dir)) * u_dir
    w_hat = w_perp / max(float(np.linalg.norm(w_perp)), 1e-8)
    b_hat = _normalize_vec(np.cross(u_dir, w_hat))

    swirl = float(rng.uniform(-0.35, 0.35)) * float(bond_len)
    t_dense = np.linspace(0.0, 1.0, max(64, 12 * (n + 1)))

    def _curve_pts(height: float, ts: np.ndarray) -> np.ndarray:
        base = (1.0 - ts)[:, None] * p0[None, :] + ts[:, None] * p1[None, :]
        arch = (height * np.sin(math.pi * ts))[:, None] * w_hat[None, :]
        lat = (swirl * np.sin(2.0 * math.pi * ts))[:, None] * b_hat[None, :]
        return base + arch + lat

    lo_h, hi_h = 0.0, max(1.0, 1.5 * target_arc)
    for _ in range(16):
        mid_h = 0.5 * (lo_h + hi_h)
        pts_d = _curve_pts(mid_h, t_dense)
        arc = float(np.sum(np.linalg.norm(pts_d[1:] - pts_d[:-1], axis=-1)))
        if arc < target_arc:
            lo_h = mid_h
        else:
            hi_h = mid_h

    pts_d = _curve_pts(0.5 * (lo_h + hi_h), t_dense)
    seg_d = np.linalg.norm(pts_d[1:] - pts_d[:-1], axis=-1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
    total_s = max(float(cum_s[-1]), 1e-6)
    target_s = np.linspace(0.0, total_s, n + 2)
    chain = np.stack([np.interp(target_s, cum_s, pts_d[:, dim]) for dim in range(3)], axis=-1)
    chain[0] = p0
    chain[-1] = p1

    # Cyclic SHAKE bond-length relaxation on interior vertices 1..n
    for _ in range(12):
        for i in range(n + 1):
            diff = chain[i + 1] - chain[i]
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                diff = w_hat * 0.1
                d = float(np.linalg.norm(diff))
            err = (d - bond_len) / d
            if i == 0 and i + 1 == n + 1:
                break
            elif i == 0:
                chain[i + 1] -= err * diff
            elif i + 1 == n + 1:
                chain[i] += err * diff
            else:
                chain[i] += 0.5 * err * diff
                chain[i + 1] -= 0.5 * err * diff

    return chain[1:-1]


def build_ncaco_and_cb_from_ca(ca_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct crystallographic 4-atom ``(N, CA, C, O)`` + virtual ``C_beta`` from ``CA`` trace ``[L, 3]``."""
    ca = np.asarray(ca_xyz, dtype=np.float64)
    L = int(ca.shape[0])
    if ca.ndim != 2 or ca.shape[1] != 3 or L < 3:
        raise ValueError(f"Expected CA trace of shape (L>=3, 3), got {ca.shape}")

    u = _normalize_vec(ca[1:] - ca[:-1])  # [L-1, 3]
    u_prev = np.concatenate([u[:1], u[:-1]], axis=0)
    b_raw = np.cross(u_prev, u)
    b_norm = np.linalg.norm(b_raw, axis=-1, keepdims=True)

    # Fallback normal when three consecutive CA atoms are nearly collinear
    fallback = np.cross(u, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))
    fb_norm = np.linalg.norm(fallback, axis=-1, keepdims=True)
    fallback2 = np.cross(u, np.array([[0.0, 1.0, 0.0]], dtype=np.float64))
    fallback = np.where(fb_norm > 1e-4, fallback, fallback2)
    n_plane = _normalize_vec(np.where(b_norm > 1e-4, b_raw, fallback))
    p_plane = _normalize_vec(np.cross(n_plane, u))  # in-plane orthogonal to CA_i -> CA_{i+1}

    coords = np.zeros((L, 4, 3), dtype=np.float64)
    coords[:, 1, :] = ca

    # Trans-peptide placement: CA-C = 1.52 A, C=O = 1.23 A, C-N = 1.33 A, N-CA = 1.44 A
    coords[:-1, 2, :] = ca[:-1] + 1.43 * u + 0.52 * p_plane
    coords[:-1, 3, :] = coords[:-1, 2, :] + 0.35 * u + 1.18 * p_plane
    coords[1:, 0, :] = ca[:-1] + 2.41 * u - 0.38 * p_plane

    # Terminal N_0 and (C_{L-1}, O_{L-1})
    coords[0, 0, :] = ca[0] - 1.39 * u[0] - 0.38 * p_plane[0]
    coords[-1, 2, :] = ca[-1] + 1.43 * u[-1] + 0.52 * p_plane[-1]
    coords[-1, 3, :] = coords[-1, 2, :] + 0.35 * u[-1] + 1.18 * p_plane[-1]

    ncaco_f32 = coords.astype(np.float32)
    cb_f32, _ = compute_virtual_cb(ncaco_f32)
    return ncaco_f32, cb_f32


def _compute_continuous_burial(cb_coords: np.ndarray) -> np.ndarray:
    """Compute continuous normalized residue burial ``b_i in [0, 1]`` from 3D ``C_beta`` coordination."""
    cb = np.asarray(cb_coords, dtype=np.float64)
    L = int(cb.shape[0])
    dmat = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1)
    ii, jj = np.indices((L, L))
    nonlocal_mask = np.abs(ii - jj) >= 4
    # Smooth sigmoid coordination number around 10.0 A shell
    coord_num = np.sum(
        np.where(nonlocal_mask, 1.0 / (1.0 + np.exp((dmat - 10.0) / 1.5)), 0.0),
        axis=-1,
    )
    return np.clip(coord_num / 14.0, 0.0, 1.0).astype(np.float32)


def _synthesize_segment_blocks_and_geometry(
    blocks: Sequence[_BlockTemplate],
    block_lengths: Sequence[int],
    fam_rng: np.random.Generator,
    morph_rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize continuous ``CA`` trace ``[L, 3]`` and per-residue biophysical metadata across segments."""
    total_len = int(sum(block_lengths))
    ca_all = np.zeros((total_len, 3), dtype=np.float64)

    res_kind: list[str] = []
    res_regime_id = np.zeros(total_len, dtype=np.uint8)
    res_inward = np.zeros(total_len, dtype=np.float32)  # +1 buried core / inward, -1 exposed
    res_z_membrane = np.zeros(total_len, dtype=np.float32)
    res_cap_role = np.zeros(total_len, dtype=np.int8)   # +1 N-cap, -1 C-cap
    slim_spans: list[tuple[int, int, int]] = []         # (start, end, template_id)
    active_pocket_candidates: list[list[int]] = []      # per folded segment pocket candidate indices

    # Group blocks by segment_idx (-1 for tails/linkers, >=0 for structural segments)
    offsets = [0]
    for bl in block_lengths:
        offsets.append(offsets[-1] + int(bl))

    # Pre-synthesize each structural segment in its local coordinate frame, then place along multi-domain axis
    seg_indices: dict[int, list[int]] = {}
    for b_i, blk in enumerate(blocks):
        if blk.segment_idx >= 0:
            seg_indices.setdefault(blk.segment_idx, []).append(b_i)

    domain_cursor_x = 0.0
    domain_frames: dict[int, tuple[int, int]] = {}

    for seg_id in sorted(seg_indices.keys()):
        b_list = seg_indices[seg_id]
        regime = blocks[b_list[0]].regime
        seg_start = offsets[b_list[0]]
        seg_end = offsets[b_list[-1] + 1]
        domain_frames[seg_id] = (seg_start, seg_end)

        # Deterministic family-level geometry parameters for this segment
        seg_seed = int(fam_rng.integers(1, 2**31 - 1))
        s_rng = np.random.Generator(np.random.PCG64(seg_seed))

        elem_blocks = [b_i for b_i in b_list if blocks[b_i].kind in ("helix", "strand", "tm_helix")]
        pocket_sites: list[int] = []

        if regime == "alpha_bundle":
            n_h = len(elem_blocks)
            inter_axis = float(s_rng.uniform(11.35, 11.85))
            r_bundle = inter_axis / max(0.5, 2.0 * math.sin(math.pi / float(max(2, n_h))))
            r_helix = 2.28
            pitch = 1.51
            omega = 2.0 * math.pi / 3.6
            twist = float(s_rng.uniform(0.012, 0.025))
            base_angles = np.linspace(0.0, 2.0 * math.pi, n_h, endpoint=False) + float(s_rng.uniform(0.0, math.pi))

            for h_ord, b_i in enumerate(elem_blocks):
                st, en = offsets[b_i], offsets[b_i + 1]
                hlen = en - st
                direction = 1.0 if (h_ord % 2 == 0) else -1.0
                z_vals = direction * (np.arange(hlen, dtype=np.float64) - 0.5 * (hlen - 1)) * pitch
                ang_axis = base_angles[h_ord] + twist * z_vals
                cx = r_bundle * np.cos(ang_axis)
                cy = r_bundle * np.sin(ang_axis)
                inward_phi = ang_axis + math.pi
                phase0 = float(inward_phi[0]) - float(s_rng.uniform(-0.25, 0.25))
                theta = phase0 + direction * omega * np.arange(hlen, dtype=np.float64)

                ca_all[st:en, 0] = cx + r_helix * np.cos(theta)
                ca_all[st:en, 1] = cy + r_helix * np.sin(theta)
                ca_all[st:en, 2] = z_vals
                res_inward[st:en] = np.cos(theta - inward_phi).astype(np.float32)
                res_cap_role[st] = 1
                res_cap_role[en - 1] = -1
                # Binding cleft near upper bundle mouth
                cleft_idx = st + (2 if direction < 0 else max(0, hlen - 3))
                pocket_sites.append(int(cleft_idx))

        elif regime == "beta_barrel":
            n_s = len(elem_blocks)
            inter_strand = float(s_rng.uniform(8.10, 8.55))
            r_cyl = inter_strand / max(0.4, 2.0 * math.sin(math.pi / float(max(3, n_s))))
            dz_step = 3.45
            shear = 0.36
            # Greek-key / closure slot order so cylinder-adjacent strands span |i-j| >= 24
            if n_s == 6:
                slot_order = [0, 1, 4, 5, 2, 3]
            elif n_s == 7:
                slot_order = [0, 1, 4, 5, 6, 2, 3]
            else:
                slot_order = [0, 1, 5, 6, 7, 2, 3, 4][:n_s]
            slot_angles = np.linspace(0.0, 2.0 * math.pi, n_s, endpoint=False)

            for s_ord, b_i in enumerate(elem_blocks):
                st, en = offsets[b_i], offsets[b_i + 1]
                slen = en - st
                direction = 1.0 if (s_ord % 2 == 0) else -1.0
                k_arr = np.arange(slen, dtype=np.float64) - 0.5 * (slen - 1)
                z_vals = direction * k_arr * dz_step
                ang = slot_angles[slot_order[s_ord % len(slot_order)]] + (shear * z_vals / r_cyl)
                pleat = np.where((np.arange(slen) % 2) == 0, -0.52, 0.52)
                rad = r_cyl + pleat
                ca_all[st:en, 0] = rad * np.cos(ang)
                ca_all[st:en, 1] = rad * np.sin(ang)
                ca_all[st:en, 2] = z_vals
                res_inward[st:en] = np.where((np.arange(slen) % 2) == 0, 1.0, -1.0).astype(np.float32)
                pocket_sites.append(int(st + (slen - 2 if direction > 0 else 1)))

        elif regime == "alpha_beta_rossmann":
            strand_blocks = [b_i for b_i in b_list if blocks[b_i].kind == "strand"]
            helix_blocks = [b_i for b_i in b_list if blocks[b_i].kind == "helix"]
            n_u = len(strand_blocks)
            ross_order = [1, 0, 2, 3][:n_u] if n_u >= 3 else list(range(n_u))

            for u_idx, b_i in enumerate(strand_blocks):
                st, en = offsets[b_i], offsets[b_i + 1]
                slen = en - st
                y_pos = (float(ross_order[u_idx]) - 0.5 * (n_u - 1)) * 6.30
                k_arr = np.arange(slen, dtype=np.float64) - 0.5 * (slen - 1)
                pleat_x = np.where((np.arange(slen) % 2) == 0, -0.45, 0.45)
                ca_all[st:en, 0] = pleat_x
                ca_all[st:en, 1] = y_pos + np.where((np.arange(slen) % 2) == 0, 0.18, -0.18)
                ca_all[st:en, 2] = k_arr * 3.67
                # Central parallel beta-sheet is buried on both faces
                edge_sheet = ross_order[u_idx] in (0, n_u - 1)
                res_inward[st:en] = (0.75 if edge_sheet else 1.0)
                pocket_sites.append(int(en - 1))

            for u_idx, b_i in enumerate(helix_blocks):
                st, en = offsets[b_i], offsets[b_i + 1]
                hlen = en - st
                face_sign = 1.0 if (u_idx % 2 == 0) else -1.0
                x_c = face_sign * 9.95
                y_c = (float(u_idx) - 0.5 * max(1, len(helix_blocks) - 1)) * 7.10
                k_arr = np.arange(hlen, dtype=np.float64) - 0.5 * (hlen - 1)
                z_vals = -k_arr * 1.51  # antiparallel return helix (+z -> -z)
                inward_phi = math.pi if face_sign > 0 else 0.0
                omega = 2.0 * math.pi / 3.6
                theta = inward_phi - omega * np.arange(hlen, dtype=np.float64)
                ca_all[st:en, 0] = x_c + 2.28 * np.cos(theta)
                ca_all[st:en, 1] = y_c + 2.28 * np.sin(theta)
                ca_all[st:en, 2] = z_vals
                res_inward[st:en] = np.cos(theta - inward_phi).astype(np.float32)
                res_cap_role[st] = 1
                res_cap_role[en - 1] = -1

        elif regime == "transmembrane_helix":
            n_tm = len(elem_blocks)
            inter_tm = float(s_rng.uniform(11.15, 11.65))
            r_tm = inter_tm / max(0.5, 2.0 * math.sin(math.pi / float(max(2, n_tm))))
            r_helix = 2.28
            pitch = 1.48
            omega = 2.0 * math.pi / 3.6
            tilt = 0.08
            base_angles = np.linspace(0.0, 2.0 * math.pi, n_tm, endpoint=False) + float(s_rng.uniform(0.0, math.pi))

            for h_ord, b_i in enumerate(elem_blocks):
                st, en = offsets[b_i], offsets[b_i + 1]
                hlen = en - st
                direction = 1.0 if (h_ord % 2 == 0) else -1.0
                z_vals = direction * (np.arange(hlen, dtype=np.float64) - 0.5 * (hlen - 1)) * pitch
                ang_axis = base_angles[h_ord] + (tilt * z_vals / r_tm)
                cx = r_tm * np.cos(ang_axis)
                cy = r_tm * np.sin(ang_axis)
                inward_phi = ang_axis + math.pi
                theta = float(inward_phi[0]) + direction * omega * np.arange(hlen, dtype=np.float64)

                ca_all[st:en, 0] = cx + r_helix * np.cos(theta)
                ca_all[st:en, 1] = cy + r_helix * np.sin(theta)
                ca_all[st:en, 2] = z_vals
                res_inward[st:en] = np.cos(theta - inward_phi).astype(np.float32)
                res_z_membrane[st:en] = z_vals.astype(np.float32)
                pocket_sites.append(int(st + hlen // 2))

        else:
            # disordered_idr: persistent expanded worm-like coil with embedded SLiMs
            seg_len = seg_end - seg_start
            coil = np.zeros((seg_len, 3), dtype=np.float64)
            dir_vec = _normalize_vec(np.array([0.82, 0.38, 0.42], dtype=np.float64))
            drift = np.array([0.55, 0.15, 0.10], dtype=np.float64)
            for r_i in range(1, seg_len):
                for attempt in range(8):
                    noise = morph_rng.normal(0.0, 0.62, size=3)
                    cand_dir = _normalize_vec(0.72 * dir_vec + 0.28 * drift + noise)
                    cand_pt = coil[r_i - 1] + CA_BOND_ANGSTROM * cand_dir
                    if r_i <= 4 or attempt == 7:
                        break
                    min_d = float(np.min(np.linalg.norm(coil[: r_i - 3] - cand_pt[None, :], axis=-1)))
                    if min_d >= 7.5:
                        break
                coil[r_i] = cand_pt
                dir_vec = cand_dir
            coil -= np.mean(coil, axis=0, keepdims=True)
            ca_all[seg_start:seg_end] = coil
            res_inward[seg_start:seg_end] = -1.0

        # Bridge internal loops inside folded segments
        if regime != "disordered_idr":
            seg_center = np.mean(
                np.concatenate([ca_all[offsets[b_i] : offsets[b_i + 1]] for b_i in elem_blocks], axis=0),
                axis=0,
            )
            for b_i in b_list:
                blk = blocks[b_i]
                st, en = offsets[b_i], offsets[b_i + 1]
                if blk.kind in ("helix", "strand", "tm_helix"):
                    continue
                p_prev = ca_all[st - 1]
                p_next = ca_all[en]
                mid = 0.5 * (p_prev + p_next)
                out_vec = mid - seg_center
                if blk.kind == "tm_loop_in":
                    out_vec = np.array([out_vec[0], out_vec[1], -10.0], dtype=np.float64)
                elif blk.kind == "tm_loop_out":
                    out_vec = np.array([out_vec[0], out_vec[1], 10.0], dtype=np.float64)
                elif float(np.linalg.norm(out_vec)) < 1e-3:
                    out_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

                loop_pts = _bridge_ca_loop(p_prev, p_next, en - st, out_vec, morph_rng)
                ca_all[st:en] = loop_pts
                res_inward[st:en] = -0.8
                if blk.kind == "tm_loop_in":
                    res_z_membrane[st:en] = -18.0
                elif blk.kind == "tm_loop_out":
                    res_z_membrane[st:en] = 18.0
                elif blk.kind == "active_loop" and (en - st) >= 2:
                    pocket_sites.append(int(st + 1))

        # Orient & translate segment along multi-domain x-axis with >= 9.5 A bounding-box clearance
        seg_pts = ca_all[seg_start:seg_end]
        if seg_id > 0 and float(seg_pts[0, 0]) > 0.5 * float(np.min(seg_pts[:, 0]) + np.max(seg_pts[:, 0])):
            # Proper 180-deg SO(3) rotation around z-axis (det = +1) so N-terminus faces preceding domain
            seg_pts[:, 0] = -seg_pts[:, 0]
            seg_pts[:, 1] = -seg_pts[:, 1]
        min_x = float(np.min(seg_pts[:, 0]))
        ca_all[seg_start:seg_end, 0] += domain_cursor_x - min_x
        if seg_id > 0:
            prev_end = domain_frames[seg_id - 1][1]
            yz_shift = ca_all[prev_end - 1, 1:3] - ca_all[seg_start, 1:3]
            ca_all[seg_start:seg_end, 1:3] += yz_shift[None, :]
        max_x = float(np.max(ca_all[seg_start:seg_end, 0]))
        domain_cursor_x = max_x + 9.5

        if regime != "disordered_idr" and len(pocket_sites) >= 3:
            active_pocket_candidates.append(pocket_sites)

    # Record block metadata & bridge N-tail, inter-domain linkers, and C-tail
    for b_i, blk in enumerate(blocks):
        st, en = offsets[b_i], offsets[b_i + 1]
        reg_id = REGIME_TO_ID[blk.regime]
        res_regime_id[st:en] = np.uint8(reg_id)
        for _ in range(en - st):
            res_kind.append(blk.kind)
        if blk.kind == "idr_slim":
            slim_spans.append((st, en, blk.meta_index))

        if blk.segment_idx < 0:
            res_inward[st:en] = -1.0
            if st == 0:
                # N-terminal tail extending backward from ca_all[en]
                anchor = ca_all[en]
                tan = _normalize_vec(ca_all[en] - ca_all[min(total_len - 1, en + 1)])
                for k in range(en - 1, -1, -1):
                    step_dir = _normalize_vec(tan + np.array([-0.4, 0.25 * ((k % 2) * 2 - 1), 0.2]))
                    ca_all[k] = anchor + CA_BOND_ANGSTROM * step_dir
                    anchor = ca_all[k]
            elif en == total_len:
                # C-terminal tail extending forward from ca_all[st - 1]
                anchor = ca_all[st - 1]
                tan = _normalize_vec(ca_all[st - 1] - ca_all[max(0, st - 2)])
                for k in range(st, en):
                    step_dir = _normalize_vec(tan + np.array([0.4, 0.25 * ((k % 2) * 2 - 1), -0.2]))
                    ca_all[k] = anchor + CA_BOND_ANGSTROM * step_dir
                    anchor = ca_all[k]
            else:
                # Flexible inter-domain linker bridging ca_all[st - 1] -> ca_all[en]
                p_prev = ca_all[st - 1]
                p_next = ca_all[en]
                max_reach = 0.80 * float(en - st + 1) * CA_BOND_ANGSTROM
                gap_vec = p_next - p_prev
                gap_d = float(np.linalg.norm(gap_vec))
                if gap_d > max_reach:
                    # First align y/z, preserving >= 8.8 A x-separation between domains
                    ca_all[en:, 1:3] -= gap_vec[None, 1:3]
                    rem_dx = float(ca_all[en, 0] - p_prev[0])
                    if rem_dx > max_reach:
                        max_x_prev = float(np.max(ca_all[:st, 0]))
                        min_x_next = float(np.min(ca_all[en:, 0]))
                        allowed_x_pull = max(0.0, min_x_next - (max_x_prev + 8.8))
                        ca_all[en:, 0] -= min(allowed_x_pull, rem_dx - max_reach)
                    p_next = ca_all[en]
                out_dir = np.array([0.0, 1.0 if (b_i % 2 == 0) else -1.0, 0.6], dtype=np.float64)
                ca_all[st:en] = _bridge_ca_loop(p_prev, p_next, en - st, out_dir, morph_rng)

    # Center entire multi-domain chain at the origin
    ca_all -= np.mean(ca_all, axis=0, keepdims=True)
    meta = {
        "res_kind": res_kind,
        "res_regime_id": res_regime_id,
        "res_inward": res_inward,
        "res_z_membrane": res_z_membrane,
        "res_cap_role": res_cap_role,
        "slim_spans": slim_spans,
        "active_pocket_candidates": active_pocket_candidates,
    }
    return ca_all, meta


# --------------------------------------------------------------------------- #
# Biophysical Potential & Factor-Tree + Hub-Cutset Parameterization
# --------------------------------------------------------------------------- #


def _center_matrix_2d(mat: np.ndarray) -> np.ndarray:
    m = mat.astype(np.float64, copy=True)
    m -= m.mean()
    m -= m.mean(axis=0, keepdims=True)
    m -= m.mean(axis=1, keepdims=True)
    m -= m.mean()
    return m.astype(np.float32)


def _build_morph_hamiltonian_from_geometry(
    ca_xyz: np.ndarray,
    meta: Mapping[str, Any],
    cfg: HeteroBenchmarkConfig,
    fam_rng: np.random.Generator,
    *,
    family_site_conservation: np.ndarray,
    family_triad_motifs: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]],
) -> HeteroMorphHamiltonian:
    """Construct exact ``HeteroMorphHamiltonian`` from synthesized ``CA`` trace and regime metadata."""
    L = int(ca_xyz.shape[0])
    v_sz = int(cfg.vocab_size)
    coords_ncaco, cb_coords = build_ncaco_and_cb_from_ca(ca_xyz)
    burial = _compute_continuous_burial(cb_coords)
    cb_valid = np.ones(L, dtype=np.bool_)
    z1_3di = encode_3di_sequence(discretize_local_3di_fallback(cb_coords, cb_valid))

    res_kind: list[str] = list(meta["res_kind"])
    res_regime_id: np.ndarray = np.asarray(meta["res_regime_id"], dtype=np.uint8)
    res_inward: np.ndarray = np.asarray(meta["res_inward"], dtype=np.float32)
    res_z_mem: np.ndarray = np.asarray(meta["res_z_membrane"], dtype=np.float32)
    res_cap: np.ndarray = np.asarray(meta["res_cap_role"], dtype=np.int8)

    # 1. Compute 3D long-range (|i-j| >= min_sep, d_CB < cutoff) contacts
    dmat = np.linalg.norm(cb_coords[:, None, :].astype(np.float64) - cb_coords[None, :, :].astype(np.float64), axis=-1)
    ii_u, jj_u = np.triu_indices(L, k=int(cfg.contact_min_seq_sep))
    c_mask = dmat[ii_u, jj_u] < float(cfg.contact_cutoff_angstrom)
    contact_ii = ii_u[c_mask]
    contact_jj = jj_u[c_mask]
    contact_dists = dmat[contact_ii, contact_jj]
    if contact_ii.size > 0:
        order_c = np.argsort(contact_dists)
        contact_edges_sep24 = np.stack([contact_ii[order_c], contact_jj[order_c]], axis=-1).astype(np.int16)
        contact_dists_sorted = contact_dists[order_c]
    else:
        contact_edges_sep24 = np.empty((0, 2), dtype=np.int16)
        contact_dists_sorted = np.empty((0,), dtype=np.float64)

    # 2. Construct 1-body biophysical site fields h_fold[i, a] (lower energy = favored)
    h_fold = (0.35 * family_site_conservation[:L, :v_sz]).astype(np.float64)
    f_scale = float(cfg.field_scale)

    if v_sz == VOCAB_AA:
        for i in range(L):
            reg = ID_TO_REGIME[int(res_regime_id[i])]
            knd = res_kind[i]
            inw = float(res_inward[i])
            b_val = float(burial[i])

            if knd in ("linker", "tail"):
                h_fold[i, _AA_IDR_ENRICHED] -= 0.70 * f_scale
                h_fold[i, _AA_IDR_DEPLETED] += 1.25 * f_scale
                continue

            if reg == "alpha_bundle":
                if knd == "helix":
                    if inw > 0.25:  # heptad a/d buried core
                        h_fold[i, _AA_HYDROPHOBIC_CORE] -= (1.45 + 0.55 * b_val) * f_scale
                        h_fold[i, _AA_ALL_CHARGED_POLAR] += 1.85 * f_scale
                        h_fold[i, _AA_HELIX_BREAKER] += 2.20 * f_scale
                    else:
                        h_fold[i, _AA_HELIX_POLAR] -= 1.05 * f_scale
                        h_fold[i, _AA_HELIX_BREAKER] += 2.10 * f_scale
                        h_fold[i, _AA_AROMATIC_BELT] += 0.95 * f_scale
                    if res_cap[i] == 1:
                        h_fold[i, _AA_NCAP] -= 1.55 * f_scale
                    elif res_cap[i] == -1:
                        h_fold[i, _AA_CCAP] -= 1.45 * f_scale
                else:
                    h_fold[i, _AA_BETA_TURN] -= 1.15 * f_scale
                    h_fold[i, _AA_HYDROPHOBIC_CORE] += 0.85 * f_scale

            elif reg == "beta_barrel":
                if knd == "strand":
                    if inw > 0.0:  # inward barrel face
                        h_fold[i, _AA_BETA_BRANCHED_AROM] -= (1.40 + 0.45 * b_val) * f_scale
                        h_fold[i, _AA_ALL_CHARGED_POLAR] += 1.55 * f_scale
                    else:  # outward solvent face
                        h_fold[i, _AA_BETA_SURFACE] -= 1.15 * f_scale
                        h_fold[i, _aa_indices("FILMV")] += 1.05 * f_scale
                    h_fold[i, _AA_TO_IDX["P"]] += 2.30 * f_scale
                else:
                    h_fold[i, _AA_BETA_TURN] -= 1.65 * f_scale
                    h_fold[i, _aa_indices("FILVW")] += 1.35 * f_scale

            elif reg == "alpha_beta_rossmann":
                if knd == "strand":
                    # Deeply buried double-sided parallel beta-sheet core
                    h_fold[i, _aa_indices("VILFAC")] -= (1.55 + 0.45 * b_val) * f_scale
                    h_fold[i, _AA_ALL_CHARGED_POLAR] += 1.80 * f_scale
                    h_fold[i, _AA_HELIX_BREAKER] += 2.00 * f_scale
                elif knd == "helix":
                    if inw > 0.20:
                        h_fold[i, _AA_HYDROPHOBIC_CORE] -= 1.30 * f_scale
                        h_fold[i, _AA_ALL_CHARGED_POLAR] += 1.40 * f_scale
                    else:
                        h_fold[i, _AA_HELIX_POLAR] -= 1.00 * f_scale
                    h_fold[i, _AA_HELIX_BREAKER] += 1.95 * f_scale
                elif knd == "active_loop":
                    h_fold[i, _AA_ROSSMANN_LOOP] -= 1.45 * f_scale
                else:
                    h_fold[i, _AA_BETA_TURN] -= 1.20 * f_scale

            elif reg == "transmembrane_helix":
                z_m = float(res_z_mem[i])
                if knd == "tm_helix":
                    if abs(z_m) < 10.5:
                        h_fold[i, _AA_TM_APOLAR] -= 1.75 * f_scale
                        h_fold[i, _AA_SMALL_PACK] -= 0.45 * f_scale
                        h_fold[i, _AA_ALL_CHARGED_POLAR] += 2.65 * f_scale
                        h_fold[i, _AA_TO_IDX["P"]] += 1.95 * f_scale
                    else:
                        # Interfacial aromatic belt (W/Y)
                        h_fold[i, _AA_AROMATIC_BELT] -= 2.15 * f_scale
                        h_fold[i, _AA_TM_APOLAR] -= 0.70 * f_scale
                elif knd == "tm_loop_in":
                    # Positive-inside rule (K/R anchor)
                    h_fold[i, _AA_POS_CHARGED] -= 1.95 * f_scale
                    h_fold[i, _AA_TM_APOLAR] += 1.30 * f_scale
                else:
                    h_fold[i, _aa_indices("DENSTGQ")] -= 1.15 * f_scale
                    h_fold[i, _AA_TM_APOLAR] += 1.20 * f_scale

            else:  # disordered_idr
                h_fold[i, _AA_IDR_ENRICHED] -= 0.95 * f_scale
                h_fold[i, _AA_IDR_DEPLETED] += 1.95 * f_scale

        # Apply conserved 4-7 residue SLiMs inside disordered_idr segments
        for st_s, en_s, tmpl_id in meta["slim_spans"]:
            tmpl = _SLIM_TEMPLATES[int(tmpl_id) % len(_SLIM_TEMPLATES)]
            for off, allowed_chars in enumerate(tmpl[: max(0, en_s - st_s)]):
                pos = st_s + off
                h_fold[pos, :] += 1.20 * f_scale
                h_fold[pos, _aa_indices(allowed_chars)] -= 3.10 * f_scale

    h_fold -= np.mean(h_fold, axis=-1, keepdims=True)

    # 3. Select sparse functional hotspot triads (1-2 disjoint triads -> 3-6 sites per folded domain)
    h_hot = np.zeros((L, v_sz), dtype=np.float64)
    triad_nodes_list: list[tuple[int, int, int]] = []
    triad_pots_list: list[np.ndarray] = []
    used_hotspot_sites: set[int] = set()
    uf = _UnionFind(L)

    hot_scale = float(cfg.hotspot_scale)
    for dom_idx, pocket_cands in enumerate(meta["active_pocket_candidates"]):
        uniq_cands = [int(p) for p in dict.fromkeys(pocket_cands) if 0 <= int(p) < L and int(p) not in used_hotspot_sites]
        if len(uniq_cands) < 3:
            continue
        # Rank candidates by proximity to pocket centroid in 3D so hotspot triad meets in space
        pts = cb_coords[uniq_cands].astype(np.float64)
        centroid = np.mean(pts, axis=0, keepdims=True)
        d_cent = np.linalg.norm(pts - centroid, axis=-1)
        ordered_cands = [uniq_cands[i] for i in np.argsort(d_cent).tolist()]

        n_triads_dom = 2 if len(ordered_cands) >= 6 else 1
        for t_sub in range(n_triads_dom):
            triple = ordered_cands[3 * t_sub : 3 * (t_sub + 1)]
            if len(triple) < 3:
                break
            a_p, b_p, c_p = sorted(triple)
            if any(x in used_hotspot_sites for x in (a_p, b_p, c_p)):
                continue
            used_hotspot_sites.update((a_p, b_p, c_p))
            uf.union(a_p, b_p)
            uf.union(a_p, c_p)
            triad_nodes_list.append((a_p, b_p, c_p))

            wt_trip, rescue_trip = family_triad_motifs[(dom_idx + t_sub) % len(family_triad_motifs)]
            w1, w2, w3 = (int(x) % v_sz for x in wt_trip)
            r1, r2, r3 = (int(x) % v_sz for x in rescue_trip)

            # 1-body hotspot conservation preference
            for pos_r, w_aa, r_aa in ((a_p, w1, r1), (b_p, w2, r2), (c_p, w3, r3)):
                h_hot[pos_r, w_aa] -= 1.15 * hot_scale
                if r_aa != w_aa:
                    h_hot[pos_r, r_aa] -= 0.45 * hot_scale

            # 3-body non-additive cooperative & reciprocal-sign-epistasis tensor
            w_ten = np.zeros((v_sz, v_sz, v_sz), dtype=np.float64)
            w_ten[w1, w2, w3] -= 4.20 * hot_scale
            w_ten[r1, r2, r3] -= 3.75 * hot_scale
            # Deleterious single-swap intermediates -> strong positive reciprocal epistasis
            if r1 != w1:
                w_ten[r1, w2, w3] += 2.40 * hot_scale
            if r2 != w2:
                w_ten[w1, r2, w3] += 2.40 * hot_scale
            triad_pots_list.append(w_ten.astype(np.float32))

    # 4. Build pairwise couplings: prioritize 3D long-range (|i-j| >= 24) contacts into tree + greedy hub cover!
    tree_edges_list: list[tuple[int, int]] = []
    tree_pots_list: list[np.ndarray] = []
    deferred_contacts: list[tuple[int, int, float]] = []

    # Reserve ~44% of tree edges for characteristic local secondary-structure grammar
    max_tree_lr = max(12, int(0.56 * float(L)))
    c_scale = float(cfg.contact_coupling_scale)

    for c_idx in range(contact_edges_sep24.shape[0]):
        u = int(contact_edges_sep24[c_idx, 0])
        v = int(contact_edges_sep24[c_idx, 1])
        dist = float(contact_dists_sorted[c_idx])
        if len(tree_edges_list) < max_tree_lr and not uf.connected(u, v):
            uf.union(u, v)
            tree_edges_list.append((u, v))
            j_lr = _make_long_range_contact_matrix(
                v_sz,
                reg_u=ID_TO_REGIME[int(res_regime_id[u])],
                reg_v=ID_TO_REGIME[int(res_regime_id[v])],
                dist_angstrom=dist,
                scale=c_scale,
                rng=fam_rng,
            )
            tree_pots_list.append(j_lr)
        else:
            deferred_contacts.append((u, v, dist))

    # Greedy vertex-cover hubs on deferred cyclic 3D long-range contacts
    aa_to_cls = resolve_aa_to_hub_class(v_sz, cfg.n_hub_classes)
    c_eff = int(aa_to_cls.max()) + 1
    hub_positions_list: list[int] = []
    hub_shell_h_list: list[int] = []
    hub_shell_t_list: list[int] = []
    hub_shell_pot_list: list[np.ndarray] = []

    rem_contacts = list(deferred_contacts)
    max_hubs = int(cfg.max_hubs_per_morph)
    for _ in range(max_hubs):
        if not rem_contacts:
            break
        deg_cnt: Counter[int] = Counter()
        for u, v, _ in rem_contacts:
            if u not in hub_positions_list:
                deg_cnt[u] += 1
            if v not in hub_positions_list:
                deg_cnt[v] += 1
        if not deg_cnt:
            break
        best_hub, best_deg = deg_cnt.most_common(1)[0]
        if best_deg <= 0:
            break
        h_idx = len(hub_positions_list)
        hub_positions_list.append(int(best_hub))

        still_rem: list[tuple[int, int, float]] = []
        for u, v, dist in rem_contacts:
            if u == best_hub or v == best_hub:
                tgt = v if u == best_hub else u
                j_hub = _make_hub_shell_matrix(
                    c_eff,
                    v_sz,
                    aa_to_cls,
                    reg_hub=ID_TO_REGIME[int(res_regime_id[best_hub])],
                    dist_angstrom=dist,
                    scale=c_scale,
                    rng=fam_rng,
                )
                hub_shell_h_list.append(h_idx)
                hub_shell_t_list.append(int(tgt))
                hub_shell_pot_list.append(j_hub)
            else:
                still_rem.append((u, v, dist))
        rem_contacts = still_rem

    k_hub = len(hub_positions_list)
    m_cut = (c_eff ** k_hub) if k_hub > 0 else 1
    if k_hub >= 2:
        w_hub = (0.35 * c_scale * fam_rng.standard_normal(m_cut)).astype(np.float32)
        w_hub -= float(np.mean(w_hub))
    else:
        w_hub = np.zeros(m_cut, dtype=np.float32)

    # 5. Add regime-characteristic local couplings (i->i+4, i+3, i+2, i+1) into remaining tree slots
    local_candidates: list[tuple[int, int, str, str]] = []
    # High-priority conserved SLiM internal chains
    for st_s, en_s, _ in meta["slim_spans"]:
        for pos in range(st_s, max(st_s, en_s - 1)):
            local_candidates.append((pos, pos + 1, "disordered_idr", "slim"))

    for i in range(L):
        reg = ID_TO_REGIME[int(res_regime_id[i])]
        knd = res_kind[i]
        if reg in ("alpha_bundle", "transmembrane_helix") and knd in ("helix", "tm_helix"):
            if i + 4 < L and res_kind[i + 4] == knd:
                local_candidates.append((i, i + 4, reg, "helix_hbond4"))
            if i + 3 < L and res_kind[i + 3] == knd:
                local_candidates.append((i, i + 3, reg, "helix_hbond3"))
        elif reg == "beta_barrel" and knd == "strand":
            if i + 2 < L and res_kind[i + 2] == "strand":
                local_candidates.append((i, i + 2, reg, "strand_alt2"))
        elif reg == "alpha_beta_rossmann":
            if knd == "helix" and i + 4 < L and res_kind[i + 4] == "helix":
                local_candidates.append((i, i + 4, reg, "helix_hbond4"))
            elif knd == "strand" and i + 2 < L and res_kind[i + 2] == "strand":
                local_candidates.append((i, i + 2, reg, "rossmann_strand2"))
        elif reg == "disordered_idr":
            if i + 2 < L and ID_TO_REGIME[int(res_regime_id[i + 2])] == "disordered_idr":
                local_candidates.append((i, i + 2, reg, "idr_charge2"))

    # Backbone i -> i+1 connectors last so the entire chain is 100% connected as one tree
    for i in range(L - 1):
        local_candidates.append((i, i + 1, ID_TO_REGIME[int(res_regime_id[i])], "backbone1"))

    loc_scale = float(cfg.local_coupling_scale)
    for u, v, reg, mode in local_candidates:
        if uf.n_components <= 1:
            break
        if not uf.connected(u, v):
            uf.union(u, v)
            tree_edges_list.append((u, v))
            tree_pots_list.append(_make_local_coupling_matrix(v_sz, reg=reg, mode=mode, scale=loc_scale, rng=fam_rng))

    if uf.n_components != 1:
        raise RuntimeError(f"Failed to connect factor tree: {uf.n_components} components remain")

    morph = HeteroMorphHamiltonian(
        length=L,
        vocab_size=v_sz,
        n_hub_classes=int(cfg.n_hub_classes),
        site_fields_fold=h_fold.astype(np.float32),
        site_fields_hotspot=h_hot.astype(np.float32),
        tree_pair_edges=(
            np.asarray(tree_edges_list, dtype=np.int16)
            if tree_edges_list
            else np.empty((0, 2), dtype=np.int16)
        ),
        tree_pair_potentials=(
            np.stack(tree_pots_list, axis=0).astype(np.float32)
            if tree_pots_list
            else np.empty((0, v_sz, v_sz), dtype=np.float32)
        ),
        triad_nodes=(
            np.asarray(triad_nodes_list, dtype=np.int16)
            if triad_nodes_list
            else np.empty((0, 3), dtype=np.int16)
        ),
        triad_potentials=(
            np.stack(triad_pots_list, axis=0).astype(np.float32)
            if triad_pots_list
            else np.empty((0, v_sz, v_sz, v_sz), dtype=np.float32)
        ),
        hotspot_positions=np.asarray(sorted(used_hotspot_sites), dtype=np.int16),
        hub_positions=np.asarray(hub_positions_list, dtype=np.int16),
        hub_shell_hub_idx=np.asarray(hub_shell_h_list, dtype=np.int16),
        hub_shell_targets=np.asarray(hub_shell_t_list, dtype=np.int16),
        hub_shell_potentials=(
            np.stack(hub_shell_pot_list, axis=0).astype(np.float32)
            if hub_shell_pot_list
            else np.empty((0, c_eff, v_sz), dtype=np.float32)
        ),
        w_hub=w_hub,
        coords_ncaco=coords_ncaco,
        cb_coords=cb_coords,
        burial=burial,
        z1_3di=z1_3di,
        ss_regime_ids=res_regime_id,
        contact_edges_sep24=contact_edges_sep24,
    )

    morph.solve_exact_partition(cache_messages=False)
    morph.contact_coupling_auroc = compute_contact_coupling_alignment_auroc(
        morph, min_sep=int(cfg.contact_min_seq_sep)
    )
    return morph


def _make_long_range_contact_matrix(
    vocab_size: int,
    *,
    reg_u: str,
    reg_v: str,
    dist_angstrom: float,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create full ``V x V`` 3D contact coupling matrix weighted by ``< 8.0 A`` proximity."""
    dist_w = max(0.35, min(1.35, (8.4 - float(dist_angstrom)) / 3.2)) * float(scale)
    j = 0.22 * rng.standard_normal((vocab_size, vocab_size))
    if vocab_size == VOCAB_AA:
        if "transmembrane_helix" in (reg_u, reg_v):
            # GxxxG / small-residue groove-ridge & apolar packing
            j[np.ix_(_AA_SMALL_PACK, _AA_SMALL_PACK)] -= 1.45
            j[np.ix_(_AA_SMALL_PACK, _AA_TM_APOLAR)] -= 0.75
            j[np.ix_(_AA_TM_APOLAR, _AA_SMALL_PACK)] -= 0.75
            j[np.ix_(_AA_ALL_CHARGED_POLAR, _AA_TM_APOLAR)] += 1.20
        elif "beta_barrel" in (reg_u, reg_v):
            # Cross-strand aromatic / beta-branched pairing & outward ion-pair ladders
            j[np.ix_(_AA_BETA_BRANCHED_AROM, _AA_BETA_BRANCHED_AROM)] -= 1.05
            j[np.ix_(_AA_POS_CHARGED, _AA_NEG_CHARGED)] -= 1.25
            j[np.ix_(_AA_NEG_CHARGED, _AA_POS_CHARGED)] -= 1.25
            j[np.ix_(_AA_POS_CHARGED, _AA_POS_CHARGED)] += 1.35
            j[np.ix_(_AA_NEG_CHARGED, _AA_NEG_CHARGED)] += 1.35
        else:
            # Globular hydrophobic core steric complementarity + salt-bridge complementarity
            bulky = _aa_indices("FILWY")
            compact = _aa_indices("AVILM")
            j[np.ix_(bulky, compact)] -= 1.10
            j[np.ix_(compact, bulky)] -= 1.10
            j[np.ix_(bulky, bulky)] += 0.45  # steric overpacking penalty
            j[np.ix_(_AA_POS_CHARGED, _AA_NEG_CHARGED)] -= 1.30
            j[np.ix_(_AA_NEG_CHARGED, _AA_POS_CHARGED)] -= 1.30
            j[np.ix_(_AA_POS_CHARGED, _AA_POS_CHARGED)] += 1.30
            j[np.ix_(_AA_NEG_CHARGED, _AA_NEG_CHARGED)] += 1.30
    return _center_matrix_2d(j * dist_w)


def _make_hub_shell_matrix(
    n_classes: int,
    vocab_size: int,
    aa_to_cls: np.ndarray,
    *,
    reg_hub: str,
    dist_angstrom: float,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create ``[C, V]`` coarse-hub to distal-shell 3D contact coupling matrix."""
    dist_w = max(0.35, min(1.25, (8.4 - float(dist_angstrom)) / 3.4)) * float(scale)
    j = 0.20 * rng.standard_normal((n_classes, vocab_size))
    for c_i in range(n_classes):
        same_mask = aa_to_cls == c_i
        if c_i == 0:  # hydrophobic hub prefers hydrophobic shell
            j[c_i, same_mask] -= 0.95
            j[c_i, ~same_mask] += 0.45
        elif c_i == n_classes - 1:  # ionizable hub prefers polar/opposite-charge complementarity
            if vocab_size == VOCAB_AA and reg_hub != "transmembrane_helix":
                j[c_i, _AA_ALL_CHARGED_POLAR] -= 0.85
                j[c_i, _AA_HYDROPHOBIC_CORE] += 0.55
            else:
                j[c_i, same_mask] -= 0.70
        else:
            j[c_i, same_mask] -= 0.65
    j -= j.mean(axis=0, keepdims=True)
    j -= j.mean(axis=1, keepdims=True)
    return (j * dist_w).astype(np.float32)


def _make_local_coupling_matrix(
    vocab_size: int,
    *,
    reg: str,
    mode: str,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create regime-specific local sequence coupling ``V x V`` (period-3.6, period-2, GxxxG, IDR, SLiM)."""
    j = 0.14 * rng.standard_normal((vocab_size, vocab_size))
    if vocab_size == VOCAB_AA:
        if mode in ("helix_hbond4", "helix_hbond3"):
            if reg == "transmembrane_helix" and mode == "helix_hbond4":
                # GxxxG / AxxxA TM helix-dimerization motif at i -> i+4
                j[np.ix_(_AA_SMALL_PACK, _AA_SMALL_PACK)] -= 1.55
                j[np.ix_(_AA_TM_APOLAR, _AA_TM_APOLAR)] -= 0.55
            else:
                # Intra-helical i -> i+3 / i+4 salt-bridge & hydrophobic-ridge cooperativity
                j[np.ix_(_AA_POS_CHARGED, _AA_NEG_CHARGED)] -= 1.05
                j[np.ix_(_AA_NEG_CHARGED, _AA_POS_CHARGED)] -= 1.05
                j[np.ix_(_AA_HYDROPHOBIC_CORE, _AA_HYDROPHOBIC_CORE)] -= 0.75
                j[:, _AA_HELIX_BREAKER] += 0.95
        elif mode == "strand_alt2":
            # Period-2 inside/outside beta-strand in-phase register
            j[np.ix_(_AA_BETA_BRANCHED_AROM, _AA_BETA_BRANCHED_AROM)] -= 1.05
            j[np.ix_(_AA_BETA_SURFACE, _AA_BETA_SURFACE)] -= 0.85
            j[np.ix_(_AA_BETA_BRANCHED_AROM, _AA_ALL_CHARGED_POLAR)] += 0.95
            j[np.ix_(_AA_ALL_CHARGED_POLAR, _AA_BETA_BRANCHED_AROM)] += 0.95
        elif mode == "rossmann_strand2":
            j[np.ix_(_aa_indices("VILFAC"), _aa_indices("VILFAC"))] -= 0.90
        elif mode == "idr_charge2":
            # Polyampholyte charge blockiness & proline local persistence
            j[np.ix_(_AA_POS_CHARGED, _AA_POS_CHARGED)] -= 0.95
            j[np.ix_(_AA_NEG_CHARGED, _AA_NEG_CHARGED)] -= 0.95
            p_set = _aa_indices("PSQ")
            j[np.ix_(p_set, p_set)] -= 0.80
        elif mode == "slim":
            j -= 0.45 * np.eye(vocab_size)
        else:  # backbone1
            if reg == "beta_barrel":
                # Anti-phase polarity flip across consecutive strand residues i -> i+1
                j[np.ix_(_AA_BETA_BRANCHED_AROM, _AA_BETA_SURFACE)] -= 0.55
                j[np.ix_(_AA_BETA_SURFACE, _AA_BETA_BRANCHED_AROM)] -= 0.55
            elif reg == "disordered_idr":
                j[np.ix_(_AA_POS_CHARGED, _AA_POS_CHARGED)] -= 0.65
                j[np.ix_(_AA_NEG_CHARGED, _AA_NEG_CHARGED)] -= 0.65
            # Universal steric proline-proline / bulky clash moderation
            j[_AA_TO_IDX["P"], _AA_TO_IDX["P"]] += 0.40
    return _center_matrix_2d(j * float(scale))


def compute_contact_coupling_alignment_auroc(
    morph: HeteroMorphHamiltonian,
    *,
    min_sep: int = CONTACT_MIN_SEQ_SEP,
) -> float:
    """Compute AUROC between Hamiltonian coupling norms ``||J_{ij}||_F`` and ``< 8 A`` 3D contacts at ``|i-j| >= 24``."""
    L = int(morph.length)
    if L <= int(min_sep):
        return 1.0
    ii, jj = np.triu_indices(L, k=int(min_sep))
    cmap = morph.contact_map_sep24(min_sep=min_sep)
    labels = cmap[ii, jj]
    n_pos = int(np.sum(labels == 1))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 1.0
    scores = morph.coupling_strength_matrix()[ii, jj]
    return float(binary_auroc(scores, labels))


# --------------------------------------------------------------------------- #
# Superfamily Architecture & Ensemble Builder + CSR Serialization
# --------------------------------------------------------------------------- #


def _build_domain_block_templates(
    regime: str,
    segment_idx: int,
    target_dom_len: int,
    rng: np.random.Generator,
) -> list[_BlockTemplate]:
    """Sample secondary-structure block decomposition for one structural segment of ``regime``."""
    blocks: list[_BlockTemplate] = []
    if regime == "alpha_bundle":
        n_h = 3 if target_dom_len < 105 else 4
        loop_len = int(rng.integers(5, 8))
        h_len = max(18, min(28, (target_dom_len - (n_h - 1) * loop_len) // n_h))
        for h in range(n_h):
            blocks.append(_BlockTemplate("helix", regime, h_len, False, segment_idx, h))
            if h + 1 < n_h:
                blocks.append(_BlockTemplate("turn", regime, loop_len, True, segment_idx, h))

    elif regime == "beta_barrel":
        n_s = 6 if target_dom_len < 110 else (7 if target_dom_len < 135 else 8)
        turn_len = int(rng.integers(5, 7))
        s_len = max(9, min(14, (target_dom_len - (n_s - 1) * turn_len) // n_s))
        for s in range(n_s):
            blocks.append(_BlockTemplate("strand", regime, s_len, False, segment_idx, s))
            if s + 1 < n_s:
                blocks.append(_BlockTemplate("turn", regime, turn_len, True, segment_idx, s))

    elif regime == "alpha_beta_rossmann":
        n_u = 3 if target_dom_len < 120 else 4
        s_len = max(7, min(9, target_dom_len // (4 * n_u)))
        act_loop = int(rng.integers(5, 7))
        ret_loop = int(rng.integers(5, 7))
        used_non_h = n_u * (s_len + act_loop) + (n_u - 1) * ret_loop
        h_len = max(12, min(18, max(12, (target_dom_len - used_non_h) // n_u)))
        for u in range(n_u):
            blocks.append(_BlockTemplate("strand", regime, s_len, False, segment_idx, u))
            blocks.append(_BlockTemplate("active_loop", regime, act_loop, True, segment_idx, u))
            blocks.append(_BlockTemplate("helix", regime, h_len, False, segment_idx, u))
            if u + 1 < n_u:
                blocks.append(_BlockTemplate("turn", regime, ret_loop, True, segment_idx, u))

    elif regime == "transmembrane_helix":
        n_tm = 3 if target_dom_len < 110 else 4
        tm_len = int(rng.integers(19, 24))
        loop_len = max(6, min(10, (target_dom_len - n_tm * tm_len) // max(1, n_tm - 1)))
        for h in range(n_tm):
            blocks.append(_BlockTemplate("tm_helix", regime, tm_len, False, segment_idx, h))
            if h + 1 < n_tm:
                l_kind = "tm_loop_in" if (h % 2 == 0) else "tm_loop_out"
                blocks.append(_BlockTemplate(l_kind, regime, loop_len, True, segment_idx, h))

    else:  # disordered_idr
        n_slims = 2 if target_dom_len >= 115 else 1
        slim_ids = [int(rng.integers(0, len(_SLIM_TEMPLATES))) for _ in range(n_slims)]
        slim_lens = [len(_SLIM_TEMPLATES[sid]) for sid in slim_ids]
        rem_coil = max(18, target_dom_len - sum(slim_lens))
        n_coils = n_slims + 1
        base_c = rem_coil // n_coils
        for idx_s in range(n_slims):
            blocks.append(_BlockTemplate("idr_coil", regime, max(6, base_c), True, segment_idx, idx_s))
            blocks.append(_BlockTemplate("idr_slim", regime, slim_lens[idx_s], False, segment_idx, slim_ids[idx_s]))
        blocks.append(
            _BlockTemplate("idr_coil", regime, max(6, rem_coil - base_c * n_slims), True, segment_idx, n_slims)
        )

    return blocks


def _realize_distinct_morph_block_lengths(
    blocks: Sequence[_BlockTemplate],
    n_morphs: int,
    min_chain_len: int,
    max_chain_len: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Produce ``n_morphs`` valid loop/linker indel realizations with strictly increasing lengths in ``[min, max]``."""
    base_lens = [int(b.base_len) for b in blocks]
    eligible = [idx for idx, b in enumerate(blocks) if b.indel_eligible]
    if not eligible:
        eligible = [0]

    # Clamp canonical base length inside [min_chain_len + 6, max_chain_len - 10] when possible
    def _min_allowed(b: _BlockTemplate) -> int:
        if b.kind == "linker":
            return MIN_LINKER_LEN
        if b.kind == "tail":
            return 2
        return 4

    def _max_allowed(b: _BlockTemplate) -> int:
        if b.kind == "linker":
            return MAX_LINKER_LEN
        if b.kind == "tail":
            return 10
        return max(int(b.base_len) + 12, 16)

    margin_lo = min(max_chain_len, min_chain_len + 2 * max(0, n_morphs - 1))
    margin_hi = max(min_chain_len, max_chain_len - 3 * max(0, n_morphs - 1))

    cur = list(base_lens)
    guard = 0
    while sum(cur) < margin_lo and guard < 256:
        idx = eligible[guard % len(eligible)]
        if cur[idx] < _max_allowed(blocks[idx]):
            cur[idx] += 1
        guard += 1
    guard = 0
    while sum(cur) > margin_hi and guard < 256:
        idx = eligible[guard % len(eligible)]
        if cur[idx] > _min_allowed(blocks[idx]):
            cur[idx] -= 1
        guard += 1

    base_total = sum(cur)
    # Target distinct total lengths spaced around base_total inside [min_chain_len, max_chain_len]
    raw_deltas = np.linspace(-6, 9, int(n_morphs)).round().astype(int).tolist()
    targets: list[int] = []
    for m_i, d in enumerate(raw_deltas):
        cand = max(min_chain_len, min(max_chain_len, base_total + int(d)))
        if targets and cand <= targets[-1]:
            cand = targets[-1] + 2
        targets.append(cand)
    # Shift down if the top morph exceeded max_chain_len
    if targets[-1] > max_chain_len:
        over = targets[-1] - max_chain_len
        targets = [t - over for t in targets]
        for i in range(len(targets)):
            if i == 0 and targets[i] < min_chain_len:
                targets[i] = min_chain_len
            elif i > 0 and targets[i] <= targets[i - 1]:
                targets[i] = targets[i - 1] + 1

    realizations: list[list[int]] = []
    used_totals: set[int] = set()
    for target_tot in targets:
        m_lens = list(cur)
        perm = rng.permutation(len(eligible)).tolist()
        steps = 0
        while sum(m_lens) < target_tot and steps < 512:
            b_idx = eligible[perm[steps % len(perm)]]
            if m_lens[b_idx] < _max_allowed(blocks[b_idx]):
                m_lens[b_idx] += 1
            else:
                # Expand tail or coil slightly if all linkers hit cap
                for alt_i in eligible:
                    if blocks[alt_i].kind != "linker":
                        m_lens[alt_i] += 1
                        break
            steps += 1
        steps = 0
        while sum(m_lens) > target_tot and steps < 512:
            b_idx = eligible[perm[steps % len(perm)]]
            if m_lens[b_idx] > _min_allowed(blocks[b_idx]):
                m_lens[b_idx] -= 1
            steps += 1

        tot = sum(m_lens)
        while tot in used_totals or tot < min_chain_len:
            # Adjust non-linker loop/tail by +1
            bumped = False
            for alt_i in eligible:
                if m_lens[alt_i] < _max_allowed(blocks[alt_i]) and tot + 1 <= max_chain_len:
                    m_lens[alt_i] += 1
                    bumped = True
                    break
            if not bumped:
                break
            tot = sum(m_lens)
        used_totals.add(sum(m_lens))
        realizations.append(m_lens)

    realizations.sort(key=sum)
    return realizations


def build_tiny_test_morph_hamiltonian(
    *,
    length: int = 10,
    vocab_size: int = 3,
    n_hubs: int = 2,
    include_triad: bool = True,
    seed: int = 20261208,
) -> HeteroMorphHamiltonian:
    """Construct a miniature full-featured ``HeteroMorphHamiltonian`` for exact brute-force ``V^L`` tests.

    Exercises every term of the exact solver simultaneously: 1-body fold & hotspot site fields,
    tree pairwise couplings (local + long-range), 3-body epistatic hotspot triad, coarse-hub
    shell couplings, and multi-hub potential.
    """
    L = int(length)
    v_sz = int(vocab_size)
    if L < 4:
        raise ValueError(f"length must be >= 4, got {L}")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_cls = min(3, v_sz)
    aa_to_cls = resolve_aa_to_hub_class(v_sz, n_cls)
    c_eff = int(aa_to_cls.max()) + 1

    # Smooth miniature helical CA trace -> 4-atom (N, CA, C, O) + C_beta
    idx = np.arange(L, dtype=np.float64)
    ca_xyz = np.stack(
        [2.3 * np.cos(1.745 * idx), 2.3 * np.sin(1.745 * idx), 1.50 * idx],
        axis=-1,
    )
    coords_ncaco, cb_coords = build_ncaco_and_cb_from_ca(ca_xyz)
    burial = _compute_continuous_burial(cb_coords)
    z1_3di = encode_3di_sequence(discretize_local_3di_fallback(cb_coords, np.ones(L, dtype=bool)))

    h_fold = (0.65 * rng.standard_normal((L, v_sz))).astype(np.float32)
    h_hot = np.zeros((L, v_sz), dtype=np.float32)

    uf = _UnionFind(L)
    triad_nodes_list: list[tuple[int, int, int]] = []
    triad_pots_list: list[np.ndarray] = []
    hot_sites: list[int] = []
    if include_triad and L >= 5:
        tri = (0, L // 2, L - 1)
        uf.union(tri[0], tri[1])
        uf.union(tri[0], tri[2])
        triad_nodes_list.append(tri)
        triad_pots_list.append((0.85 * rng.standard_normal((v_sz, v_sz, v_sz))).astype(np.float32))
        hot_sites.extend(tri)
        for p in tri:
            h_hot[p] = (0.55 * rng.standard_normal(v_sz)).astype(np.float32)

    # Add one long-range chord + spanning tree edges via Union-Find
    pair_edges: list[tuple[int, int]] = []
    pair_pots: list[np.ndarray] = []
    candidates = [(1, L - 2)] + [(i, i + 2) for i in range(L - 2) if i % 2 == 0] + [(i, i + 1) for i in range(L - 1)]
    for u, v in candidates:
        if u != v and 0 <= u < L and 0 <= v < L and not uf.connected(u, v):
            uf.union(u, v)
            pair_edges.append((u, v))
            pair_pots.append((0.60 * rng.standard_normal((v_sz, v_sz))).astype(np.float32))

    k_hub = min(int(n_hubs), L - 1)
    hub_pos = np.linspace(0, L - 1, k_hub, dtype=np.int16) if k_hub > 0 else np.empty(0, dtype=np.int16)
    sh_h: list[int] = []
    sh_t: list[int] = []
    sh_p: list[np.ndarray] = []
    for h_i in range(k_hub):
        u_h = int(hub_pos[h_i])
        for tgt in range(L):
            if tgt != u_h and (tgt + h_i) % 2 == 0:
                sh_h.append(h_i)
                sh_t.append(tgt)
                sh_p.append((0.45 * rng.standard_normal((c_eff, v_sz))).astype(np.float32))

    m_cut = (c_eff ** k_hub) if k_hub > 0 else 1
    w_hub = (0.35 * rng.standard_normal(m_cut)).astype(np.float32) if k_hub > 0 else np.zeros(1, dtype=np.float32)

    morph = HeteroMorphHamiltonian(
        length=L,
        vocab_size=v_sz,
        n_hub_classes=n_cls,
        site_fields_fold=h_fold,
        site_fields_hotspot=h_hot,
        tree_pair_edges=np.asarray(pair_edges, dtype=np.int16),
        tree_pair_potentials=np.stack(pair_pots, axis=0) if pair_pots else np.empty((0, v_sz, v_sz), dtype=np.float32),
        triad_nodes=np.asarray(triad_nodes_list, dtype=np.int16) if triad_nodes_list else np.empty((0, 3), dtype=np.int16),
        triad_potentials=np.stack(triad_pots_list, axis=0) if triad_pots_list else np.empty((0, v_sz, v_sz, v_sz), dtype=np.float32),
        hotspot_positions=np.asarray(sorted(hot_sites), dtype=np.int16),
        hub_positions=hub_pos,
        hub_shell_hub_idx=np.asarray(sh_h, dtype=np.int16),
        hub_shell_targets=np.asarray(sh_t, dtype=np.int16),
        hub_shell_potentials=np.stack(sh_p, axis=0) if sh_p else np.empty((0, c_eff, v_sz), dtype=np.float32),
        w_hub=w_hub,
        coords_ncaco=coords_ncaco,
        cb_coords=cb_coords,
        burial=burial,
        z1_3di=z1_3di,
        ss_regime_ids=np.zeros(L, dtype=np.uint8),
        contact_edges_sep24=np.array([[1, L - 2]], dtype=np.int16) if L >= 4 else np.empty((0, 2), dtype=np.int16),
    )
    morph.solve_exact_partition(cache_messages=True)
    return morph


def build_single_family_hamiltonian(
    *,
    family_id: int,
    fold_id: int,
    split_role: str,
    primary_regime: str,
    n_domains: int,
    cfg: HeteroBenchmarkConfig,
    seed: int,
) -> HeteroFamilyHamiltonian:
    """Build one complete variable-length multi-segment ``HeteroFamilyHamiltonian``."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_dom = max(1, min(3, int(n_domains)))

    # Multi-domain families mix biophysical classes across segments while keeping segment 0 (or majority) primary
    seg_regimes: list[str] = [primary_regime]
    other_regimes = [r for r in BIOPHYSICAL_REGIMES if r != primary_regime]
    for _ in range(1, n_dom):
        seg_regimes.append(str(other_regimes[int(rng.integers(0, len(other_regimes)))]))
    if n_dom >= 2 and int(rng.integers(0, 2)) == 1:
        # Permute segment order so primary domain can appear N-terminal, central, or C-terminal
        lead = seg_regimes[0]
        rest = seg_regimes[1:]
        pos = int(rng.integers(0, n_dom))
        rest.insert(pos, lead)
        seg_regimes = rest

    # Choose domain target lengths so 1-, 2-, and 3-domain chains span [min_chain_len, max_chain_len] ([96, 512])
    span = max(32, cfg.max_chain_len - cfg.min_chain_len)
    if n_dom == 1:
        lo1 = min(cfg.max_chain_len - 4, cfg.min_chain_len + 8)
        hi1 = max(lo1 + 2, min(cfg.max_chain_len - 2, cfg.min_chain_len + max(24, int(0.32 * span))))
        tot_target = int(rng.integers(lo1, hi1))
    elif n_dom == 2:
        lo2 = min(cfg.max_chain_len - 16, cfg.min_chain_len + int(0.28 * span))
        hi2 = min(cfg.max_chain_len - 10, cfg.min_chain_len + int(0.70 * span))
        tot_target = int(rng.integers(lo2, max(lo2 + 4, hi2)))
    else:
        lo3 = min(cfg.max_chain_len - 18, cfg.min_chain_len + int(0.64 * span))
        hi3 = max(lo3 + 4, cfg.max_chain_len - 12)
        tot_target = int(rng.integers(lo3, hi3))

    n_tail = int(rng.integers(3, 6))
    c_tail = int(rng.integers(3, 6))
    linker_lens = [int(rng.integers(MIN_LINKER_LEN, MAX_LINKER_LEN + 1)) for _ in range(n_dom - 1)]
    avail_dom_total = max(60 * n_dom, tot_target - n_tail - c_tail - sum(linker_lens))
    dom_weights = rng.uniform(0.82, 1.18, size=n_dom)
    dom_weights /= np.sum(dom_weights)
    dom_targets = [max(56, int(round(avail_dom_total * float(w)))) for w in dom_weights]

    blocks: list[_BlockTemplate] = [_BlockTemplate("tail", seg_regimes[0], n_tail, True, -1, 0)]
    for d_i in range(n_dom):
        blocks.extend(_build_domain_block_templates(seg_regimes[d_i], d_i, dom_targets[d_i], rng))
        if d_i + 1 < n_dom:
            blocks.append(_BlockTemplate("linker", "disordered_idr", linker_lens[d_i], True, -1, d_i))
    blocks.append(_BlockTemplate("tail", seg_regimes[-1], c_tail, True, -1, 1))

    morph_block_lens = _realize_distinct_morph_block_lengths(
        blocks,
        n_morphs=int(cfg.n_morphs_per_family),
        min_chain_len=int(cfg.min_chain_len),
        max_chain_len=int(cfg.max_chain_len),
        rng=rng,
    )

    # Family-shared evolutionary site conservation & catalytic hotspot triad motifs
    fam_conservation = rng.standard_normal((cfg.max_chain_len + 32, cfg.vocab_size)).astype(np.float32)
    triad_motifs: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    if cfg.vocab_size == VOCAB_AA:
        perm_t = rng.permutation(len(_CANONICAL_CATALYTIC_TRIADS_AA)).tolist()
        for p_idx in perm_t:
            wt_s, res_s = _CANONICAL_CATALYTIC_TRIADS_AA[p_idx]
            triad_motifs.append(
                (
                    tuple(int(_AA_TO_IDX[c]) for c in wt_s),  # type: ignore[misc]
                    tuple(int(_AA_TO_IDX[c]) for c in res_s),  # type: ignore[misc]
                )
            )
    else:
        for t_i in range(4):
            w0 = t_i % cfg.vocab_size
            w1 = (t_i + 1) % cfg.vocab_size
            w2 = (t_i + 2) % cfg.vocab_size
            r0 = (w0 + 1) % cfg.vocab_size
            r1 = (w1 + 1) % cfg.vocab_size
            triad_motifs.append(((w0, w1, w2), (r0, r1, w2)))

    morphs: list[HeteroMorphHamiltonian] = []
    fam_geom_seed = int(rng.integers(1, 2**31 - 1))
    for m_i, b_lens in enumerate(morph_block_lens):
        # Share family core seed so secondary-structure orientations & couplings stay homologous across morphs
        fam_rng_core = np.random.Generator(np.random.PCG64(fam_geom_seed))
        morph_rng = np.random.Generator(np.random.PCG64(fam_geom_seed + 1009 * (m_i + 1)))
        ca_xyz, meta = _synthesize_segment_blocks_and_geometry(blocks, b_lens, fam_rng_core, morph_rng)
        ham_rng = np.random.Generator(np.random.PCG64(fam_geom_seed + 7919))
        morph = _build_morph_hamiltonian_from_geometry(
            ca_xyz,
            meta,
            cfg,
            ham_rng,
            family_site_conservation=fam_conservation,
            family_triad_motifs=triad_motifs,
        )
        morphs.append(morph)

    # Smooth Dirichlet-like prior over indel morphs centered near canonical intermediate morphs
    n_m = len(morphs)
    logits_m = -0.35 * ((np.arange(n_m, dtype=np.float64) - 0.5 * (n_m - 1)) ** 2) + rng.normal(0.0, 0.15, size=n_m)
    probs_m = np.exp(logits_m - np.max(logits_m))
    probs_m /= np.sum(probs_m)

    fold_code = f"HET_FOLD_{int(fold_id):04d}_{primary_regime}"
    family_code = f"{fold_code}:FAM_{int(family_id):04d}"
    return HeteroFamilyHamiltonian(
        family_id=int(family_id),
        family_code=family_code,
        fold_id=int(fold_id),
        fold_code=fold_code,
        split_role=str(split_role),
        primary_regime=primary_regime,
        segment_regimes=tuple(seg_regimes),
        morph_probs=probs_m,
        morphs=tuple(morphs),
    )


@dataclass
class HeteroBenchmarkEnsemble:
    """Collection of ``M`` multi-Hamiltonian superfamilies across seen and held-out unseen folds."""

    config: HeteroBenchmarkConfig
    families: tuple[HeteroFamilyHamiltonian, ...]

    def __post_init__(self) -> None:
        self._by_id: dict[int, HeteroFamilyHamiltonian] = {int(f.family_id): f for f in self.families}
        self._by_code: dict[str, HeteroFamilyHamiltonian] = {f.family_code: f for f in self.families}

    @property
    def n_families(self) -> int:
        return len(self.families)

    @property
    def seen_families(self) -> tuple[HeteroFamilyHamiltonian, ...]:
        return tuple(f for f in self.families if f.split_role == "seen")

    @property
    def unseen_fold_families(self) -> tuple[HeteroFamilyHamiltonian, ...]:
        return tuple(f for f in self.families if f.split_role == "unseen_fold")

    def get_family(self, family_id_or_code: int | str) -> HeteroFamilyHamiltonian:
        if isinstance(family_id_or_code, str):
            return self._by_code[family_id_or_code]
        return self._by_id[int(family_id_or_code)]

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Pack all variable-length superfamily morph Hamiltonians into a zero-pickle CSR ``.npz`` dict."""
        cfg_json = json.dumps(asdict(self.config), sort_keys=True).encode("utf-8")
        n_f = len(self.families)
        fam_morph_offsets = np.zeros(n_f + 1, dtype=np.int64)
        fam_ids = np.zeros(n_f, dtype=np.int32)
        fam_fold_ids = np.zeros(n_f, dtype=np.int32)
        fam_is_unseen = np.zeros(n_f, dtype=np.uint8)
        fam_primary_reg = np.zeros(n_f, dtype=np.uint8)
        fam_codes = np.asarray([f.family_code for f in self.families], dtype=str)
        fold_codes = np.asarray([f.fold_code for f in self.families], dtype=str)
        seg_reg_strs = np.asarray([",".join(f.segment_regimes) for f in self.families], dtype=str)

        morph_probs_list: list[np.ndarray] = []
        all_morphs: list[HeteroMorphHamiltonian] = []
        for idx, fam in enumerate(self.families):
            fam_ids[idx] = fam.family_id
            fam_fold_ids[idx] = fam.fold_id
            fam_is_unseen[idx] = 1 if fam.split_role == "unseen_fold" else 0
            fam_primary_reg[idx] = REGIME_TO_ID[fam.primary_regime]
            morph_probs_list.append(fam.morph_probs.astype(np.float64))
            all_morphs.extend(fam.morphs)
            fam_morph_offsets[idx + 1] = len(all_morphs)

        n_m = len(all_morphs)
        v_sz = int(self.config.vocab_size)
        aa_to_cls = resolve_aa_to_hub_class(v_sz, self.config.n_hub_classes)
        c_eff = int(aa_to_cls.max()) + 1

        res_off = np.zeros(n_m + 1, dtype=np.int64)
        pair_off = np.zeros(n_m + 1, dtype=np.int64)
        triad_off = np.zeros(n_m + 1, dtype=np.int64)
        hot_off = np.zeros(n_m + 1, dtype=np.int64)
        hub_off = np.zeros(n_m + 1, dtype=np.int64)
        shell_off = np.zeros(n_m + 1, dtype=np.int64)
        whub_off = np.zeros(n_m + 1, dtype=np.int64)
        cedge_off = np.zeros(n_m + 1, dtype=np.int64)
        morph_thermo = np.zeros((n_m, 4), dtype=np.float64)

        for m_i, m in enumerate(all_morphs):
            res_off[m_i + 1] = res_off[m_i] + int(m.length)
            pair_off[m_i + 1] = pair_off[m_i] + int(m.tree_pair_edges.shape[0])
            triad_off[m_i + 1] = triad_off[m_i] + int(m.triad_nodes.shape[0])
            hot_off[m_i + 1] = hot_off[m_i] + int(m.hotspot_positions.shape[0])
            hub_off[m_i + 1] = hub_off[m_i] + int(m.hub_positions.shape[0])
            shell_off[m_i + 1] = shell_off[m_i] + int(m.hub_shell_targets.shape[0])
            whub_off[m_i + 1] = whub_off[m_i] + int(m.w_hub.shape[0])
            cedge_off[m_i + 1] = cedge_off[m_i] + int(m.contact_edges_sep24.shape[0])
            morph_thermo[m_i] = [m.log_z, m.expected_energy, m.h_gt_bits_per_res, m.contact_coupling_auroc]

        return {
            "config_json_bytes": np.frombuffer(cfg_json, dtype=np.uint8).copy(),
            "fam_morph_offsets": fam_morph_offsets,
            "fam_ids": fam_ids,
            "fam_fold_ids": fam_fold_ids,
            "fam_is_unseen": fam_is_unseen,
            "fam_primary_reg": fam_primary_reg,
            "fam_codes": fam_codes,
            "fold_codes": fold_codes,
            "seg_reg_strs": seg_reg_strs,
            "morph_probs_flat": np.concatenate(morph_probs_list, axis=0) if morph_probs_list else np.empty(0),
            "res_off": res_off,
            "pair_off": pair_off,
            "triad_off": triad_off,
            "hot_off": hot_off,
            "hub_off": hub_off,
            "shell_off": shell_off,
            "whub_off": whub_off,
            "cedge_off": cedge_off,
            "morph_thermo": morph_thermo,
            "site_fields_fold_flat": np.concatenate([m.site_fields_fold for m in all_morphs], axis=0),
            "site_fields_hotspot_flat": np.concatenate([m.site_fields_hotspot for m in all_morphs], axis=0),
            "tree_pair_edges_flat": (
                np.concatenate([m.tree_pair_edges for m in all_morphs], axis=0)
                if pair_off[-1] > 0
                else np.empty((0, 2), dtype=np.int16)
            ),
            "tree_pair_potentials_flat": (
                np.concatenate([m.tree_pair_potentials for m in all_morphs], axis=0)
                if pair_off[-1] > 0
                else np.empty((0, v_sz, v_sz), dtype=np.float32)
            ),
            "triad_nodes_flat": (
                np.concatenate([m.triad_nodes for m in all_morphs], axis=0)
                if triad_off[-1] > 0
                else np.empty((0, 3), dtype=np.int16)
            ),
            "triad_potentials_flat": (
                np.concatenate([m.triad_potentials for m in all_morphs], axis=0)
                if triad_off[-1] > 0
                else np.empty((0, v_sz, v_sz, v_sz), dtype=np.float32)
            ),
            "hotspot_positions_flat": (
                np.concatenate([m.hotspot_positions for m in all_morphs], axis=0)
                if hot_off[-1] > 0
                else np.empty((0,), dtype=np.int16)
            ),
            "hub_positions_flat": (
                np.concatenate([m.hub_positions for m in all_morphs], axis=0)
                if hub_off[-1] > 0
                else np.empty((0,), dtype=np.int16)
            ),
            "hub_shell_hub_idx_flat": (
                np.concatenate([m.hub_shell_hub_idx for m in all_morphs], axis=0)
                if shell_off[-1] > 0
                else np.empty((0,), dtype=np.int16)
            ),
            "hub_shell_targets_flat": (
                np.concatenate([m.hub_shell_targets for m in all_morphs], axis=0)
                if shell_off[-1] > 0
                else np.empty((0,), dtype=np.int16)
            ),
            "hub_shell_potentials_flat": (
                np.concatenate([m.hub_shell_potentials for m in all_morphs], axis=0)
                if shell_off[-1] > 0
                else np.empty((0, c_eff, v_sz), dtype=np.float32)
            ),
            "w_hub_flat": np.concatenate([m.w_hub for m in all_morphs], axis=0),
            "coords_ncaco_flat": np.concatenate([m.coords_ncaco for m in all_morphs], axis=0),
            "cb_coords_flat": np.concatenate([m.cb_coords for m in all_morphs], axis=0),
            "burial_flat": np.concatenate([m.burial for m in all_morphs], axis=0),
            "z1_3di_flat": np.concatenate([m.z1_3di for m in all_morphs], axis=0),
            "ss_regime_ids_flat": np.concatenate([m.ss_regime_ids for m in all_morphs], axis=0),
            "contact_edges_sep24_flat": (
                np.concatenate([m.contact_edges_sep24 for m in all_morphs], axis=0)
                if cedge_off[-1] > 0
                else np.empty((0, 2), dtype=np.int16)
            ),
        }

    @classmethod
    def from_npz(cls, path_or_npz: Path | str | Mapping[str, np.ndarray]) -> HeteroBenchmarkEnsemble:
        """Reload ``HeteroBenchmarkEnsemble`` from ``hamiltonian_families.npz`` (``allow_pickle=False``)."""
        if isinstance(path_or_npz, (Path, str)):
            with np.load(Path(path_or_npz), allow_pickle=False) as zf:
                data = {k: np.array(zf[k]) for k in zf.files}
        else:
            data = {k: np.array(v) for k, v in path_or_npz.items()}

        cfg_dict = json.loads(data["config_json_bytes"].tobytes().decode("utf-8"))
        cfg = HeteroBenchmarkConfig(**cfg_dict)
        v_sz = int(cfg.vocab_size)
        n_m = int(data["res_off"].shape[0] - 1)

        res_off = data["res_off"]
        pair_off = data["pair_off"]
        triad_off = data["triad_off"]
        hot_off = data["hot_off"]
        hub_off = data["hub_off"]
        shell_off = data["shell_off"]
        whub_off = data["whub_off"]
        cedge_off = data["cedge_off"]
        thermo = data["morph_thermo"]

        all_morphs: list[HeteroMorphHamiltonian] = []
        for m_i in range(n_m):
            r0, r1 = int(res_off[m_i]), int(res_off[m_i + 1])
            p0, p1 = int(pair_off[m_i]), int(pair_off[m_i + 1])
            t0, t1 = int(triad_off[m_i]), int(triad_off[m_i + 1])
            ho0, ho1 = int(hot_off[m_i]), int(hot_off[m_i + 1])
            hu0, hu1 = int(hub_off[m_i]), int(hub_off[m_i + 1])
            sh0, sh1 = int(shell_off[m_i]), int(shell_off[m_i + 1])
            wh0, wh1 = int(whub_off[m_i]), int(whub_off[m_i + 1])
            ce0, ce1 = int(cedge_off[m_i]), int(cedge_off[m_i + 1])

            all_morphs.append(
                HeteroMorphHamiltonian(
                    length=r1 - r0,
                    vocab_size=v_sz,
                    n_hub_classes=int(cfg.n_hub_classes),
                    site_fields_fold=data["site_fields_fold_flat"][r0:r1],
                    site_fields_hotspot=data["site_fields_hotspot_flat"][r0:r1],
                    tree_pair_edges=data["tree_pair_edges_flat"][p0:p1],
                    tree_pair_potentials=data["tree_pair_potentials_flat"][p0:p1],
                    triad_nodes=data["triad_nodes_flat"][t0:t1],
                    triad_potentials=data["triad_potentials_flat"][t0:t1],
                    hotspot_positions=data["hotspot_positions_flat"][ho0:ho1],
                    hub_positions=data["hub_positions_flat"][hu0:hu1],
                    hub_shell_hub_idx=data["hub_shell_hub_idx_flat"][sh0:sh1],
                    hub_shell_targets=data["hub_shell_targets_flat"][sh0:sh1],
                    hub_shell_potentials=data["hub_shell_potentials_flat"][sh0:sh1],
                    w_hub=data["w_hub_flat"][wh0:wh1],
                    coords_ncaco=data["coords_ncaco_flat"][r0:r1],
                    cb_coords=data["cb_coords_flat"][r0:r1],
                    burial=data["burial_flat"][r0:r1],
                    z1_3di=data["z1_3di_flat"][r0:r1],
                    ss_regime_ids=data["ss_regime_ids_flat"][r0:r1],
                    contact_edges_sep24=data["contact_edges_sep24_flat"][ce0:ce1],
                    log_z=float(thermo[m_i, 0]),
                    expected_energy=float(thermo[m_i, 1]),
                    h_gt_bits_per_res=float(thermo[m_i, 2]),
                    contact_coupling_auroc=float(thermo[m_i, 3]),
                )
            )

        fam_off = data["fam_morph_offsets"]
        n_f = int(fam_off.shape[0] - 1)
        families: list[HeteroFamilyHamiltonian] = []
        for f_i in range(n_f):
            m0, m1 = int(fam_off[f_i]), int(fam_off[f_i + 1])
            seg_tuple = tuple(s for s in str(data["seg_reg_strs"][f_i]).split(",") if s)
            families.append(
                HeteroFamilyHamiltonian(
                    family_id=int(data["fam_ids"][f_i]),
                    family_code=str(data["fam_codes"][f_i]),
                    fold_id=int(data["fam_fold_ids"][f_i]),
                    fold_code=str(data["fold_codes"][f_i]),
                    split_role="unseen_fold" if int(data["fam_is_unseen"][f_i]) == 1 else "seen",
                    primary_regime=ID_TO_REGIME[int(data["fam_primary_reg"][f_i])],
                    segment_regimes=seg_tuple,
                    morph_probs=data["morph_probs_flat"][m0:m1],
                    morphs=tuple(all_morphs[m0:m1]),
                )
            )
        return cls(config=cfg, families=tuple(families))


def build_hetero_benchmark_ensemble(
    *,
    n_families: int = 120,
    config: HeteroBenchmarkConfig | None = None,
) -> HeteroBenchmarkEnsemble:
    """Build ``n_families`` heterogeneous multi-Hamiltonian superfamilies stratified across all 5 classes.

    Guarantees that both ``seen`` training folds and held-out ``unseen_fold`` topologies cover
    all 5 biophysical Hamiltonian classes whenever ``n_families >= 10`` (or ``n_folds >= 10``).
    """
    cfg = config if config is not None else HeteroBenchmarkConfig()
    m_tot = int(n_families)
    if m_tot < 10:
        raise ValueError(f"n_families must be >= 10 to stratify all 5 biophysical classes across seen & unseen folds, got {m_tot}")

    f_per_fold = max(1, int(cfg.families_per_fold))
    if m_tot // f_per_fold < 10:
        f_per_fold = 1
    n_folds = max(10, int(math.ceil(float(m_tot) / float(f_per_fold))))

    # Partition folds into seen vs unseen_fold stratified across all 5 biophysical classes
    folds_by_reg: dict[str, list[int]] = {r: [] for r in BIOPHYSICAL_REGIMES}
    fold_primary_reg: dict[int, str] = {}
    fold_n_domains: dict[int, int] = {}

    # Cycle 1, 2, 3 domains so every biophysical class appears in single- and multi-domain topologies
    dom_cycle = (1, 2, 2, 3, 1, 2, 3)
    for fold_id in range(n_folds):
        reg = BIOPHYSICAL_REGIMES[fold_id % len(BIOPHYSICAL_REGIMES)]
        folds_by_reg[reg].append(fold_id)
        fold_primary_reg[fold_id] = reg
        fold_n_domains[fold_id] = dom_cycle[(fold_id // len(BIOPHYSICAL_REGIMES)) % len(dom_cycle)]

    unseen_fold_set: set[int] = set()
    for reg in BIOPHYSICAL_REGIMES:
        reg_folds = folds_by_reg[reg]
        n_unseen_reg = max(1, int(round(float(len(reg_folds)) * float(cfg.unseen_fold_fraction))))
        n_unseen_reg = min(len(reg_folds) - 1, n_unseen_reg)
        # Pick last n_unseen_reg folds of each regime as held-out unseen folds
        for fid in reg_folds[-n_unseen_reg:]:
            unseen_fold_set.add(fid)

    # Assign exact m_tot families across the n_folds topologies ensuring every unseen & seen regime is populated
    fold_order = [fid for fid in range(n_folds) if fid not in unseen_fold_set] + sorted(unseen_fold_set)
    fam_assignments: list[tuple[int, str]] = []
    # First guarantee at least 1 family per fold up to min(n_folds, m_tot), prioritizing unseen_fold coverage
    must_cover = sorted(unseen_fold_set) + [fid for fid in range(n_folds) if fid not in unseen_fold_set]
    for fid in must_cover[:m_tot]:
        role = "unseen_fold" if fid in unseen_fold_set else "seen"
        fam_assignments.append((fid, role))
    cursor = 0
    while len(fam_assignments) < m_tot:
        fid = fold_order[cursor % len(fold_order)]
        role = "unseen_fold" if fid in unseen_fold_set else "seen"
        fam_assignments.append((fid, role))
        cursor += 1

    # Order seen families first (0..M_seen-1), then unseen_fold families (M_seen..M_tot-1)
    fam_assignments.sort(key=lambda pair: (1 if pair[1] == "unseen_fold" else 0, pair[0]))

    families: list[HeteroFamilyHamiltonian] = []
    for fam_id, (fold_id, role) in enumerate(fam_assignments):
        fam_seed = int(cfg.seed) + 104729 * (fam_id + 1) + 7919 * (fold_id + 1)
        fam = build_single_family_hamiltonian(
            family_id=fam_id,
            fold_id=fold_id,
            split_role=role,
            primary_regime=fold_primary_reg[fold_id],
            n_domains=fold_n_domains[fold_id],
            cfg=cfg,
            seed=fam_seed,
        )
        families.append(fam)

    return HeteroBenchmarkEnsemble(config=cfg, families=tuple(families))


# --------------------------------------------------------------------------- #
# Mutational Assay Panel (Epistatic ddG_fold + Functional Hotspot Panel)
# --------------------------------------------------------------------------- #


def build_hetero_mutational_assay_panel(
    ensemble: HeteroBenchmarkEnsemble,
    *,
    seen_wt_records: Sequence[Mapping[str, Any]],
    unseen_wt_records: Sequence[Mapping[str, Any]],
    max_wt_per_stratum: int = 20,
    single_muts_per_wt: int = 24,
    double_muts_per_wt: int = 16,
    seed: int = 20261209,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build exact single- & double-mutant epistatic ``ddG_fold`` and ``delta_E_hotspot`` panels."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    v_sz = int(ensemble.config.vocab_size)

    npz_payload: dict[str, np.ndarray] = {}
    json_strata: dict[str, Any] = {}

    for stratum_name, records in (("seen_family", seen_wt_records), ("unseen_fold", unseen_wt_records)):
        # Pick WTs stratified across distinct families & regimes
        by_fam: dict[int, Mapping[str, Any]] = {}
        for rec in records:
            fid = int(rec["family_id"])
            if fid not in by_fam:
                by_fam[fid] = rec
        uniq_recs = [by_fam[k] for k in sorted(by_fam.keys())]
        if len(uniq_recs) > int(max_wt_per_stratum):
            pick = np.linspace(0, len(uniq_recs) - 1, int(max_wt_per_stratum), dtype=np.int64)
            chosen_wts = [uniq_recs[int(i)] for i in pick]
        else:
            chosen_wts = uniq_recs

        wt_ids: list[str] = []
        wt_seqs_str: list[str] = []
        wt_fids: list[int] = []
        wt_regimes: list[str] = []

        mut_wt_index: list[int] = []
        mut_is_double: list[int] = []
        mut_is_hotspot: list[int] = []
        mut_pos_i: list[int] = []
        mut_pos_j: list[int] = []
        mut_wt_aa_i: list[int] = []
        mut_wt_aa_j: list[int] = []
        mut_aa_i: list[int] = []
        mut_aa_j: list[int] = []
        mut_ddg_fold: list[float] = []
        mut_d_hotspot: list[float] = []
        mut_d_total: list[float] = []
        mut_epi_fold: list[float] = []
        mut_epi_hotspot: list[float] = []
        mut_epi_total: list[float] = []
        mut_labels: list[str] = []

        for w_idx, rec in enumerate(chosen_wts):
            fid = int(rec["family_id"])
            fam = ensemble.get_family(fid)
            wt_u8 = np.asarray(rec["tokens"], dtype=np.uint8)
            L = int(wt_u8.shape[0])
            _, morph = fam.morph_for_length(L)

            wt_ids.append(str(rec["seq_id"]))
            wt_seqs_str.append(decode_tokens_to_aa_string(wt_u8) if v_sz == VOCAB_AA else ",".join(map(str, wt_u8.tolist())))
            wt_fids.append(fid)
            wt_regimes.append(fam.primary_regime)

            hot_set = {int(x) for x in morph.hotspot_positions.tolist()}
            # 1. Single-site mutations (explicitly include all hotspot sites + random fold core/surface sites)
            cand_single = sorted(hot_set)
            non_hot = [p for p in range(L) if p not in hot_set]
            n_extra_s = max(0, int(single_muts_per_wt) - len(cand_single))
            if non_hot and n_extra_s > 0:
                take_s = rng.choice(non_hot, size=min(len(non_hot), n_extra_s), replace=False).tolist()
                cand_single.extend(int(x) for x in sorted(take_s))
            cand_single = cand_single[: int(single_muts_per_wt)]

            for pos in cand_single:
                orig_a = int(wt_u8[pos])
                new_a = (orig_a + int(rng.integers(1, v_sz))) % v_sz
                mut_u8 = wt_u8.copy()
                mut_u8[pos] = np.uint8(new_a)
                eff = fam.evaluate_mutation(wt_u8, mut_u8)

                mut_wt_index.append(w_idx)
                mut_is_double.append(0)
                mut_is_hotspot.append(1 if pos in hot_set else 0)
                mut_pos_i.append(pos)
                mut_pos_j.append(-1)
                mut_wt_aa_i.append(orig_a)
                mut_wt_aa_j.append(255)
                mut_aa_i.append(new_a)
                mut_aa_j.append(255)
                mut_ddg_fold.append(eff["ddg_fold"])
                mut_d_hotspot.append(eff["delta_e_hotspot"])
                mut_d_total.append(eff["delta_e_total"])
                mut_epi_fold.append(0.0)
                mut_epi_hotspot.append(0.0)
                mut_epi_total.append(0.0)
                if v_sz == VOCAB_AA:
                    mut_labels.append(f"{AA20[orig_a]}{pos + 1}{AA20[new_a]}")
                else:
                    mut_labels.append(f"{orig_a}@{pos}->{new_a}")

            # 2. Double-site epistatic mutations (hotspot triad pairs + coupled 3D long-range contact pairs)
            double_pairs: list[tuple[int, int, bool]] = []
            for t_idx in range(morph.triad_nodes.shape[0]):
                a_t, b_t, c_t = (int(x) for x in morph.triad_nodes[t_idx])
                double_pairs.append((a_t, b_t, True))
                double_pairs.append((a_t, c_t, True))
            for c_idx in range(min(int(double_muts_per_wt), morph.contact_edges_sep24.shape[0])):
                u_c = int(morph.contact_edges_sep24[c_idx, 0])
                v_c = int(morph.contact_edges_sep24[c_idx, 1])
                double_pairs.append((u_c, v_c, (u_c in hot_set or v_c in hot_set)))
            while len(double_pairs) < int(double_muts_per_wt) and L >= 4:
                p1, p2 = sorted(int(x) for x in rng.choice(L, size=2, replace=False).tolist())
                double_pairs.append((p1, p2, (p1 in hot_set or p2 in hot_set)))

            seen_pair_set: set[tuple[int, int]] = set()
            for p_i, p_j, is_hot in double_pairs:
                key = (min(p_i, p_j), max(p_i, p_j))
                if key[0] == key[1] or key in seen_pair_set:
                    continue
                seen_pair_set.add(key)
                if len(seen_pair_set) > int(double_muts_per_wt):
                    break

                orig_i, orig_j = int(wt_u8[key[0]]), int(wt_u8[key[1]])
                new_i = (orig_i + int(rng.integers(1, v_sz))) % v_sz
                new_j = (orig_j + int(rng.integers(1, v_sz))) % v_sz
                epi = fam.evaluate_double_mutant_epistasis(wt_u8, key[0], new_i, key[1], new_j)

                mut_wt_index.append(w_idx)
                mut_is_double.append(1)
                mut_is_hotspot.append(1 if is_hot else 0)
                mut_pos_i.append(key[0])
                mut_pos_j.append(key[1])
                mut_wt_aa_i.append(orig_i)
                mut_wt_aa_j.append(orig_j)
                mut_aa_i.append(new_i)
                mut_aa_j.append(new_j)
                mut_ddg_fold.append(epi["ddg_fold_ij"])
                mut_d_hotspot.append(epi["delta_e_hotspot_ij"])
                mut_d_total.append(epi["delta_e_total_ij"])
                mut_epi_fold.append(epi["epistasis_fold"])
                mut_epi_hotspot.append(epi["epistasis_hotspot"])
                mut_epi_total.append(epi["epistasis_total"])
                if v_sz == VOCAB_AA:
                    mut_labels.append(
                        f"{AA20[orig_i]}{key[0] + 1}{AA20[new_i]}:{AA20[orig_j]}{key[1] + 1}{AA20[new_j]}"
                    )
                else:
                    mut_labels.append(f"{orig_i}@{key[0]}->{new_i}:{orig_j}@{key[1]}->{new_j}")

        pfx = stratum_name
        npz_payload[f"{pfx}_wt_ids"] = np.asarray(wt_ids, dtype=str)
        npz_payload[f"{pfx}_wt_sequences"] = np.asarray(wt_seqs_str, dtype=str)
        npz_payload[f"{pfx}_wt_family_ids"] = np.asarray(wt_fids, dtype=np.int32)
        npz_payload[f"{pfx}_wt_regimes"] = np.asarray(wt_regimes, dtype=str)
        npz_payload[f"{pfx}_mut_wt_index"] = np.asarray(mut_wt_index, dtype=np.int32)
        npz_payload[f"{pfx}_mut_is_double"] = np.asarray(mut_is_double, dtype=np.uint8)
        npz_payload[f"{pfx}_mut_is_hotspot"] = np.asarray(mut_is_hotspot, dtype=np.uint8)
        npz_payload[f"{pfx}_mut_pos_i"] = np.asarray(mut_pos_i, dtype=np.int16)
        npz_payload[f"{pfx}_mut_pos_j"] = np.asarray(mut_pos_j, dtype=np.int16)
        npz_payload[f"{pfx}_mut_wt_aa_i"] = np.asarray(mut_wt_aa_i, dtype=np.uint8)
        npz_payload[f"{pfx}_mut_wt_aa_j"] = np.asarray(mut_wt_aa_j, dtype=np.uint8)
        npz_payload[f"{pfx}_mut_aa_i"] = np.asarray(mut_aa_i, dtype=np.uint8)
        npz_payload[f"{pfx}_mut_aa_j"] = np.asarray(mut_aa_j, dtype=np.uint8)
        npz_payload[f"{pfx}_ddg_fold"] = np.asarray(mut_ddg_fold, dtype=np.float32)
        npz_payload[f"{pfx}_delta_e_hotspot"] = np.asarray(mut_d_hotspot, dtype=np.float32)
        npz_payload[f"{pfx}_delta_e_total"] = np.asarray(mut_d_total, dtype=np.float32)
        npz_payload[f"{pfx}_epistasis_fold"] = np.asarray(mut_epi_fold, dtype=np.float32)
        npz_payload[f"{pfx}_epistasis_hotspot"] = np.asarray(mut_epi_hotspot, dtype=np.float32)
        npz_payload[f"{pfx}_epistasis_total"] = np.asarray(mut_epi_total, dtype=np.float32)
        npz_payload[f"{pfx}_mut_labels"] = np.asarray(mut_labels, dtype=str)

        dbl_mask = np.asarray(mut_is_double, dtype=bool)
        hot_mask = np.asarray(mut_is_hotspot, dtype=bool)
        json_strata[stratum_name] = {
            "n_wildtypes": len(wt_ids),
            "n_mutations_total": len(mut_wt_index),
            "n_single_mutations": int(np.sum(~dbl_mask)),
            "n_double_mutations": int(np.sum(dbl_mask)),
            "n_hotspot_mutations": int(np.sum(hot_mask)),
            "regimes_represented": sorted(set(wt_regimes)),
            "mean_abs_ddg_fold": float(np.mean(np.abs(mut_ddg_fold))) if mut_ddg_fold else 0.0,
            "mean_abs_delta_e_hotspot_on_hotspots": (
                float(np.mean(np.abs(np.asarray(mut_d_hotspot)[hot_mask]))) if np.any(hot_mask) else 0.0
            ),
            "max_abs_epistasis_total": float(np.max(np.abs(mut_epi_total))) if mut_epi_total else 0.0,
        }

    summary = {
        "schema": HETERO_MUTATIONAL_PANEL_SCHEMA,
        "strata": json_strata,
    }
    return npz_payload, summary


# --------------------------------------------------------------------------- #
# Zero-Leakage Bundle Materialization, Store, & Evaluator
# --------------------------------------------------------------------------- #


def _atomic_save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return {
        "file": str(path.name),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def _sample_unique_family_records(
    fam: HeteroFamilyHamiltonian,
    n_target: int,
    rng: np.random.Generator,
    *,
    split_prefix: str,
    forbidden_hashes: set[str],
    start_serial: int = 0,
) -> list[dict[str, Any]]:
    """Sample ``n_target`` exact IID sequences from ``fam`` deduplicated against ``forbidden_hashes``."""
    out: list[dict[str, Any]] = []
    attempts = 0
    while len(out) < int(n_target) and attempts < 12:
        need = max(4, int(math.ceil(1.25 * float(int(n_target) - len(out)))))
        draws = fam.sample_sequences(need, rng)
        for seq_u8, m_idx in draws:
            s_str = decode_tokens_to_aa_string(seq_u8)
            sh = seq_sha256(s_str)
            if sh in forbidden_hashes:
                continue
            forbidden_hashes.add(sh)
            morph = fam.morphs[m_idx]
            ev = morph.evaluate_energies(seq_u8)
            log_p_gt = float(ev["log_p_given_len"]) + math.log(float(fam.morph_probs[m_idx]))
            seq_id = f"{split_prefix}_F{fam.family_id:04d}_M{m_idx}_{start_serial + len(out):06d}"
            out.append(
                {
                    "seq_id": seq_id,
                    "sequence": s_str,
                    "seq_sha256": sh,
                    "tokens": seq_u8,
                    "length": int(seq_u8.shape[0]),
                    "family_id": int(fam.family_id),
                    "family_code": fam.family_code,
                    "fold_id": int(fam.fold_id),
                    "fold_code": fam.fold_code,
                    "morph_idx": int(m_idx),
                    "primary_regime": fam.primary_regime,
                    "primary_regime_id": REGIME_TO_ID[fam.primary_regime],
                    "e_fold": float(ev["e_fold"]),
                    "e_hotspot": float(ev["e_hotspot"]),
                    "e_total": float(ev["e_total"]),
                    "log_p_gt": log_p_gt,
                    "nll_bits_per_res": float((-log_p_gt) / (float(seq_u8.shape[0]) * LN2)),
                    "family_h_gt_bits_per_res": float(fam.h_gt_bits_per_res),
                }
            )
            if len(out) >= int(n_target):
                break
        attempts += 1
    return out


def verify_hetero_zero_leakage(
    *,
    ensemble: HeteroBenchmarkEnsemble,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Verify strict fold-level, family-level, regime-coverage, and sequence-SHA256 zero-leakage invariants."""
    train_recs = splits["train"]
    sub_recs = splits["eval_train_sub"]
    hom_recs = splits["eval_unseen_homolog"]
    uf_recs = splits["eval_unseen_fold"]

    seen_fold_ids = {int(f.fold_id) for f in ensemble.seen_families}
    unseen_fold_ids = {int(f.fold_id) for f in ensemble.unseen_fold_families}
    if seen_fold_ids & unseen_fold_ids:
        raise AssertionError(f"Fold leakage between seen and unseen folds: {seen_fold_ids & unseen_fold_ids}")

    seen_fam_ids = {int(f.family_id) for f in ensemble.seen_families}
    unseen_fam_ids = {int(f.family_id) for f in ensemble.unseen_fold_families}
    if seen_fam_ids & unseen_fam_ids:
        raise AssertionError("Family ID overlap between seen and unseen_fold families")

    train_hashes = {str(r["seq_sha256"]) for r in train_recs}
    sub_hashes = {str(r["seq_sha256"]) for r in sub_recs}
    hom_hashes = {str(r["seq_sha256"]) for r in hom_recs}
    uf_hashes = {str(r["seq_sha256"]) for r in uf_recs}

    if not sub_hashes.issubset(train_hashes):
        raise AssertionError("eval_train_sub must be a strict subset of train")
    if train_hashes & hom_hashes:
        raise AssertionError(f"train and eval_unseen_homolog share {len(train_hashes & hom_hashes)} exact sequences")
    if train_hashes & uf_hashes:
        raise AssertionError(f"train and eval_unseen_fold share {len(train_hashes & uf_hashes)} exact sequences")
    if hom_hashes & uf_hashes:
        raise AssertionError("eval_unseen_homolog and eval_unseen_fold share sequences")

    train_fids = {int(r["family_id"]) for r in train_recs}
    hom_fids = {int(r["family_id"]) for r in hom_recs}
    uf_fids = {int(r["family_id"]) for r in uf_recs}
    train_folds = {int(r["fold_id"]) for r in train_recs}
    uf_folds = {int(r["fold_id"]) for r in uf_recs}

    if train_folds & uf_folds:
        raise AssertionError(f"Fold topology leakage between train and eval_unseen_fold: {train_folds & uf_folds}")
    if train_fids & uf_fids:
        raise AssertionError("Family leakage between train and eval_unseen_fold")
    if not hom_fids.issubset(train_fids):
        raise AssertionError("eval_unseen_homolog contains families absent from train")

    train_regimes = {str(r["primary_regime"]) for r in train_recs}
    uf_regimes = {str(r["primary_regime"]) for r in uf_recs}
    if train_regimes != set(BIOPHYSICAL_REGIMES):
        raise AssertionError(f"train split missing biophysical classes: {set(BIOPHYSICAL_REGIMES) - train_regimes}")
    if uf_regimes != set(BIOPHYSICAL_REGIMES):
        raise AssertionError(
            f"eval_unseen_fold split missing biophysical classes: {set(BIOPHYSICAL_REGIMES) - uf_regimes}"
        )

    return {
        "zero_fold_overlap_train_vs_unseen_fold": True,
        "zero_family_overlap_train_vs_unseen_fold": True,
        "zero_seq_sha256_overlap_train_vs_unseen_homolog": True,
        "zero_seq_sha256_overlap_train_vs_unseen_fold": True,
        "eval_train_sub_is_subset_of_train": True,
        "eval_unseen_homolog_families_subset_of_train": True,
        "all_5_regimes_in_train": sorted(train_regimes),
        "all_5_regimes_in_eval_unseen_fold": sorted(uf_regimes),
        "n_seen_folds": len(train_folds),
        "n_unseen_folds": len(uf_folds),
    }


def _save_hetero_split_and_structures(
    *,
    split_name: str,
    records: Sequence[Mapping[str, Any]],
    ensemble: HeteroBenchmarkEnsemble,
    splits_dir: Path,
    structures_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write ``splits/<split_name>.npz`` and ``structures/<split_name>_structures.npz``."""
    store = PackedSequenceStore.from_sequences([str(r["sequence"]) for r in records])
    n_seq = len(records)

    split_arrays: dict[str, np.ndarray] = {
        "tokens_flat": store.tokens_flat,
        "offsets": store.offsets,
        "lengths": store.lengths,
        "ids": np.asarray([str(r["seq_id"]) for r in records], dtype=str),
        "cath_h": np.asarray([str(r["family_code"]) for r in records], dtype=str),
        "cath_t": np.asarray([str(r["fold_code"]) for r in records], dtype=str),
        "family_ids": np.asarray([int(r["family_id"]) for r in records], dtype=np.int32),
        "fold_ids": np.asarray([int(r["fold_id"]) for r in records], dtype=np.int32),
        "morph_indices": np.asarray([int(r["morph_idx"]) for r in records], dtype=np.int16),
        "primary_regime_ids": np.asarray([int(r["primary_regime_id"]) for r in records], dtype=np.uint8),
        "exact_e_fold": np.asarray([float(r["e_fold"]) for r in records], dtype=np.float32),
        "exact_e_hotspot": np.asarray([float(r["e_hotspot"]) for r in records], dtype=np.float32),
        "exact_log_p_gt": np.asarray([float(r["log_p_gt"]) for r in records], dtype=np.float64),
        "exact_nll_bits_per_res": np.asarray([float(r["nll_bits_per_res"]) for r in records], dtype=np.float32),
        "family_h_gt_bits_per_res": np.asarray(
            [float(r["family_h_gt_bits_per_res"]) for r in records], dtype=np.float32
        ),
    }
    split_path = splits_dir / f"{split_name}.npz"
    split_file_info = _atomic_save_npz(split_path, split_arrays)

    # CSR-pack paired 4-atom (N, CA, C, O) + C_beta + burial + z1_3di + |i-j| >= 24 contact edge lists
    ncaco_chunks: list[np.ndarray] = []
    cb_chunks: list[np.ndarray] = []
    burial_chunks: list[np.ndarray] = []
    z1_chunks: list[np.ndarray] = []
    ss_chunks: list[np.ndarray] = []
    contact_chunks: list[np.ndarray] = []
    contact_off = np.zeros(n_seq + 1, dtype=np.int64)

    for idx, rec in enumerate(records):
        fam = ensemble.get_family(int(rec["family_id"]))
        morph = fam.morphs[int(rec["morph_idx"])]
        ncaco_chunks.append(morph.coords_ncaco)
        cb_chunks.append(morph.cb_coords)
        burial_chunks.append(morph.burial)
        z1_chunks.append(morph.z1_3di)
        ss_chunks.append(morph.ss_regime_ids)
        contact_chunks.append(morph.contact_edges_sep24)
        contact_off[idx + 1] = contact_off[idx] + int(morph.contact_edges_sep24.shape[0])

    struct_arrays: dict[str, np.ndarray] = {
        "offsets": store.offsets,
        "lengths": store.lengths,
        "coords_ncaco_flat": (
            np.concatenate(ncaco_chunks, axis=0).astype(np.float32)
            if ncaco_chunks
            else np.empty((0, 4, 3), dtype=np.float32)
        ),
        "cb_flat": (
            np.concatenate(cb_chunks, axis=0).astype(np.float32)
            if cb_chunks
            else np.empty((0, 3), dtype=np.float32)
        ),
        "burial_flat": (
            np.concatenate(burial_chunks, axis=0).astype(np.float32)
            if burial_chunks
            else np.empty((0,), dtype=np.float32)
        ),
        "z1_3di_flat": (
            np.concatenate(z1_chunks, axis=0).astype(np.uint8)
            if z1_chunks
            else np.empty((0,), dtype=np.uint8)
        ),
        "ss_regime_flat": (
            np.concatenate(ss_chunks, axis=0).astype(np.uint8)
            if ss_chunks
            else np.empty((0,), dtype=np.uint8)
        ),
        "contact_edge_offsets": contact_off,
        "contact_edges_flat": (
            np.concatenate(contact_chunks, axis=0).astype(np.int16)
            if contact_off[-1] > 0
            else np.empty((0, 2), dtype=np.int16)
        ),
    }
    struct_path = structures_dir / f"{split_name}_structures.npz"
    struct_file_info = _atomic_save_npz(struct_path, struct_arrays)

    lengths_arr = store.lengths
    reg_counts = Counter(str(r["primary_regime"]) for r in records)
    split_summary = {
        "split": split_name,
        "n_sequences": int(store.n_sequences),
        "total_tokens": int(store.total_tokens),
        "min_length": int(lengths_arr.min()) if n_seq > 0 else 0,
        "max_length": int(lengths_arr.max()) if n_seq > 0 else 0,
        "mean_length": float(store.total_tokens) / float(n_seq) if n_seq > 0 else 0.0,
        "n_families": len({int(r["family_id"]) for r in records}),
        "n_folds": len({int(r["fold_id"]) for r in records}),
        "regime_sequence_counts": dict(sorted(reg_counts.items())),
        "mean_exact_nll_bits_per_res": (
            float(np.mean(split_arrays["exact_nll_bits_per_res"])) if n_seq > 0 else 0.0
        ),
        "split_file": f"splits/{split_file_info['file']}",
        "split_sha256": split_file_info["sha256"],
        "structures_file": f"structures/{struct_file_info['file']}",
        "structures_sha256": struct_file_info["sha256"],
    }
    return split_summary, struct_arrays


def build_hetero_synthetic_bundle(
    output_dir: Path | str,
    *,
    n_families: int = 120,
    target_tokens: int = 2_500_000,
    n_eval_train_sub: int = 256,
    n_eval_unseen_homolog: int = 256,
    n_eval_unseen_fold: int = 256,
    seed: int = 20261208,
    config: HeteroBenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Generate a self-contained, SHA-256-manifested ``synthetic_gt_hetero`` benchmark directory."""
    out_root = Path(output_dir)
    splits_dir = out_root / "splits"
    structures_dir = out_root / "structures"
    benchmarks_dir = out_root / "benchmarks"
    for d in (out_root, splits_dir, structures_dir, benchmarks_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg = config if config is not None else HeteroBenchmarkConfig(seed=int(seed))
    ensemble = build_hetero_benchmark_ensemble(n_families=int(n_families), config=cfg)

    rng = np.random.Generator(np.random.PCG64(int(cfg.seed) + 991))
    global_hashes: set[str] = set()

    # 1. Sample held-out eval_unseen_fold first across all unseen_fold families (all 5 biophysical classes)
    unseen_fams = list(ensemble.unseen_fold_families)
    per_uf = max(1, int(math.ceil(float(max(len(unseen_fams), int(n_eval_unseen_fold))) / float(len(unseen_fams)))))
    uf_records: list[dict[str, Any]] = []
    for fam in unseen_fams:
        uf_records.extend(
            _sample_unique_family_records(
                fam, per_uf, rng, split_prefix="unseen_fold", forbidden_hashes=global_hashes
            )
        )
    if len(uf_records) > max(len(unseen_fams), int(n_eval_unseen_fold)):
        # Stride evenly so all unseen families & all 5 classes remain balanced
        keep_idx = np.linspace(0, len(uf_records) - 1, int(n_eval_unseen_fold), dtype=np.int64)
        uf_records = [uf_records[int(i)] for i in keep_idx]

    # 2. Sample eval_unseen_homolog from seen families (strictly disjoint sequences from train)
    seen_fams = list(ensemble.seen_families)
    per_hom = max(1, int(math.ceil(float(max(len(seen_fams), int(n_eval_unseen_homolog))) / float(len(seen_fams)))))
    hom_records: list[dict[str, Any]] = []
    for fam in seen_fams:
        hom_records.extend(
            _sample_unique_family_records(
                fam, per_hom, rng, split_prefix="unseen_hom", forbidden_hashes=global_hashes
            )
        )
    if len(hom_records) > max(len(seen_fams), int(n_eval_unseen_homolog)):
        keep_idx = np.linspace(0, len(hom_records) - 1, int(n_eval_unseen_homolog), dtype=np.int64)
        hom_records = [hom_records[int(i)] for i in keep_idx]

    # 3. Sample balanced training set across all seen families up to target_tokens
    mean_seen_len = float(np.mean([f.mean_length for f in seen_fams]))
    est_per_fam = max(2, int(math.ceil(float(target_tokens) / max(1.0, mean_seen_len * len(seen_fams)))))
    per_fam_pools: list[list[dict[str, Any]]] = []
    for fam in seen_fams:
        per_fam_pools.append(
            _sample_unique_family_records(
                fam, est_per_fam, rng, split_prefix="train", forbidden_hashes=global_hashes
            )
        )

    # Interleave in round-robin superfamily order until target_tokens is reached (while guaranteeing >=1 per seen family)
    train_records: list[dict[str, Any]] = []
    cur_tokens = 0
    rep = 0
    while True:
        added_any = False
        for f_idx, fam in enumerate(seen_fams):
            if rep >= len(per_fam_pools[f_idx]):
                if cur_tokens < int(target_tokens):
                    extra = _sample_unique_family_records(
                        fam,
                        2,
                        rng,
                        split_prefix="train",
                        forbidden_hashes=global_hashes,
                        start_serial=len(per_fam_pools[f_idx]),
                    )
                    per_fam_pools[f_idx].extend(extra)
                if rep >= len(per_fam_pools[f_idx]):
                    continue
            rec = per_fam_pools[f_idx][rep]
            train_records.append(rec)
            cur_tokens += int(rec["length"])
            added_any = True
            if rep >= 1 and cur_tokens >= int(target_tokens):
                break
        if (rep >= 1 and cur_tokens >= int(target_tokens)) or not added_any:
            break
        rep += 1

    # 4. Deterministic stratified eval_train_sub from train_records
    n_sub = min(len(train_records), max(len(seen_fams), int(n_eval_train_sub)))
    sub_idx = np.linspace(0, len(train_records) - 1, n_sub, dtype=np.int64)
    sub_records = [train_records[int(i)] for i in sub_idx]

    splits_map = {
        "train": train_records,
        "eval_train_sub": sub_records,
        "eval_unseen_homolog": hom_records,
        "eval_unseen_fold": uf_records,
    }
    leakage_audit = verify_hetero_zero_leakage(ensemble=ensemble, splits=splits_map)

    # 5. Save exact Hamiltonian ensemble parameters
    ham_npz_path = out_root / "hamiltonian_families.npz"
    ham_file_info = _atomic_save_npz(ham_npz_path, ensemble.to_npz_dict())

    # 6. Save all 4 canonical splits + aligned 3D structures
    split_summaries: dict[str, Any] = {}
    split_structs_cache: dict[str, dict[str, np.ndarray]] = {}
    for sp_name, sp_recs in splits_map.items():
        s_sum, s_arr = _save_hetero_split_and_structures(
            split_name=sp_name,
            records=sp_recs,
            ensemble=ensemble,
            splits_dir=splits_dir,
            structures_dir=structures_dir,
        )
        split_summaries[sp_name] = s_sum
        split_structs_cache[sp_name] = s_arr

    # 7. Build & save epistatic ddG + functional hotspot mutational assay panel
    mut_npz_dict, mut_summary = build_hetero_mutational_assay_panel(
        ensemble,
        seen_wt_records=hom_records,
        unseen_wt_records=uf_records,
        seed=int(cfg.seed) + 1777,
    )
    mut_npz_path = benchmarks_dir / "mutational_assay_panel.npz"
    mut_npz_info = _atomic_save_npz(mut_npz_path, mut_npz_dict)
    mut_summary["panel_npz_file"] = f"benchmarks/{mut_npz_info['file']}"
    mut_summary["panel_npz_sha256"] = mut_npz_info["sha256"]
    mut_json_path = benchmarks_dir / "mutational_assay_summary.json"
    assert_no_forbidden_infra_strings(mut_summary, label="mutational_assay_summary.json")
    mut_json_sha = atomic_write_json_with_sha256(mut_json_path, mut_summary)

    # 8. Also materialize Stage2Bundle-compatible aliases so PanModalArena natural loaders work seamlessly
    _write_stage2_compatibility_views(
        out_root=out_root,
        splits_dir=splits_dir,
        benchmarks_dir=benchmarks_dir,
        ensemble=ensemble,
        splits_map=splits_map,
        train_struct_arrays=split_structs_cache["train"],
        mut_npz_dict=mut_npz_dict,
    )

    # 9. Assemble comprehensive SHA-256-manifested manifest.json
    family_entries: list[dict[str, Any]] = []
    for fam in ensemble.families:
        m0 = fam.morphs[0]
        max_pairs = max(1, (m0.length * (m0.length - 1)) // 2)
        family_entries.append(
            {
                "family_id": int(fam.family_id),
                "family_code": fam.family_code,
                "fold_id": int(fam.fold_id),
                "fold_code": fam.fold_code,
                "split_role": fam.split_role,
                "n_domains": len(fam.segment_regimes),
                "primary_regime": fam.primary_regime,
                "segment_regimes": list(fam.segment_regimes),
                "morph_lengths": list(fam.morph_lengths),
                "h_gt_bits_per_res": round(float(fam.h_gt_bits_per_res), 6),
                "h_gt_given_len_bits_per_res": round(float(fam.h_gt_given_len_bits_per_res), 6),
                "contact_coupling_auroc": round(float(fam.mean_contact_coupling_auroc), 6),
                "n_hotspot_sites_canonical": int(m0.hotspot_positions.shape[0]),
                "contact_density_sep24": round(float(m0.contact_edges_sep24.shape[0]) / float(max_pairs), 6),
            }
        )

    prov = collect_runtime_provenance(
        {
            "schema": HETERO_BENCHMARK_SCHEMA,
            "n_families": int(n_families),
            "target_tokens": int(target_tokens),
            "config": asdict(cfg),
        }
    )

    manifest: dict[str, Any] = {
        "schema": HETERO_BENCHMARK_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": (
            "Heterogeneous Multi-Hamiltonian Protein Benchmark (synthetic_gt_hetero) with exact "
            "closed-form partition functions, variable-length multi-segment chains (L in [96, 512]), "
            "5 biophysical microenvironment Hamiltonians, paired 4-atom (N, CA, C, O) + C_beta 3D "
            "coordinates, and epistatic ddG + functional-hotspot mutational assay panels."
        ),
        "provenance": prov,
        "config": asdict(cfg),
        "regimes": list(BIOPHYSICAL_REGIMES),
        "n_families_total": int(ensemble.n_families),
        "n_seen_families": len(ensemble.seen_families),
        "n_unseen_fold_families": len(ensemble.unseen_fold_families),
        "target_tokens_requested": int(target_tokens),
        "realized_train_tokens": int(split_summaries["train"]["total_tokens"]),
        "mean_seen_family_h_gt_bits_per_res": float(
            np.mean([f.h_gt_bits_per_res for f in ensemble.seen_families])
        ),
        "mean_unseen_fold_h_gt_bits_per_res": float(
            np.mean([f.h_gt_bits_per_res for f in ensemble.unseen_fold_families])
        ),
        "mean_folded_contact_coupling_auroc": float(
            np.mean(
                [
                    f.mean_contact_coupling_auroc
                    for f in ensemble.families
                    if f.primary_regime != "disordered_idr"
                ]
            )
        ),
        "zero_leakage_audit": leakage_audit,
        "splits": split_summaries,
        "artifacts": {
            "hamiltonian_families_npz": {
                "file": ham_file_info["file"],
                "sha256": ham_file_info["sha256"],
                "size_bytes": ham_file_info["size_bytes"],
            },
            "mutational_assay_panel_npz": {
                "file": f"benchmarks/{mut_npz_info['file']}",
                "sha256": mut_npz_info["sha256"],
                "size_bytes": mut_npz_info["size_bytes"],
            },
            "mutational_assay_summary_json": {
                "file": "benchmarks/mutational_assay_summary.json",
                "sha256": mut_json_sha,
            },
        },
        "families": family_entries,
    }

    manifest_path = out_root / "manifest.json"
    assert_no_forbidden_infra_strings(manifest, label="manifest.json")
    atomic_write_json_with_sha256(manifest_path, manifest)
    return manifest


def _write_stage2_compatibility_views(
    *,
    out_root: Path,
    splits_dir: Path,
    benchmarks_dir: Path,
    ensemble: HeteroBenchmarkEnsemble,
    splits_map: Mapping[str, Sequence[Mapping[str, Any]]],
    train_struct_arrays: Mapping[str, np.ndarray],
    mut_npz_dict: Mapping[str, np.ndarray],
) -> None:
    """Materialize lightweight Stage2Bundle views so existing PanModalArena natural loaders work directly."""
    arm_id = HETERO_DEFAULT_ARM_ID
    arm_files: dict[str, Any] = {}
    for key, fname in (
        ("train", f"train_{arm_id}.npz"),
        ("eval_train_sub", f"eval_train_sub_{arm_id}.npz"),
        ("eval_unseen_homolog", f"eval_unseen_homolog_{arm_id}.npz"),
    ):
        recs = [
            AnnotatedSequence(
                seq_id=str(r["seq_id"]),
                sequence=str(r["sequence"]),
                cath_h=str(r["family_code"]),
                cath_t=str(r["fold_code"]),
            )
            for r in splits_map[key]
        ]
        arm_files[key] = save_packed_split_npz(splits_dir / fname, recs)

    n_tr = len(splits_map["train"])
    _atomic_save_npz(
        splits_dir / f"struct_targets_{arm_id}.npz",
        {
            "has_struct": np.ones(n_tr, dtype=np.bool_),
            "coords_flat": train_struct_arrays["cb_flat"].astype(np.float16),
            "offsets": train_struct_arrays["offsets"],
            "z1_flat": train_struct_arrays["z1_3di_flat"],
        },
    )

    # Unseen-fold 3D contact domains (folded unseen-fold representatives with >= 8 contacts)
    contact_npz: dict[str, np.ndarray] = {}
    contact_meta_domains: list[dict[str, Any]] = []
    seen_uf_fams: set[int] = set()
    for rec in splits_map["eval_unseen_fold"]:
        fid = int(rec["family_id"])
        if fid in seen_uf_fams:
            continue
        fam = ensemble.get_family(fid)
        if fam.primary_regime == "disordered_idr":
            continue
        morph = fam.morphs[int(rec["morph_idx"])]
        if int(morph.contact_edges_sep24.shape[0]) < 4:
            continue
        seen_uf_fams.add(fid)
        dom_id = str(rec["seq_id"])
        contact_npz[f"cb_{dom_id}"] = morph.cb_coords.astype(np.float32)
        contact_npz[f"mask_{dom_id}"] = np.ones(morph.length, dtype=np.bool_)
        contact_meta_domains.append(
            {
                "domain_id": dom_id,
                "sequence": str(rec["sequence"]),
                "length": int(morph.length),
                "cath_superfamily": fam.family_code,
                "cath_topology": fam.fold_code,
                "mean_plddt": 95.0,
                "n_contacts_sep24": int(morph.contact_edges_sep24.shape[0]),
                "source": "synthetic_gt_hetero_unseen_fold",
            }
        )

    _atomic_save_npz(benchmarks_dir / "unseen_fold_contacts.npz", contact_npz)
    contacts_meta = {
        "schema": "stage2_unseen_fold_contacts",
        "n_domains": len(contact_meta_domains),
        "n_distinct_topologies": len({d["cath_topology"] for d in contact_meta_domains}),
        "npz_file": "unseen_fold_contacts.npz",
        "domains": contact_meta_domains,
    }
    atomic_write_json_with_sha256(benchmarks_dir / "unseen_fold_contacts_meta.json", contacts_meta)

    # Single-mutant MegaScale-style JSON.gz view over unseen_fold & seen_family WTs
    # MegaScale convention is folding stability (more stable = positive, i.e. -Delta E_total),
    # explicitly aligned with `log P(mut) - log P(wt)` in `evaluate_natural_panmodal_milestone`.
    if int(ensemble.config.vocab_size) == VOCAB_AA:
        ms_domains: list[dict[str, Any]] = []
        for pfx, stratum_tag in (("seen_family", "seen_pool_natural"), ("unseen_fold", "unseen_fold_natural")):
            wt_ids = mut_npz_dict[f"{pfx}_wt_ids"]
            wt_seqs = mut_npz_dict[f"{pfx}_wt_sequences"]
            m_w = mut_npz_dict[f"{pfx}_mut_wt_index"]
            m_dbl = mut_npz_dict[f"{pfx}_mut_is_double"]
            m_pi = mut_npz_dict[f"{pfx}_mut_pos_i"]
            m_wi = mut_npz_dict[f"{pfx}_mut_wt_aa_i"]
            m_ai = mut_npz_dict[f"{pfx}_mut_aa_i"]
            m_tot = mut_npz_dict[f"{pfx}_delta_e_total"]
            for w_i in range(wt_ids.shape[0]):
                sel = np.flatnonzero((m_w == w_i) & (m_dbl == 0))
                if sel.size == 0:
                    continue
                variants = []
                for k in sel.tolist():
                    stab_y = round(float(-m_tot[k]), 5)
                    if stab_y == 0.0:
                        stab_y = 0.0
                    variants.append([int(m_pi[k]), AA20[int(m_wi[k])], AA20[int(m_ai[k])], stab_y])
                ms_domains.append(
                    {
                        "wt_name": str(wt_ids[w_i]),
                        "wildtype": str(wt_seqs[w_i]),
                        "length": len(str(wt_seqs[w_i])),
                        "kind": "synthetic_gt_hetero",
                        "stratum": stratum_tag,
                        "target_sign_convention": HETERO_MEGASCALE_TARGET_SIGN_CONVENTION,
                        "variants": variants,
                    }
                )
        ms_doc = {
            "schema": "stage2_megascale_ddg",
            "target_sign_convention": HETERO_MEGASCALE_TARGET_SIGN_CONVENTION,
            "max_wt_len": int(ensemble.config.max_chain_len),
            "n_domains": len(ms_domains),
            "n_variants_total": sum(len(d["variants"]) for d in ms_domains),
            "domains": ms_domains,
        }
        assert_no_forbidden_infra_strings(ms_doc, label="megascale_ddg.json.gz")
        ms_path = benchmarks_dir / "megascale_ddg.json.gz"
        tmp_ms_path = benchmarks_dir / f".megascale_ddg.json.gz.tmp.{os.getpid()}"
        with gzip.open(tmp_ms_path, "wt", encoding="utf-8", compresslevel=6) as gz_fh:
            json.dump(ms_doc, gz_fh, separators=(",", ":"), sort_keys=True)
        os.replace(tmp_ms_path, ms_path)

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "companion_schema": HETERO_BENCHMARK_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": {
            arm_id: {
                "arm_id": arm_id,
                "target_families": len(ensemble.seen_families),
                "realized_families": len(ensemble.seen_families),
                "splits": arm_files,
            }
        },
    }
    atomic_write_json_with_sha256(out_root / "bundle_manifest.json", bundle_manifest)


class HeteroSplitDataset(Dataset):
    """Variable-length PyTorch ``Dataset`` over a ``synthetic_gt_hetero`` split with 4-atom 3D & GT targets."""

    def __init__(
        self,
        *,
        split_name: str,
        split_npz: Mapping[str, np.ndarray],
        struct_npz: Mapping[str, np.ndarray],
    ) -> None:
        self.split_name = split_name
        self.tokens_flat = np.asarray(split_npz["tokens_flat"], dtype=np.uint8)
        self.offsets = np.asarray(split_npz["offsets"], dtype=np.int64)
        self.lengths = np.asarray(split_npz["lengths"], dtype=np.int32)
        self.ids = np.asarray(split_npz["ids"], dtype=str)
        self.family_codes = np.asarray(split_npz["cath_h"], dtype=str)
        self.fold_codes = np.asarray(split_npz["cath_t"], dtype=str)
        self.family_ids = np.asarray(split_npz["family_ids"], dtype=np.int32)
        self.fold_ids = np.asarray(split_npz["fold_ids"], dtype=np.int32)
        self.morph_indices = np.asarray(split_npz["morph_indices"], dtype=np.int16)
        self.primary_regime_ids = np.asarray(split_npz["primary_regime_ids"], dtype=np.uint8)
        self.exact_e_fold = np.asarray(split_npz["exact_e_fold"], dtype=np.float32)
        self.exact_e_hotspot = np.asarray(split_npz["exact_e_hotspot"], dtype=np.float32)
        self.exact_log_p_gt = np.asarray(split_npz["exact_log_p_gt"], dtype=np.float64)
        self.exact_nll_bits_per_res = np.asarray(split_npz["exact_nll_bits_per_res"], dtype=np.float32)
        self.family_h_gt_bits_per_res = np.asarray(split_npz["family_h_gt_bits_per_res"], dtype=np.float32)

        self.coords_ncaco_flat = np.asarray(struct_npz["coords_ncaco_flat"], dtype=np.float32)
        self.cb_flat = np.asarray(struct_npz["cb_flat"], dtype=np.float32)
        self.burial_flat = np.asarray(struct_npz["burial_flat"], dtype=np.float32)
        self.z1_3di_flat = np.asarray(struct_npz["z1_3di_flat"], dtype=np.uint8)
        self.ss_regime_flat = np.asarray(struct_npz["ss_regime_flat"], dtype=np.uint8)
        self.contact_edge_offsets = np.asarray(struct_npz["contact_edge_offsets"], dtype=np.int64)
        self.contact_edges_flat = np.asarray(struct_npz["contact_edges_flat"], dtype=np.int16)

    @property
    def n_sequences(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def total_tokens(self) -> int:
        return int(self.tokens_flat.shape[0])

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    def get_item_numpy(self, idx: int) -> dict[str, Any]:
        i = int(idx)
        if i < 0 or i >= self.n_sequences:
            raise IndexError(f"Index {i} out of range for split {self.split_name} (N={self.n_sequences})")
        s0, s1 = int(self.offsets[i]), int(self.offsets[i + 1])
        c0, c1 = int(self.contact_edge_offsets[i]), int(self.contact_edge_offsets[i + 1])
        L = s1 - s0
        cedges = self.contact_edges_flat[c0:c1]
        cmap = np.zeros((L, L), dtype=np.uint8)
        if cedges.shape[0] > 0:
            cmap[cedges[:, 0], cedges[:, 1]] = 1
            cmap[cedges[:, 1], cedges[:, 0]] = 1
        return {
            "seq_id": str(self.ids[i]),
            "tokens": self.tokens_flat[s0:s1].copy(),
            "length": L,
            "family_id": int(self.family_ids[i]),
            "fold_id": int(self.fold_ids[i]),
            "morph_idx": int(self.morph_indices[i]),
            "primary_regime": ID_TO_REGIME[int(self.primary_regime_ids[i])],
            "coords_ncaco": self.coords_ncaco_flat[s0:s1].copy(),
            "cb_coords": self.cb_flat[s0:s1].copy(),
            "burial": self.burial_flat[s0:s1].copy(),
            "z1_3di": self.z1_3di_flat[s0:s1].copy(),
            "ss_regime_ids": self.ss_regime_flat[s0:s1].copy(),
            "contact_edges_sep24": cedges.copy(),
            "contact_map_sep24": cmap,
            "exact_e_fold": float(self.exact_e_fold[i]),
            "exact_e_hotspot": float(self.exact_e_hotspot[i]),
            "exact_log_p_gt": float(self.exact_log_p_gt[i]),
            "exact_nll_bits_per_res": float(self.exact_nll_bits_per_res[i]),
            "family_h_gt_bits_per_res": float(self.family_h_gt_bits_per_res[i]),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        raw = self.get_item_numpy(idx)
        return {
            "seq": torch.from_numpy(raw["tokens"].astype(np.int64)),
            "valid_mask": torch.ones(int(raw["length"]), dtype=torch.bool),
            "family_id": torch.tensor(int(raw["family_id"]), dtype=torch.long),
            "fold_id": torch.tensor(int(raw["fold_id"]), dtype=torch.long),
            "coords_ncaco": torch.from_numpy(raw["coords_ncaco"]),
            "cb_coords": torch.from_numpy(raw["cb_coords"]),
            "burial": torch.from_numpy(raw["burial"]),
            "z1": torch.from_numpy(raw["z1_3di"].astype(np.int64)),
            "contact_map_sep24": torch.from_numpy(raw["contact_map_sep24"]),
            "exact_log_p_gt": torch.tensor(float(raw["exact_log_p_gt"]), dtype=torch.float64),
        }


def collate_hetero_padded_batch(
    items: Sequence[Mapping[str, torch.Tensor]],
    *,
    pad_token_id: int = 20,
    pad_z1_id: int = -1,
) -> dict[str, torch.Tensor]:
    """Collate variable-length ``HeteroSplitDataset`` items into padded tensors with ``valid_mask``."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty batch")
    max_len = max(int(it["seq"].shape[0]) for it in items)

    seq = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    valid_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    coords_ncaco = torch.full((bsz, max_len, 4, 3), float("nan"), dtype=torch.float32)
    cb_coords = torch.full((bsz, max_len, 3), float("nan"), dtype=torch.float32)
    burial = torch.zeros((bsz, max_len), dtype=torch.float32)
    z1 = torch.full((bsz, max_len), int(pad_z1_id), dtype=torch.long)

    for b, it in enumerate(items):
        ln = int(it["seq"].shape[0])
        seq[b, :ln] = it["seq"]
        valid_mask[b, :ln] = True
        coords_ncaco[b, :ln] = it["coords_ncaco"]
        cb_coords[b, :ln] = it["cb_coords"]
        burial[b, :ln] = it["burial"]
        z1[b, :ln] = it["z1"]

    return {
        "seq": seq,
        "valid_mask": valid_mask,
        "lengths": valid_mask.sum(dim=1),
        "family_id": torch.stack([it["family_id"] for it in items], dim=0),
        "fold_id": torch.stack([it["fold_id"] for it in items], dim=0),
        "coords_ncaco": coords_ncaco,
        "cb_coords": cb_coords,
        "burial": burial,
        "z1": z1,
        "exact_log_p_gt": torch.stack([it["exact_log_p_gt"] for it in items], dim=0),
    }


class HeteroSyntheticBenchmarkStore:
    """Reader and exact ground-truth evaluator for a frozen ``synthetic_gt_hetero`` directory."""

    VALID_SPLITS: tuple[str, ...] = (
        "train",
        "eval_train_sub",
        "eval_unseen_homolog",
        "eval_unseen_fold",
    )

    def __init__(self, bundle_dir: Path | str) -> None:
        self.root = Path(bundle_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.root}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != HETERO_BENCHMARK_SCHEMA:
            raise ValueError(
                f"Expected schema {HETERO_BENCHMARK_SCHEMA!r}, got {self.manifest.get('schema')!r}"
            )
        self._ensemble_cache: HeteroBenchmarkEnsemble | None = None
        self._split_cache: dict[str, HeteroSplitDataset] = {}

    def load_ensemble(self) -> HeteroBenchmarkEnsemble:
        if self._ensemble_cache is None:
            self._ensemble_cache = HeteroBenchmarkEnsemble.from_npz(self.root / "hamiltonian_families.npz")
        return self._ensemble_cache

    def get_split(self, split: str) -> HeteroSplitDataset:
        key = split.strip()
        if key not in self.VALID_SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {self.VALID_SPLITS}")
        if key not in self._split_cache:
            sp_path = self.root / "splits" / f"{key}.npz"
            st_path = self.root / "structures" / f"{key}_structures.npz"
            with np.load(sp_path, allow_pickle=False) as sp_z, np.load(st_path, allow_pickle=False) as st_z:
                sp_dict = {k: np.array(sp_z[k]) for k in sp_z.files}
                st_dict = {k: np.array(st_z[k]) for k in st_z.files}
            self._split_cache[key] = HeteroSplitDataset(
                split_name=key, split_npz=sp_dict, struct_npz=st_dict
            )
        return self._split_cache[key]


class HeteroSyntheticEvalSuite:
    """Exact ground-truth likelihood-gap, epistatic ``ddG``, and functional-hotspot evaluator."""

    def __init__(self, bundle_dir: Path | str) -> None:
        self.store = HeteroSyntheticBenchmarkStore(bundle_dir)
        panel_path = self.store.root / "benchmarks" / "mutational_assay_panel.npz"
        with np.load(panel_path, allow_pickle=False) as zf:
            self.panel: dict[str, np.ndarray] = {k: np.array(zf[k]) for k in zf.files}

    def get_mutational_panel(self, stratum: str = "seen_family") -> dict[str, np.ndarray]:
        pfx = "unseen_fold" if "unseen" in stratum.lower() else "seen_family"
        suffixes = (
            "wt_ids",
            "wt_sequences",
            "wt_family_ids",
            "wt_regimes",
            "mut_wt_index",
            "mut_is_double",
            "mut_is_hotspot",
            "mut_pos_i",
            "mut_pos_j",
            "mut_wt_aa_i",
            "mut_wt_aa_j",
            "mut_aa_i",
            "mut_aa_j",
            "ddg_fold",
            "delta_e_hotspot",
            "delta_e_total",
            "epistasis_fold",
            "epistasis_hotspot",
            "epistasis_total",
            "mut_labels",
        )
        return {k: self.panel[f"{pfx}_{k}"].copy() for k in suffixes}

    def evaluate_mutational_predictions(
        self,
        predicted_delta_e: np.ndarray,
        *,
        stratum: str = "seen_family",
    ) -> dict[str, float]:
        """Score model mutational destabilization scores against exact ``delta_e_total``, ``ddg_fold``, & hotspots."""
        p_dict = self.get_mutational_panel(stratum)
        gt_tot = p_dict["delta_e_total"].astype(np.float64)
        gt_fold = p_dict["ddg_fold"].astype(np.float64)
        gt_hot = p_dict["delta_e_hotspot"].astype(np.float64)
        pred = np.asarray(predicted_delta_e, dtype=np.float64).reshape(-1)
        if pred.shape != gt_tot.shape:
            raise ValueError(f"Shape mismatch: predicted {pred.shape} vs panel {gt_tot.shape}")

        is_dbl = p_dict["mut_is_double"] == 1
        is_hot = p_dict["mut_is_hotspot"] == 1
        wt_idx = p_dict["mut_wt_index"]
        n_wts = int(p_dict["wt_ids"].shape[0])

        per_wt_rhos = [
            spearman_corr(pred[wt_idx == w], gt_tot[wt_idx == w])
            for w in range(n_wts)
            if int(np.sum(wt_idx == w)) >= 3
        ]
        return {
            "mean_per_wt_spearman_rho": float(np.mean(per_wt_rhos)) if per_wt_rhos else 0.0,
            "global_total_spearman_rho": spearman_corr(pred, gt_tot),
            "global_total_pearson_r": pearson_corr(pred, gt_tot),
            "single_mutant_spearman_rho": spearman_corr(pred[~is_dbl], gt_tot[~is_dbl]) if np.any(~is_dbl) else 0.0,
            "double_mutant_spearman_rho": spearman_corr(pred[is_dbl], gt_tot[is_dbl]) if np.any(is_dbl) else 0.0,
            "fold_only_spearman_rho": spearman_corr(pred[~is_hot], gt_fold[~is_hot]) if np.any(~is_hot) else 0.0,
            "hotspot_subset_spearman_rho": spearman_corr(pred[is_hot], gt_tot[is_hot]) if np.any(is_hot) else 0.0,
            "hotspot_effect_spearman_rho": spearman_corr(pred[is_hot], gt_hot[is_hot]) if np.any(is_hot) else 0.0,
        }

    def evaluate_bayes_excess_bits(
        self,
        model_nll_bits_per_res: np.ndarray,
        *,
        split: str = "eval_unseen_fold",
    ) -> dict[str, Any]:
        """Compare model per-sequence NLL (``bits/res``) against exact ground-truth ``-log2 P_GT(S|F)/L``."""
        ds = self.store.get_split(split)
        pred_bpr = np.asarray(model_nll_bits_per_res, dtype=np.float64).reshape(-1)
        if pred_bpr.shape[0] != ds.n_sequences:
            raise ValueError(f"Expected {ds.n_sequences} scores for split {split!r}, got {pred_bpr.shape[0]}")

        gt_bpr = ds.exact_nll_bits_per_res.astype(np.float64)
        lens = ds.lengths.astype(np.float64)
        tot_tok = float(np.sum(lens))
        excess_per_seq = pred_bpr - gt_bpr

        by_regime: dict[str, float] = {}
        for reg_name, reg_id in REGIME_TO_ID.items():
            mask = ds.primary_regime_ids == reg_id
            if np.any(mask):
                w = lens[mask]
                by_regime[reg_name] = float(np.sum(w * excess_per_seq[mask]) / np.sum(w))

        return {
            "split": split,
            "token_weighted_model_bits_per_res": float(np.sum(lens * pred_bpr) / max(tot_tok, 1.0)),
            "token_weighted_gt_bits_per_res": float(np.sum(lens * gt_bpr) / max(tot_tok, 1.0)),
            "token_weighted_kl_excess_bits_per_res": float(np.sum(lens * excess_per_seq) / max(tot_tok, 1.0)),
            "excess_bits_per_res_by_regime": by_regime,
        }
