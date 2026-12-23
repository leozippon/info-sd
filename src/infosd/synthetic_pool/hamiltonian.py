"""Exact tractable block-tree protein Hamiltonian (K_global + K_cluster + K_instance).

The coherent_domains mode builds eight 48-site domains of rooted directed conditional stars
(two universal headers, eight roots with four leaves each, six signature sites),
with the zero-marginal bijective four-domain layout kept as an optional control.
The default motif model constructs a zero-burn-in, analytically normalized generative distribution over
canonical 20-AA sequences of length ``L = 256`` across ``M_seen = 4,096`` training
clusters and ``M_unseen = 512`` disjoint held-out clusters:

1. ``K_global`` (shared across all 4,608 clusters):
   - Local ``3/4/5-mer`` stereochemical grammar on 48 contiguous motif blocks
     (16 x 3-mer exact 20^3 tables, 16 x 4-mer 5-class stereochemical tables,
     16 x 5-mer 5-class stereochemical tables; 192 residues total).
   - Non-local ``3-hop`` compositional pairing rules on 16 disjoint 4-position
     long-range chords ``(i_0 -> i_1 -> i_2 -> i_3)`` with ``|i_{r+1} - i_r| >= 24``
     (in fact >= 42), where ``u_1 = g_1(S_{i_0}, S_{i_1})`` and
     ``u_2 = g_2(u_1, S_{i_2})`` determine the 3-hop target class ``u_3`` biasing
     ``S_{i_3}`` (64 residues total; ``192 + 64 = 256``).

2. ``K_cluster`` (per cluster ``m in 0..4607``, with cross-cluster motif sharing ``alpha``):
   - Compact 3D ``C_alpha`` fold scaffold ``X_scaffold[m]`` in ``R^{256 x 3}`` with
     exact ``3.80 A`` virtual bond steps, secondary structure segments, continuous
     residue burial ``b_i in [0, 1]``, and long-range contact map ``C_{ij}``
     (``|i - j| >= 24``, ``d_{ij} < 8.5 A``).
   - Site preferences ``h_i^{(m)}`` combining 3D burial/curvature propensity and
     sparse cluster conservation, plus up to ``K_contacts = 20`` disjoint long-range
     pairwise contact couplings ``J_{ij}^{(m)}`` drawn along ``C_{ij} = 1`` with
     at most one contact edge incident to each local motif block so every connected
     component remains an exact low-treewidth block-tree.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from ..core.amino_acids import AA20

SEQ_LEN: int = 256
VOCAB_AA: int = 20
H0_BITS: float = math.log2(float(VOCAB_AA))
LN2: float = math.log(2.0)

M_SEEN_FAMILIES: int = 4096
M_UNSEEN_FAMILIES: int = 512
M_TOTAL_FAMILIES: int = M_SEEN_FAMILIES + M_UNSEEN_FAMILIES  # 4608
SEQS_PER_SEEN_FAMILY: int = 96
N_TRAIN_SEQUENCES: int = M_SEEN_FAMILIES * SEQS_PER_SEEN_FAMILY  # 393,216
N_HOLDOUT_EVAL: int = 2048
SEQS_PER_UNSEEN_FAMILY: int = N_HOLDOUT_EVAL // M_UNSEEN_FAMILIES  # 4

CA_BOND_STEP_ANGSTROM: float = 3.80
CONTACT_MIN_SEQ_SEP: int = 24
CONTACT_CUTOFF_ANGSTROM: float = 8.50
MAX_COUPLED_CONTACTS_PER_FAMILY: int = 20

N_MULTIHOP_CHORDS: int = 16
N_BLOCKS_PER_ORDER: int = 16
N_LOCAL_BLOCKS: int = 3 * N_BLOCKS_PER_ORDER  # 48

VALID_M_TIERS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)
VALID_D_TIERS: tuple[int, ...] = (5_000_000, 25_000_000, 100_000_000)

# Directed conditional domain: headers at offsets 0..1, roots at 2..9, the four leaves of root r at
# 10 + 4r .. 13 + 4r, then the signature sites at 42..47.
DIRECTED_DOMAINS: int = 8
DIRECTED_HEADERS: int = 2
DIRECTED_ROOTS: int = 8
DIRECTED_LEAVES_PER_ROOT: int = 4
DIRECTED_PAIRS: int = DIRECTED_ROOTS * DIRECTED_LEAVES_PER_ROOT  # 32 directed (root -> leaf) pairs
DIRECTED_SIGNATURES: int = 6
DIRECTED_DOMAIN_LENGTH: int = DIRECTED_HEADERS + DIRECTED_ROOTS + DIRECTED_PAIRS + DIRECTED_SIGNATURES  # 48
# Calibrated against Gate 1 by true_demand.evaluate_gate_one.
DIRECTED_BETA_ANCHOR: float = 5.75
DIRECTED_BETA_ROOT: float = 2.3
DIRECTED_BETA_GROUP: float = 2.0
DIRECTED_BETA_PARTNER: float = 3.25
DIRECTED_BETA_CONS: float = 3.85
# Zero-marginal bijective control domain: two headers, cross-sheet contacts, five class pairs, signatures.
BIJECTIVE_DOMAIN_LENGTH: int = 64
BIJECTIVE_HEADERS: int = 2
BIJECTIVE_CHOICE_CONTACTS: int = 8
BIJECTIVE_FIXED_CONTACTS: int = 6
BIJECTIVE_SIGNATURES: int = 8

# Balanced 5-class partition of AA20 ("ACDEFGHIKLMNPQRSTVWY"), exactly 4 AAs per class:
#   0 (Aliphatic): A(0), I(7), L(9), V(17)
#   1 (Aromatic/S): C(1), F(4), M(10), W(18)
#   2 (Small/Turn): G(5), P(12), S(15), T(16)
#   3 (Basic/Amide+): H(6), K(8), N(11), R(14)
#   4 (Acidic/Polar-): D(2), E(3), Q(13), Y(19)
AA_TO_CLASS5_NP: np.ndarray = np.array(
    [0, 1, 4, 4, 1, 2, 3, 0, 3, 0, 1, 3, 2, 4, 3, 2, 2, 0, 1, 4],
    dtype=np.int64,
)

# Balanced 4-class partition of AA20, exactly 5 AAs per class (for 3-hop parity circuits):
#   0 (Hydrophobic core): A(0), I(7), L(9), M(10), V(17)
#   1 (Ring/Sulfur):      C(1), F(4), P(12), W(18), Y(19)
#   2 (Polar neutral):    G(5), N(11), Q(13), S(15), T(16)
#   3 (Ionizable):        D(2), E(3), H(6), K(8), R(14)
AA_TO_CLASS4_NP: np.ndarray = np.array(
    [0, 1, 3, 3, 1, 2, 3, 0, 3, 0, 0, 2, 1, 2, 3, 2, 2, 0, 1, 1],
    dtype=np.int64,
)

# Continuous 3D physicochemical sidechain coordinates [hydropathy, volume, charge/polarity]
# in AA20 alphabetical order ("ACDEFGHIKLMNPQRSTVWY"), standardized to zero mean / unit std.
_RAW_PHYSCHEM_20X3 = np.array(
    [
        [1.8, 88.6, 0.0],    # A
        [2.5, 108.5, 0.1],   # C
        [-3.5, 111.1, -1.0], # D
        [-3.5, 138.4, -1.0], # E
        [2.8, 189.9, 0.0],   # F
        [-0.4, 60.1, 0.0],   # G
        [-3.2, 153.2, 0.5],  # H
        [4.5, 166.7, 0.0],   # I
        [-3.9, 168.6, 1.0],  # K
        [3.8, 166.7, 0.0],   # L
        [1.9, 162.9, 0.0],   # M
        [-3.5, 114.1, 0.3],  # N
        [-1.6, 112.7, 0.0],  # P
        [-3.5, 143.8, 0.3],  # Q
        [-4.5, 173.4, 1.0],  # R
        [-0.8, 89.0, 0.2],   # S
        [-0.7, 116.1, 0.2],  # T
        [4.2, 140.0, 0.0],   # V
        [-0.9, 227.8, 0.1],  # W
        [-1.3, 193.6, 0.2],  # Y
    ],
    dtype=np.float32,
)
AA_PHYSCHEM_20X3: np.ndarray = (
    (_RAW_PHYSCHEM_20X3 - _RAW_PHYSCHEM_20X3.mean(axis=0, keepdims=True))
    / (_RAW_PHYSCHEM_20X3.std(axis=0, keepdims=True) + 1e-8)
).astype(np.float32)


@dataclass(frozen=True)
class HamiltonianConfig:
    """Hyperparameters governing the exact synthetic protein Hamiltonian."""

    master_seed: int = 20261129
    beta_3mer: float = 2.36
    beta_4mer: float = 2.26
    beta_5mer: float = 2.21
    beta_hop1_pair: float = 1.67
    beta_hop3_target: float = 4.24
    beta_burial: float = 1.16
    beta_secondary: float = 0.58
    beta_site_sparse: float = 2.15
    site_sparse_prob: float = 0.35
    beta_contact: float = 1.38
    motif_sharing_alpha: float = 1.0
    mode: str = "motif_sharing"
    beta_anchor: float = 0.0
    beta_cons: float = 0.0
    beta_root: float = 0.0
    beta_group: float = 0.0
    beta_partner: float = 0.0
    seq_len: int = SEQ_LEN
    n_domains: int = 0
    domain_length: int = 0
    zero_marginal_bijective: bool = False

    @classmethod
    def coherent_domains(cls, alpha: float, *, master_seed: int = 20261217,
                         zero_marginal_bijective: bool = False, n_domains: int | None = None):
        """Directed conditional stars by default, or the zero-marginal bijective control."""
        silent = dict(beta_3mer=0, beta_4mer=0, beta_5mer=0, beta_hop3_target=0, beta_site_sparse=0,
                      site_sparse_prob=0, beta_burial=0, beta_secondary=0)
        if zero_marginal_bijective:
            n_domains, length = n_domains or 4, BIJECTIVE_DOMAIN_LENGTH
            betas = dict(beta_hop1_pair=2.0, beta_anchor=6.5, beta_cons=4.2, beta_contact=4.0)
        else:
            n_domains, length = n_domains or DIRECTED_DOMAINS, DIRECTED_DOMAIN_LENGTH
            betas = dict(beta_hop1_pair=0, beta_contact=0, beta_anchor=DIRECTED_BETA_ANCHOR,
                         beta_root=DIRECTED_BETA_ROOT, beta_group=DIRECTED_BETA_GROUP,
                         beta_partner=DIRECTED_BETA_PARTNER, beta_cons=DIRECTED_BETA_CONS)
        return cls(
            master_seed=master_seed, motif_sharing_alpha=alpha, mode="coherent_domains",
            seq_len=n_domains * length, n_domains=n_domains, domain_length=length,
            zero_marginal_bijective=zero_marginal_bijective, **silent, **betas,
        )

    def __post_init__(self) -> None:
        if self.mode not in ("motif_sharing", "coherent_domains"):
            raise ValueError(f"Unknown synthetic mode {self.mode}")
        if not (0.0 < float(self.motif_sharing_alpha) <= 1.0) or not math.isfinite(
            float(self.motif_sharing_alpha)
        ):
            raise ValueError(
                f"motif_sharing_alpha must be in (0, 1], got {self.motif_sharing_alpha!r}"
            )
        if self.mode == "motif_sharing":
            if (self.seq_len, self.n_domains, self.domain_length, self.zero_marginal_bijective) != (SEQ_LEN, 0, 0, False):
                raise ValueError("The motif-sharing topology has a fixed length and no domains")
        else:
            length = BIJECTIVE_DOMAIN_LENGTH if self.zero_marginal_bijective else DIRECTED_DOMAIN_LENGTH
            if self.n_domains < 1 or self.domain_length != length or self.seq_len != self.n_domains * length:
                raise ValueError("Domain geometry does not match the contact mode")

    @property
    def contact_mode(self) -> str:
        return "zero_marginal_bijective" if self.zero_marginal_bijective else "directed_conditional"

    @property
    def domain_contacts(self) -> int:
        """Family pair factors per domain."""
        if self.zero_marginal_bijective:
            return BIJECTIVE_CHOICE_CONTACTS + BIJECTIVE_FIXED_CONTACTS
        return DIRECTED_PAIRS

    @property
    def leaves_per_root(self) -> int:
        """Consecutive pair factors that share one root. Bijective contacts are disjoint pairs."""
        return 1 if self.zero_marginal_bijective else DIRECTED_LEAVES_PER_ROOT

    @property
    def domain_signatures(self) -> int:
        return BIJECTIVE_SIGNATURES if self.zero_marginal_bijective else DIRECTED_SIGNATURES

    @property
    def domain_prior_bits(self) -> float:
        """Prior entropy of one domain table in bits."""
        if self.zero_marginal_bijective:
            return ((BIJECTIVE_CHOICE_CONTACTS + BIJECTIVE_FIXED_CONTACTS) * math.log2(math.factorial(VOCAB_AA))
                    + BIJECTIVE_CHOICE_CONTACTS + BIJECTIVE_SIGNATURES * H0_BITS)
        # One anchor per root, twenty partners per directed pair, plus the signature sites.
        return (DIRECTED_ROOTS + DIRECTED_PAIRS * VOCAB_AA + DIRECTED_SIGNATURES) * H0_BITS

    def domain_sites(self, offsets) -> np.ndarray:
        """Absolute sites at the given offsets of every domain."""
        starts = np.arange(self.n_domains)[:, None] * self.domain_length
        return (starts + np.asarray(offsets, dtype=np.int64)).reshape(-1)

    @property
    def signature_sites(self) -> np.ndarray:
        return self.domain_sites(np.arange(self.domain_length - self.domain_signatures, self.domain_length))

    @property
    def header_sites(self) -> np.ndarray:
        """Universal positional anchors. Header ``u`` of domain ``d`` favors residue ``(2 d + u) mod 20``."""
        return self.domain_sites(np.arange(BIJECTIVE_HEADERS if self.zero_marginal_bijective else DIRECTED_HEADERS))


@dataclass
class SyntheticHamiltonian:
    """Complete frozen parameters of ``K_global`` and ``K_cluster`` across all 4,608 clusters."""

    config: HamiltonianConfig
    # Universal topology (partition of 0..255 into 64 chord sites + 48 local motif blocks)
    multihop_chords: np.ndarray        # int32[16, 4], |i_{r+1} - i_r| >= 24
    blocks_3mer: np.ndarray            # int32[16, 3]
    blocks_4mer: np.ndarray            # int32[16, 4]
    blocks_5mer: np.ndarray            # int32[16, 5]
    # Universal local n-gram potentials (energies: lower = higher probability)
    e_3mer: np.ndarray                 # float32[16, 20, 20, 20]
    e_4mer_c5: np.ndarray              # float32[16, 5, 5, 5, 5]
    e_5mer_c5: np.ndarray              # float32[16, 5, 5, 5, 5, 5]
    # Universal 3-hop compositional lookup tables & potentials
    g1_table: np.ndarray               # uint8[16, 20, 20] -> u1 in 0..3
    g2_table: np.ndarray               # uint8[16, 4, 20]  -> u2 in 0..3
    g3_perm: np.ndarray                # uint8[16, 4]      -> u3 in 0..3
    e_hop1_pair: np.ndarray            # float32[16, 20, 20]
    e_hop3_target: np.ndarray          # float32[16, 4, 20]  indexed by (q, u2, s_i3)
    log_z_univ: float                  # exact universal log partition function (float64)
    # Family-specific 3D scaffolds & Hamiltonians (M_total = 4608: 0..4095 seen, 4096..4607 unseen)
    scaffolds_xyz: np.ndarray          # float32[M, L, 3], exact 3.80 A step
    burial: np.ndarray                 # float32[M, L] in [0, 1]
    local_geom_mu: np.ndarray          # float32[M, L, 3] (centered burial, curvature, torsion)
    contacts_packed: np.ndarray        # uint8[M, L, ceil(L / 8)] bit-packed C_{ij}
    site_fields: np.ndarray            # [M, L, 20] h_i^{(m)}(a)
    contact_edges: np.ndarray          # int16[M, K, 2] (-1, -1) if inactive
    contact_block_ids: np.ndarray      # int16[M, K, 2] block index 0..47 for each endpoint
    contact_rel_pos: np.ndarray        # int8[M, K, 2]  offset inside block
    contact_couplings: np.ndarray      # [M, K, 20, 20] J_{ij}^{(m)}(a, b)
    log_z_families: np.ndarray         # float64[4608] exact analytical log Z^{(m)}
    motif_table_ids: np.ndarray | None = None  # [M_train, 48 blocks or n_domains]
    domain_pairs: np.ndarray | None = None

    @property
    def seq_len(self) -> int:
        return int(self.site_fields.shape[1])

    def compute_distinct_motif_counts(
        self,
        m_tiers: tuple[int, ...] | list[int] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
    ) -> dict[int, int]:
        """Return exact count ``U(M)`` of distinct cluster motif tables across prefix ``0..M-1``."""
        out: dict[int, int] = {}
        if self.motif_table_ids is not None:
            m_avail = int(self.motif_table_ids.shape[0])
            for m_val in m_tiers:
                if int(m_val) <= m_avail:
                    sub = self.motif_table_ids[: int(m_val)]
                    out[int(m_val)] = int(
                        sum(int(np.unique(sub[:, b]).size) for b in range(sub.shape[1]))
                    )
        else:
            m_avail = int(self.scaffolds_xyz.shape[0])
            for m_val in m_tiers:
                if int(m_val) <= m_avail:
                    out[int(m_val)] = int(N_LOCAL_BLOCKS * int(m_val))
        return out

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Serialize all Hamiltonian arrays into a flat NumPy archive dictionary."""
        cfg_json = np.frombuffer(
            repr(self.config.__dict__).encode("utf-8"), dtype=np.uint8
        ).copy()
        out = {
            "config_Seed_and_betas": np.array(
                [
                    float(self.config.master_seed),
                    self.config.beta_3mer,
                    self.config.beta_4mer,
                    self.config.beta_5mer,
                    self.config.beta_hop1_pair,
                    self.config.beta_hop3_target,
                    self.config.beta_burial,
                    self.config.beta_secondary,
                    self.config.beta_site_sparse,
                    self.config.site_sparse_prob,
                    self.config.beta_contact,
                    self.config.motif_sharing_alpha,
                    self.config.beta_anchor,
                    self.config.beta_cons,
                    self.config.beta_root,
                    self.config.beta_group,
                    self.config.beta_partner,
                    float(self.config.zero_marginal_bijective),
                    float(self.config.n_domains),
                ],
                dtype=np.float64,
            ),
            "config_repr_bytes": cfg_json,
            "multihop_chords": self.multihop_chords,
            "blocks_3mer": self.blocks_3mer,
            "blocks_4mer": self.blocks_4mer,
            "blocks_5mer": self.blocks_5mer,
            "e_3mer": self.e_3mer,
            "e_4mer_c5": self.e_4mer_c5,
            "e_5mer_c5": self.e_5mer_c5,
            "g1_table": self.g1_table,
            "g2_table": self.g2_table,
            "g3_perm": self.g3_perm,
            "e_hop1_pair": self.e_hop1_pair,
            "e_hop3_target": self.e_hop3_target,
            "log_z_univ": np.array([self.log_z_univ], dtype=np.float64),
            "scaffolds_xyz": self.scaffolds_xyz,
            "burial": self.burial,
            "local_geom_mu": self.local_geom_mu,
            "contacts_packed": self.contacts_packed,
            "site_fields": self.site_fields,
            "contact_edges": self.contact_edges,
            "contact_block_ids": self.contact_block_ids,
            "contact_rel_pos": self.contact_rel_pos,
            "contact_couplings": self.contact_couplings,
            "log_z_families": self.log_z_families,
        }
        if self.motif_table_ids is not None:
            out["motif_table_ids"] = self.motif_table_ids
        if self.domain_pairs is not None:
            out["domain_pairs"] = self.domain_pairs
        return out

    @classmethod
    def from_npz(cls, path_or_npz: Any) -> SyntheticHamiltonian:
        """Load frozen ``SyntheticHamiltonian`` from ``hamiltonian_params.npz``."""
        data = np.load(path_or_npz, allow_pickle=False) if not isinstance(path_or_npz, MappingViewTypes) else path_or_npz
        arr = data["config_Seed_and_betas"]
        alpha = float(arr[11]) if len(arr) >= 12 else 1.0
        domain = "domain_pairs" in data
        if domain and len(arr) < 19:
            raise ValueError("Incompatible domain contacts. Regenerate the synthetic pool.")
        energy_dtype = np.float64 if domain else np.float32
        geometry = {}
        if domain:
            n_domains = int(round(float(arr[18])))
            seq_len = int(data["site_fields"].shape[1])
            geometry = dict(
                beta_root=float(arr[14]), beta_group=float(arr[15]), beta_partner=float(arr[16]),
                zero_marginal_bijective=bool(arr[17]), n_domains=n_domains, seq_len=seq_len,
                domain_length=seq_len // max(n_domains, 1),
            )
        cfg = HamiltonianConfig(
            **geometry,
            mode="coherent_domains" if domain else "motif_sharing",
            master_seed=int(round(float(arr[0]))),
            beta_3mer=float(arr[1]),
            beta_4mer=float(arr[2]),
            beta_5mer=float(arr[3]),
            beta_hop1_pair=float(arr[4]),
            beta_hop3_target=float(arr[5]),
            beta_burial=float(arr[6]),
            beta_secondary=float(arr[7]),
            beta_site_sparse=float(arr[8]),
            site_sparse_prob=float(arr[9]),
            beta_contact=float(arr[10]),
            motif_sharing_alpha=alpha,
            beta_anchor=float(arr[12]) if len(arr) > 12 else 0.0,
            beta_cons=float(arr[13]) if domain else 0.0,
        )
        if domain and data["contact_edges"].shape[1] != cfg.n_domains * cfg.domain_contacts:
            raise ValueError("Incompatible domain contacts. Regenerate the synthetic pool.")
        motif_ids = (
            np.array(data["motif_table_ids"], dtype=np.int32)
            if "motif_table_ids" in data
            else None
        )
        return cls(
            config=cfg,
            multihop_chords=np.array(data["multihop_chords"], dtype=np.int32),
            blocks_3mer=np.array(data["blocks_3mer"], dtype=np.int32),
            blocks_4mer=np.array(data["blocks_4mer"], dtype=np.int32),
            blocks_5mer=np.array(data["blocks_5mer"], dtype=np.int32),
            e_3mer=np.array(data["e_3mer"], dtype=np.float32),
            e_4mer_c5=np.array(data["e_4mer_c5"], dtype=np.float32),
            e_5mer_c5=np.array(data["e_5mer_c5"], dtype=np.float32),
            g1_table=np.array(data["g1_table"], dtype=np.uint8),
            g2_table=np.array(data["g2_table"], dtype=np.uint8),
            g3_perm=np.array(data["g3_perm"], dtype=np.uint8),
            e_hop1_pair=np.array(data["e_hop1_pair"], dtype=energy_dtype),
            e_hop3_target=np.array(data["e_hop3_target"], dtype=np.float32),
            log_z_univ=float(np.asarray(data["log_z_univ"]).reshape(-1)[0]),
            scaffolds_xyz=np.array(data["scaffolds_xyz"], dtype=np.float32),
            burial=np.array(data["burial"], dtype=np.float32),
            local_geom_mu=np.array(data["local_geom_mu"], dtype=np.float32),
            contacts_packed=np.array(data["contacts_packed"], dtype=np.uint8),
            site_fields=np.array(data["site_fields"], dtype=energy_dtype),
            contact_edges=np.array(data["contact_edges"], dtype=np.int16),
            contact_block_ids=np.array(data["contact_block_ids"], dtype=np.int16),
            contact_rel_pos=np.array(data["contact_rel_pos"], dtype=np.int8),
            contact_couplings=np.array(data["contact_couplings"], dtype=energy_dtype),
            log_z_families=np.array(data["log_z_families"], dtype=np.float64),
            motif_table_ids=motif_ids,
            domain_pairs=np.array(data["domain_pairs"]) if domain else None,
        )


MappingViewTypes = (dict, np.lib.npyio.NpzFile)


def _build_universal_topology(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition ``0..255`` into 16 4-pos chords (sep >= 42 >= 24) + 16x(3,4,5)-mer blocks.

    Each of 16 super-cells of width 16 follows the exact layout:
      ``[chord(1), 3-mer(3), chord(1), 4-mer(4), chord(1), 5-mer(5), chord(1)]`` (sum = 16).
    Zones 0..3 each span 4 super-cells (64 residues) containing 16 chord slots.
    Within each group of 4 chord slots, independent permutations connect zones 0->1->2->3
    so every hop separation satisfies ``|i_{r+1} - i_r| >= 64 - 15 = 49 >= 24`` while
    preventing constant-offset positional shortcuts.
    """
    chord_slots_by_zone: list[list[int]] = [[], [], [], []]
    blocks_3mer: list[list[int]] = []
    blocks_4mer: list[list[int]] = []
    blocks_5mer: list[list[int]] = []

    for sc in range(16):
        base = sc * 16
        zone = sc // 4
        # 1 + 3 + 1 + 4 + 1 + 5 + 1 = 16
        chord_slots_by_zone[zone].extend([base + 0, base + 4, base + 9, base + 15])
        blocks_3mer.append([base + 1, base + 2, base + 3])
        blocks_4mer.append([base + 5, base + 6, base + 7, base + 8])
        blocks_5mer.append([base + 10, base + 11, base + 12, base + 13, base + 14])

    chords = np.zeros((N_MULTIHOP_CHORDS, 4), dtype=np.int32)
    chords[:, 0] = np.array(chord_slots_by_zone[0], dtype=np.int32)
    for hop in (1, 2, 3):
        perm = np.zeros(N_MULTIHOP_CHORDS, dtype=np.int32)
        for band in range(4):
            lo = band * 4
            perm[lo : lo + 4] = lo + rng.permutation(4)
        chords[:, hop] = np.array(chord_slots_by_zone[hop], dtype=np.int32)[perm]

    # Hard verification of exact partition & minimum sequence separation >= 24
    all_positions = np.concatenate(
        [
            chords.reshape(-1),
            np.asarray(blocks_3mer, dtype=np.int32).reshape(-1),
            np.asarray(blocks_4mer, dtype=np.int32).reshape(-1),
            np.asarray(blocks_5mer, dtype=np.int32).reshape(-1),
        ]
    )
    if sorted(int(x) for x in all_positions) != list(range(SEQ_LEN)):
        raise AssertionError("Universal topology failed to partition 0..255 bijectively")
    diffs = chords[:, 1:] - chords[:, :-1]
    if int(diffs.min()) < CONTACT_MIN_SEQ_SEP:
        raise AssertionError(f"Chord hop separation {int(diffs.min())} < {CONTACT_MIN_SEQ_SEP}")

    return (
        chords,
        np.asarray(blocks_3mer, dtype=np.int32),
        np.asarray(blocks_4mer, dtype=np.int32),
        np.asarray(blocks_5mer, dtype=np.int32),
    )


def _zero_sum_marginalize_nd(table: np.ndarray) -> np.ndarray:
    """Project an N-D potential to zero-mean along every single-site axis (gauge fixing).

    Making higher-order universal potentials zero-mean on single-residue marginals
    ensures genuine multi-residue k-mer / multi-hop synergy rather than trivial 1-gram bias.
    """
    out = table.astype(np.float64, copy=True)
    for _ in range(3):
        out -= out.mean()
        for ax in range(out.ndim):
            axes_other = tuple(i for i in range(out.ndim) if i != ax)
            out -= out.mean(axis=axes_other, keepdims=True)
    return out.astype(np.float32)


def _build_universal_potentials(
    cfg: HamiltonianConfig,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Construct shared local 3/4/5-mer stereochemical potentials and 3-hop chord rules."""
    # 4 shared stereochemical motif archetypes cycled across the 16 blocks of each order
    n_arch = 4
    arch_3mer = np.zeros((n_arch, VOCAB_AA, VOCAB_AA, VOCAB_AA), dtype=np.float32)
    arch_4mer = np.zeros((n_arch, 5, 5, 5, 5), dtype=np.float32)
    arch_5mer = np.zeros((n_arch, 5, 5, 5, 5, 5), dtype=np.float32)

    c5 = AA_TO_CLASS5_NP
    # Stereochemical compatibility + fine-grained 20^3 3-mer motifs (helix cap, turn, beta-bulge, salt-triad)
    for a in range(n_arch):
        raw3 = rng.standard_normal((VOCAB_AA, VOCAB_AA, VOCAB_AA)).astype(np.float32) * 0.72
        # Add structured stereochemical 3-mer rules over (c5[s0], c5[s1], c5[s2])
        coarse3 = rng.standard_normal((5, 5, 5)).astype(np.float32) * 0.85
        structured3 = coarse3[c5[:, None, None], c5[None, :, None], c5[None, None, :]]
        arch_3mer[a] = cfg.beta_3mer * _zero_sum_marginalize_nd(raw3 + structured3)

        # 4-mer: combine 3-mer sub-terms + irreducible 4-mer helix i->i+3 / beta-turn motifs
        raw4 = rng.standard_normal((5, 5, 5, 5)).astype(np.float32) * 0.80
        sub3_l = rng.standard_normal((5, 5, 5)).astype(np.float32) * 0.55
        sub3_r = rng.standard_normal((5, 5, 5)).astype(np.float32) * 0.55
        comb4 = raw4 + sub3_l[:, :, :, None] + sub3_r[None, :, :, :]
        arch_4mer[a] = cfg.beta_4mer * _zero_sum_marginalize_nd(comb4)

        # 5-mer: combine 3-mer + 4-mer + irreducible 5-mer alpha-turn i->i+4 / amphipathic period
        raw5 = rng.standard_normal((5, 5, 5, 5, 5)).astype(np.float32) * 0.78
        sub4_l = rng.standard_normal((5, 5, 5, 5)).astype(np.float32) * 0.45
        sub4_r = rng.standard_normal((5, 5, 5, 5)).astype(np.float32) * 0.45
        # Amphipathic helix i -> i+4 hydrophobic/polar periodicity bonus
        i_idx = np.arange(5)[:, None, None, None, None]
        j_idx = np.arange(5)[None, None, None, None, :]
        amph = np.where(i_idx == j_idx, -0.65, 0.1625).astype(np.float32)
        comb5 = raw5 + sub4_l[:, :, :, :, None] + sub4_r[None, :, :, :, :] + amph
        arch_5mer[a] = cfg.beta_5mer * _zero_sum_marginalize_nd(comb5)

    e_3mer = np.stack([arch_3mer[b % n_arch] for b in range(N_BLOCKS_PER_ORDER)], axis=0)
    e_4mer_c5 = np.stack([arch_4mer[b % n_arch] for b in range(N_BLOCKS_PER_ORDER)], axis=0)
    e_5mer_c5 = np.stack([arch_5mer[b % n_arch] for b in range(N_BLOCKS_PER_ORDER)], axis=0)

    # Multi-hop (3-hop) Latin-square parity/complementarity tables over 4 balanced AA classes
    c4 = AA_TO_CLASS4_NP
    # Base 4x4 non-abelian / Latin-square tables so every row and column is a bijection of 0..3
    latin_base_1 = np.array(
        [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 1, 0], [3, 2, 0, 1]], dtype=np.uint8
    )
    latin_base_2 = np.array(
        [[0, 2, 3, 1], [2, 0, 1, 3], [3, 1, 2, 0], [1, 3, 0, 2]], dtype=np.uint8
    )

    g1_table = np.zeros((N_MULTIHOP_CHORDS, VOCAB_AA, VOCAB_AA), dtype=np.uint8)
    g2_table = np.zeros((N_MULTIHOP_CHORDS, 4, VOCAB_AA), dtype=np.uint8)
    g3_perm = np.zeros((N_MULTIHOP_CHORDS, 4), dtype=np.uint8)
    e_hop1_pair = np.zeros((N_MULTIHOP_CHORDS, VOCAB_AA, VOCAB_AA), dtype=np.float32)
    e_hop3_target = np.zeros((N_MULTIHOP_CHORDS, 4, VOCAB_AA), dtype=np.float32)

    for q in range(N_MULTIHOP_CHORDS):
        p_out1 = rng.permutation(4).astype(np.uint8)
        p_out2 = rng.permutation(4).astype(np.uint8)
        p_out3 = rng.permutation(4).astype(np.uint8)
        g3_perm[q] = p_out3

        l1 = p_out1[latin_base_1]
        g1_table[q] = l1[c4[:, None], c4[None, :]]

        l2 = p_out2[latin_base_2]
        g2_table[q] = l2[:, c4]

        # Symmetric 1-hop pairing preference preserving uniform u1 symmetry across the 4 states:
        # within each u1 class, favor specific fine-grained within-class residue pairs (salt bridge / packing)
        within_idx = np.zeros(VOCAB_AA, dtype=np.int64)
        for cls_id in range(4):
            members = np.flatnonzero(c4 == cls_id)
            within_idx[members] = np.arange(5)
        sub_match = (within_idx[:, None] + within_idx[None, :] + q) % 5 == 0
        pair_pot = np.where(sub_match, -1.0, 0.25).astype(np.float32)
        e_hop1_pair[q] = cfg.beta_hop1_pair * pair_pot

        # Strong 3-hop target specificity biasing S_{i_3} toward class u_3 = g3_perm[q, u_2]
        for u2 in range(4):
            u3 = int(p_out3[u2])
            match_c4 = (c4 == u3).astype(np.float32)
            # Zero-mean across 20 AAs for each u2 so uniform u2 induces uniform S_{i_3} marginal!
            centered = match_c4 - 0.25  # +0.75 on the 5 target AAs, -0.25 on the 15 others
            # Add fine-grained preference among the 5 AAs of target class u3 (zero-sum within u3)
            fine = np.zeros(VOCAB_AA, dtype=np.float32)
            members = np.flatnonzero(c4 == u3)
            fine_vals = np.array([-0.45, -0.20, 0.0, 0.25, 0.40], dtype=np.float32)
            fine[members] = fine_vals[(np.arange(5) + q + u2) % 5]
            e_hop3_target[q, u2] = cfg.beta_hop3_target * (-centered + 0.12 * fine)

    return (
        e_3mer,
        e_4mer_c5,
        e_5mer_c5,
        g1_table,
        g2_table,
        g3_perm,
        e_hop1_pair,
        e_hop3_target,
    )


def generate_compact_3d_scaffolds(
    n_families: int,
    *,
    seed: int,
    device: torch.device,
    families_per_fold: int = 8,
    batch_size: int = 576,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize ``n_families`` compact 3D ``C_alpha`` scaffolds with exact ``3.80 A`` steps.

    Organizes families into disjoint fold superfamilies of size ``families_per_fold``
    (``512`` seen folds -> ``4,096`` seen families; ``64`` completely disjoint unseen
    folds -> ``512`` unseen families). Each fold archetype is optimized on GPU for
    globular packing and steric clash avoidance, and each member family receives its
    own smooth internal-torsion structural variation preserving exact ``3.80 A`` steps.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n_steps = SEQ_LEN - 1  # 255 bond vectors
    n_folds = (n_families + families_per_fold - 1) // families_per_fold

    scaffolds = np.empty((n_families, SEQ_LEN, 3), dtype=np.float32)
    burial_all = np.empty((n_families, SEQ_LEN), dtype=np.float32)
    geom_mu_all = np.empty((n_families, SEQ_LEN, 3), dtype=np.float32)
    contacts_packed_all = np.empty((n_families, SEQ_LEN, SEQ_LEN // 8), dtype=np.uint8)

    idx_grid = torch.arange(SEQ_LEN, device=device)
    sep_mat = (idx_grid[:, None] - idx_grid[None, :]).abs()
    clash_mask = sep_mat >= 2
    nonlocal_burial_mask = sep_mat >= 6
    long_range_mask = sep_mat >= CONTACT_MIN_SEQ_SEP

    fold_theta = np.empty((n_folds, n_steps), dtype=np.float32)
    fold_phi = np.empty((n_folds, n_steps), dtype=np.float32)

    for start in range(0, n_folds, batch_size):
        end = min(n_folds, start + batch_size)
        bsz = end - start

        theta_init = np.zeros((bsz, n_steps), dtype=np.float32)
        phi_init = np.zeros((bsz, n_steps), dtype=np.float32)
        anchor_targets = np.zeros((bsz, SEQ_LEN, 3), dtype=np.float32)

        for b in range(bsz):
            n_sse = int(rng.integers(9, 14))
            boundaries = np.linspace(0, SEQ_LEN, n_sse + 1, dtype=np.int32)
            bundle_centers = rng.uniform(-9.5, 9.5, size=(n_sse, 3)).astype(np.float32)
            main_axis = rng.standard_normal(3).astype(np.float32)
            main_axis /= np.linalg.norm(main_axis) + 1e-8
            for s_idx in range(n_sse):
                t0, t1 = int(boundaries[s_idx]), int(boundaries[s_idx + 1])
                seg_len = max(1, t1 - t0)
                direction = main_axis if (s_idx % 2 == 0) else -main_axis
                perp = rng.standard_normal(3).astype(np.float32)
                perp -= np.dot(perp, direction) * direction
                perp /= np.linalg.norm(perp) + 1e-8
                cross_p = np.cross(direction, perp)

                is_helix = bool(rng.random() < 0.55)
                rise = 1.52 if is_helix else 3.15
                rad = 2.30 if is_helix else 0.75
                ang_step = 1.745 if is_helix else math.pi
                phase0 = float(rng.uniform(0.0, 2.0 * math.pi))

                local_t = np.arange(seg_len, dtype=np.float32) - 0.5 * (seg_len - 1)
                pts = (
                    bundle_centers[s_idx][None, :]
                    + local_t[:, None] * rise * direction[None, :]
                    + rad * np.cos(phase0 + local_t * ang_step)[:, None] * perp[None, :]
                    + rad * np.sin(phase0 + local_t * ang_step)[:, None] * cross_p[None, :]
                )
                anchor_targets[b, t0:t1] = pts

            diffs = anchor_targets[b, 1:] - anchor_targets[b, :-1]
            norms = np.linalg.norm(diffs, axis=-1) + 1e-6
            u = diffs / norms[:, None]
            theta_init[b] = np.arccos(np.clip(u[:, 2], -0.999, 0.999))
            phi_init[b] = np.arctan2(u[:, 1], u[:, 0])

        theta = torch.tensor(theta_init, dtype=torch.float32, device=device, requires_grad=True)
        phi = torch.tensor(phi_init, dtype=torch.float32, device=device, requires_grad=True)
        target_t = torch.tensor(anchor_targets, dtype=torch.float32, device=device)
        target_t = target_t - target_t.mean(dim=1, keepdim=True)

        opt = torch.optim.Adam([theta, phi], lr=0.075)
        for _ in range(45):
            opt.zero_grad()
            sin_th = torch.sin(theta)
            u_vec = torch.stack(
                [sin_th * torch.cos(phi), sin_th * torch.sin(phi), torch.cos(theta)],
                dim=-1,
            )
            steps = CA_BOND_STEP_ANGSTROM * u_vec
            xyz = torch.cat(
                [torch.zeros((bsz, 1, 3), device=device, dtype=torch.float32), torch.cumsum(steps, dim=1)],
                dim=1,
            )
            xyz_centered = xyz - xyz.mean(dim=1, keepdim=True)
            loss_template = ((xyz_centered - target_t) ** 2).mean()
            dmat = torch.cdist(xyz_centered, xyz_centered)
            clash = torch.relu(4.15 - dmat).masked_fill(~clash_mask[None, :, :], 0.0)
            loss_clash = (clash ** 2).sum(dim=(1, 2)).mean() * 0.15
            cos_bond = (u_vec[:, :-1] * u_vec[:, 1:]).sum(dim=-1)
            loss_angle = (torch.relu(-0.15 - cos_bond) ** 2 + torch.relu(cos_bond - 0.88) ** 2).mean() * 8.0
            rg = torch.sqrt((xyz_centered ** 2).sum(dim=-1).mean(dim=-1) + 1e-6)
            loss_rg = ((rg - 15.2) ** 2).mean() * 0.5
            (loss_template + loss_clash + loss_angle + loss_rg).backward()
            opt.step()

        fold_theta[start:end] = theta.detach().cpu().numpy()
        fold_phi[start:end] = phi.detach().cpu().numpy()

    # Expand each fold archetype into individual family scaffolds via smooth low-freq angle drift
    fam_fold_ids = np.arange(n_families) // families_per_fold
    freq = np.linspace(0.0, 3.0 * math.pi, n_steps, dtype=np.float32)[None, :]
    phase_a = rng.uniform(0.0, 2.0 * math.pi, size=(n_families, 1)).astype(np.float32)
    phase_b = rng.uniform(0.0, 2.0 * math.pi, size=(n_families, 1)).astype(np.float32)
    # Zero perturbation on member 0, smooth ~0.012 rad internal drift (~0.25 A scaffold RMSD) on homolog clades
    is_sub = ((np.arange(n_families) % families_per_fold) > 0).astype(np.float32)[:, None]
    fam_theta_all = fold_theta[fam_fold_ids] + is_sub * 0.011 * np.sin(freq + phase_a)
    fam_phi_all = fold_phi[fam_fold_ids] + is_sub * 0.011 * np.cos(1.3 * freq + phase_b)

    for start in range(0, n_families, batch_size):
        end = min(n_families, start + batch_size)
        bsz = end - start
        with torch.no_grad():
            th_t = torch.tensor(fam_theta_all[start:end], dtype=torch.float32, device=device)
            ph_t = torch.tensor(fam_phi_all[start:end], dtype=torch.float32, device=device)
            sin_th = torch.sin(th_t)
            u_vec = torch.stack(
                [sin_th * torch.cos(ph_t), sin_th * torch.sin(ph_t), torch.cos(th_t)],
                dim=-1,
            )
            steps = CA_BOND_STEP_ANGSTROM * u_vec
            xyz = torch.cat(
                [torch.zeros((bsz, 1, 3), device=device, dtype=torch.float32), torch.cumsum(steps, dim=1)],
                dim=1,
            )
            xyz = xyz - xyz.mean(dim=1, keepdim=True)

            dmat = torch.cdist(xyz, xyz)
            coord_num = (
                torch.sigmoid((10.5 - dmat) * 0.75)
                .masked_fill(~nonlocal_burial_mask[None, :, :], 0.0)
                .sum(dim=-1)
            )
            radial_dist = torch.norm(xyz, dim=-1)
            burial_raw = 0.65 * (coord_num - coord_num.mean(dim=-1, keepdim=True)) / (
                coord_num.std(dim=-1, keepdim=True) + 1e-5
            ) - 0.35 * (radial_dist - radial_dist.mean(dim=-1, keepdim=True)) / (
                radial_dist.std(dim=-1, keepdim=True) + 1e-5
            )
            burial_t = torch.sigmoid(1.35 * burial_raw)

            cos_kap = torch.zeros((bsz, SEQ_LEN), device=device, dtype=torch.float32)
            cos_kap[:, 1:-1] = (u_vec[:, :-1] * u_vec[:, 1:]).sum(dim=-1)
            n1 = torch.linalg.cross(u_vec[:, :-2], u_vec[:, 1:-1], dim=-1)
            n2 = torch.linalg.cross(u_vec[:, 1:-1], u_vec[:, 2:], dim=-1)
            n1 = n1 / (torch.norm(n1, dim=-1, keepdim=True) + 1e-6)
            n2 = n2 / (torch.norm(n2, dim=-1, keepdim=True) + 1e-6)
            cos_tau = torch.zeros((bsz, SEQ_LEN), device=device, dtype=torch.float32)
            sin_tau = torch.zeros((bsz, SEQ_LEN), device=device, dtype=torch.float32)
            cos_tau[:, 1:-2] = (n1 * n2).sum(dim=-1)
            sin_tau[:, 1:-2] = (torch.linalg.cross(n1, n2, dim=-1) * u_vec[:, 1:-1]).sum(dim=-1)

            geom_mu = torch.stack(
                [2.0 * burial_t - 1.0, cos_kap, 0.7 * cos_tau + 0.7 * sin_tau],
                dim=-1,
            )

            c_lr = ((dmat < CONTACT_CUTOFF_ANGSTROM) & long_range_mask[None, :, :]).cpu().numpy().astype(np.uint8)
            scaffolds[start:end] = xyz.cpu().numpy()
            burial_all[start:end] = burial_t.cpu().numpy()
            geom_mu_all[start:end] = geom_mu.cpu().numpy()
            contacts_packed_all[start:end] = np.packbits(c_lr, axis=-1)

    return scaffolds, burial_all, geom_mu_all, contacts_packed_all


def unpack_family_contact_maps(contacts_packed: np.ndarray, family_ids: np.ndarray | None = None) -> np.ndarray:
    """Unpack bit-packed ``uint8[..., L, ceil(L / 8)]`` contact maps into ``uint8[..., L, L]``."""
    sub = contacts_packed if family_ids is None else contacts_packed[family_ids]
    return np.unpackbits(sub, axis=-1)


def _build_family_hamiltonians(
    cfg: HamiltonianConfig,
    rng: np.random.Generator,
    *,
    blocks_3mer: np.ndarray,
    blocks_4mer: np.ndarray,
    blocks_5mer: np.ndarray,
    scaffolds_xyz: np.ndarray,
    burial: np.ndarray,
    local_geom_mu: np.ndarray,
    contacts_packed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct ``site_fields`` and block-disjoint 3D ``contact_couplings`` across all 4,608 families."""
    n_fam = scaffolds_xyz.shape[0]

    # Map every sequence position 0..255 to (block_id in 0..47 or -1 for chord, rel_pos)
    pos_to_block = np.full(SEQ_LEN, -1, dtype=np.int16)
    pos_to_rel = np.full(SEQ_LEN, -1, dtype=np.int8)
    all_blocks: list[np.ndarray] = []
    for b_idx in range(N_BLOCKS_PER_ORDER):
        all_blocks.append(blocks_3mer[b_idx])
    for b_idx in range(N_BLOCKS_PER_ORDER):
        all_blocks.append(blocks_4mer[b_idx])
    for b_idx in range(N_BLOCKS_PER_ORDER):
        all_blocks.append(blocks_5mer[b_idx])
    for blk_id, pos_arr in enumerate(all_blocks):
        for r_idx, p in enumerate(pos_arr):
            pos_to_block[int(p)] = blk_id
            pos_to_rel[int(p)] = r_idx

    # 1) Geometric amino-acid site fields from burial + secondary curvature/torsion (zero-mean across AAs)
    hydro = AA_PHYSCHEM_20X3[:, 0].copy()
    hydro -= hydro.mean()
    vol = AA_PHYSCHEM_20X3[:, 1].copy()
    vol -= vol.mean()
    pol = AA_PHYSCHEM_20X3[:, 2].copy()
    pol -= pol.mean()

    # Helix / turn / strand propensities (zero-mean across 20 AAs)
    w_geom = np.stack([hydro, 0.65 * vol - 0.45 * pol, 0.55 * pol + 0.35 * hydro], axis=0)  # [3, 20]
    w_geom -= w_geom.mean(axis=-1, keepdims=True)

    # local_geom_mu[:, :, 0] = 2*burial - 1 (zero-centered across buried/exposed)
    geom_centered = local_geom_mu - local_geom_mu.mean(axis=(0, 1), keepdims=True)
    scales = np.array([cfg.beta_burial, cfg.beta_secondary, cfg.beta_secondary], dtype=np.float32)
    h_geom = -np.einsum("nld,da->nla", geom_centered * scales[None, None, :], w_geom).astype(np.float32)

    # 2) Sparse family-specific evolutionary conservation fields (zero-mean across 20 AAs)
    active_mask = (rng.random((n_fam, SEQ_LEN)) < cfg.site_sparse_prob).astype(np.float32)
    raw_sparse = rng.standard_normal((n_fam, SEQ_LEN, VOCAB_AA)).astype(np.float32)
    raw_sparse -= raw_sparse.mean(axis=-1, keepdims=True)
    site_fields = h_geom + cfg.beta_site_sparse * active_mask[:, :, None] * raw_sparse

    # 3) Disjoint long-range 3D contact couplings along C_{ij} = 1 (at most 1 edge per local block)
    # Biophysical pairwise contact potential template (hydrophobic attraction + opposite-charge salt bridges)
    charge = np.zeros(VOCAB_AA, dtype=np.float32)
    for ch, val in (("D", -1.0), ("E", -1.0), ("K", 1.0), ("R", 1.0), ("H", 0.4)):
        charge[AA20.index(ch)] = val
    base_pair = (
        -0.55 * np.outer(hydro, hydro)
        + 0.45 * np.outer(charge, charge)
        + 0.18 * np.outer(vol, vol)
    ).astype(np.float32)
    base_pair = _zero_sum_marginalize_nd(base_pair)

    contact_edges = np.full((n_fam, MAX_COUPLED_CONTACTS_PER_FAMILY, 2), -1, dtype=np.int16)
    contact_block_ids = np.full((n_fam, MAX_COUPLED_CONTACTS_PER_FAMILY, 2), -1, dtype=np.int16)
    contact_rel_pos = np.full((n_fam, MAX_COUPLED_CONTACTS_PER_FAMILY, 2), -1, dtype=np.int8)
    contact_couplings = np.zeros(
        (n_fam, MAX_COUPLED_CONTACTS_PER_FAMILY, VOCAB_AA, VOCAB_AA), dtype=np.float32
    )

    non_chord_mask = pos_to_block >= 0
    ii, jj = np.triu_indices(SEQ_LEN, k=CONTACT_MIN_SEQ_SEP)
    valid_pair_slots = non_chord_mask[ii] & non_chord_mask[jj] & (pos_to_block[ii] != pos_to_block[jj])
    cand_i = ii[valid_pair_slots]
    cand_j = jj[valid_pair_slots]

    for m in range(n_fam):
        cmap = unpack_family_contact_maps(contacts_packed[m : m + 1])[0]
        active = cmap[cand_i, cand_j] == 1
        ai = cand_i[active]
        aj = cand_j[active]
        if ai.size == 0:
            continue
        # Rank candidate contacts by shortest 3D Euclidean distance
        diff = scaffolds_xyz[m, ai] - scaffolds_xyz[m, aj]
        dists = np.linalg.norm(diff, axis=-1)
        order = np.argsort(dists)
        used_blocks: set[int] = set()
        slot = 0
        for idx_ord in order:
            pi = int(ai[idx_ord])
            pj = int(aj[idx_ord])
            bi = int(pos_to_block[pi])
            bj = int(pos_to_block[pj])
            if bi in used_blocks or bj in used_blocks:
                continue
            used_blocks.add(bi)
            used_blocks.add(bj)
            contact_edges[m, slot, 0] = pi
            contact_edges[m, slot, 1] = pj
            contact_block_ids[m, slot, 0] = bi
            contact_block_ids[m, slot, 1] = bj
            contact_rel_pos[m, slot, 0] = pos_to_rel[pi]
            contact_rel_pos[m, slot, 1] = pos_to_rel[pj]

            dist_weight = float(np.clip((CONTACT_CUTOFF_ANGSTROM - dists[idx_ord]) / 3.0 + 0.55, 0.5, 1.45))
            coev = rng.standard_normal((VOCAB_AA, VOCAB_AA)).astype(np.float32) * 0.42
            coev = 0.5 * (coev + coev.T)
            j_mat = cfg.beta_contact * dist_weight * _zero_sum_marginalize_nd(base_pair + coev)
            contact_couplings[m, slot] = j_mat
            slot += 1
            if slot >= MAX_COUPLED_CONTACTS_PER_FAMILY:
                break

    return site_fields, contact_edges, contact_block_ids, contact_rel_pos, contact_couplings


def domain_assignments(m_train: int, alpha: float, seed: int, n_domains: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Sample ranks and reuse uniformly conditional on distinct tuples.

    After rank 1, the first shell spans 2..4. For alpha < 1, ranks 1 and 2 force ID
    zero, so fixing a two-family prefix would force a permanent duplicate.
    Draw constrained rows first, resampling a shell if its ranks force a collision.
    """
    if not 0.5 <= alpha <= 1 or m_train < (1 if alpha == 1 else 4):
        raise ValueError("Coherent domains require alpha in [0.5, 1] and at least four families for shared tables")
    rng = np.random.default_rng(seed)
    ranks = np.empty((m_train, n_domains), dtype=np.int32)
    ids = np.empty_like(ranks)
    ranks[0] = 1
    ids[0] = 0
    seen = {tuple(ids[0])}
    start = 1
    while start < m_train:
        stop = min(m_train, 2 * start if alpha == 1 else max(4, 2 * start))
        shell = np.arange(start + 1, stop + 1)
        for _ in range(256):
            r = np.column_stack([rng.permutation(shell) for _ in range(n_domains)])
            count = np.floor(r ** alpha).astype(int)
            opening = count > np.floor((r - 1) ** alpha)
            choices = np.where(opening, 1, count)
            proposed = set()
            # A stable order keeps the assignment identical across hosts.
            for i in np.argsort(np.log(choices).sum(axis=1), kind="stable"):
                for _ in range(64):
                    row = np.where(opening[i], count[i] - 1, rng.integers(choices[i]))
                    key = tuple(row)
                    if key not in seen and key not in proposed:
                        proposed.add(key)
                        ids[start + i] = row
                        break
                else:
                    break
            else:
                ranks[start:stop] = r
                seen.update(proposed)
                break
        else:
            raise RuntimeError(f"Cannot assign distinct archetype tuples through M={stop}")
        start = stop
    return ranks, ids


def _serpentine_lattice(length, layer, width):
    """Fold a serpentine sheet back and forth through stacked layers.

    Sites i and i + 2 * layer are two layers apart and directly above each other,
    which places every bijective contact pair within the cutoff.
    """
    i = np.arange(length)
    level = i // layer
    j = np.where(level % 2, layer - 1 - i % layer, i % layer)
    return np.column_stack((np.where(j // width % 2, width - 1 - j % width, j % width), j // width, level))


def directed_star_lattice() -> np.ndarray:
    """Unit-step self-avoiding path of one directed domain with every leaf within two steps of its root.

    The eight roots form a hairpin in the plane ``z = 0``, so the chain is back beside the first
    root when the leaves start. Each group of four leaves then wraps its own root, out along the
    first strand and back along the second. Headers lead in from below and signatures leave on top.
    """
    headers = [(0, 0, -2), (0, 0, -1)]
    roots = [(x, 0, 0) for x in range(4)] + [(x, 1, 0) for x in reversed(range(4))]
    leaves = [(-1, 1, 0), (-1, 0, 0), (-1, -1, 0), (0, -1, 0)]
    for x in (1, 2, 3):
        group = [(x, -1, 0), (x, -1, 1), (x, 0, 1), (x, 0, 2)]
        leaves += group if x % 2 else group[::-1]
    for x in (3, 2, 1, 0):
        group = [(x, 1, 2), (x, 1, 1), (x, 2, 1), (x, 2, 0)]
        leaves += group if x % 2 else group[::-1]
    signatures = [(0, 1, 3), (1, 1, 3), (2, 1, 3), (3, 1, 3), (3, 0, 3), (2, 0, 3)]
    return np.array(headers + roots + leaves + signatures)


def _domain_scaffolds(rng, size, lattice):
    """Perturb the unit bonds of a lattice path before integration."""
    length = len(lattice)
    bonds = np.diff(lattice, axis=0) + rng.uniform(-0.003, 0.003, (size, length - 1, 3))
    bonds *= CA_BOND_STEP_ANGSTROM / np.linalg.norm(bonds, axis=-1, keepdims=True)
    xyz = np.zeros((size, length, 3))
    xyz[:, 1:] = bonds.cumsum(axis=1)
    xyz -= xyz.mean(axis=1, keepdims=True)
    burial = np.exp(-np.square(xyz).sum(axis=2) / 64)
    geom = np.zeros_like(xyz)
    geom[..., 0] = 2 * burial - 1
    unit = bonds / CA_BOND_STEP_ANGSTROM
    geom[:, 1:-1, 1] = (unit[:, :-1] * unit[:, 1:]).sum(-1)
    normal = np.cross(unit[:, :-1], unit[:, 1:])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    cos_tau = (normal[:, :-1] * normal[:, 1:]).sum(-1)
    sin_tau = (np.cross(normal[:, :-1], normal[:, 1:]) * unit[:, 1:-1]).sum(-1)
    geom[:, 1:-2, 2] = 0.7 * (cos_tau + sin_tau)
    return xyz, burial, geom


def directed_group_masks() -> np.ndarray:
    """``[pair, a, b]`` mask of the universal class rule ``c5(b) == (c5(a) + pair % 5) % 5``."""
    c5 = AA_TO_CLASS5_NP
    shift = np.arange(DIRECTED_PAIRS) % 5
    return c5[None, None, :] == (c5[None, :, None] + shift[:, None, None]) % 5


def _log_normalize(logits: np.ndarray) -> np.ndarray:
    peak = logits.max(axis=-1, keepdims=True)
    return logits - peak - np.log(np.exp(logits - peak).sum(axis=-1, keepdims=True))


def directed_leaf_log_probability(cfg: HamiltonianConfig, partners: np.ndarray) -> np.ndarray:
    """``ln P(S_j = b | S_i = a, b*(a))`` for partner tables ``[..., pair, a]``, as ``[..., pair, a, b]``."""
    on_partner = np.arange(VOCAB_AA) == np.asarray(partners)[..., None]
    return _log_normalize(cfg.beta_group * directed_group_masks() + cfg.beta_partner * on_partner)


def directed_root_log_probability(cfg: HamiltonianConfig, anchors: np.ndarray) -> np.ndarray:
    """``ln P(S_i = a | a*)`` for anchors ``[...]``, as ``[..., a]``."""
    on_anchor = np.arange(VOCAB_AA) == np.asarray(anchors)[..., None]
    return cfg.beta_root * on_anchor - math.log(math.exp(cfg.beta_root) + VOCAB_AA - 1)


def directed_universal_leaf_log_probability(cfg: HamiltonianConfig) -> np.ndarray:
    """Unseen-family leaf law ``ln P_univ(b | a)`` per pair, averaging the partners uniformly.

    Averaging the anchors leaves the root uniform, and the leaves of a star stay independent given its root.
    """
    every_partner = np.broadcast_to(np.arange(VOCAB_AA)[:, None, None], (VOCAB_AA, DIRECTED_PAIRS, VOCAB_AA))
    return np.log(np.exp(directed_leaf_log_probability(cfg, every_partner)).mean(axis=0))


def _domain_streams(cfg: HamiltonianConfig, d: int) -> list[np.random.Generator]:
    """Structure, topology, contact and signature streams of one domain.

    Independent streams preserve table prefixes when the pool is extended.
    """
    return [np.random.default_rng(child) for child in np.random.SeedSequence([cfg.master_seed, d, 101]).spawn(4)]


def directed_domain_tables(cfg: HamiltonianConfig, d: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Root anchors ``[size, root]`` and partners ``[size, pair, a]`` of the first tables of domain ``d``."""
    draws = _domain_streams(cfg, d)[2].integers(VOCAB_AA, size=(size, DIRECTED_ROOTS + DIRECTED_PAIRS * VOCAB_AA))
    return draws[:, :DIRECTED_ROOTS], draws[:, DIRECTED_ROOTS:].reshape(size, DIRECTED_PAIRS, VOCAB_AA)


def _pack_domain_contacts(packed, contacts, index, start):
    """Write a domain's square contact block into byte-aligned columns of the packed maps."""
    length = contacts.shape[-1]
    low, high = start // 8 * 8, -(-(start + length) // 8) * 8
    padded = np.zeros((len(contacts), length, high - low), dtype=bool)
    padded[:, :, start - low : start - low + length] = contacts
    packed[:, start : start + length, low // 8 : high // 8] |= np.packbits(padded, axis=-1)[index]


def _build_domains(cfg, n_families, n_seen):
    """Shared domain tables with universal class structure and family pair factors."""
    _, ids = domain_assignments(n_seen, cfg.motif_sharing_alpha, cfg.master_seed, cfg.n_domains)
    n_tables = int(ids.max()) + 1
    unseen = np.arange(n_families - n_seen) + n_tables
    all_ids = np.vstack((ids, np.broadcast_to(unseen[:, None], (len(unseen), cfg.n_domains))))
    size = n_tables + len(unseen)
    length, n_contacts, n_signatures = cfg.domain_length, cfg.domain_contacts, cfg.domain_signatures
    bijective = cfg.zero_marginal_bijective
    if bijective:
        # Offsets 2..23 and 34..55 are reserved for cross-sheet contacts.
        pairs = cfg.domain_sites(np.arange(24, 34)).reshape(-1, 2)
        c5 = AA_TO_CLASS5_NP
        diff = (c5[None, :] - c5[:, None]) % 5
        rng = np.random.default_rng(cfg.master_seed + 1)
        universal = -cfg.beta_hop1_pair * (diff == rng.integers(5, size=(len(pairs), 1, 1)))
        lattice, min_separation = _serpentine_lattice(length, 16, 4), 16
    else:
        # Pair slot 4 r + u joins root r to its leaf u.
        root_offsets = DIRECTED_HEADERS + np.repeat(np.arange(DIRECTED_ROOTS, dtype=np.int16), DIRECTED_LEAVES_PER_ROOT)
        leaf_offsets = DIRECTED_HEADERS + DIRECTED_ROOTS + np.arange(DIRECTED_PAIRS, dtype=np.int16)
        pairs = np.stack((cfg.domain_sites(root_offsets), cfg.domain_sites(leaf_offsets)), axis=-1)
        universal = np.tile(-directed_universal_leaf_log_probability(cfg), (cfg.n_domains, 1, 1))
        # The first leaf follows its root after the remaining roots.
        lattice, min_separation = directed_star_lattice(), DIRECTED_ROOTS
    seq_len = cfg.seq_len
    xyz = np.empty((n_families, seq_len, 3), dtype=np.float32)
    burial = np.empty((n_families, seq_len), dtype=np.float32)
    geom = np.empty_like(xyz)
    fields = np.zeros((n_families, seq_len, VOCAB_AA))
    edges = np.empty((n_families, cfg.n_domains * n_contacts, 2), dtype=np.int16)
    couplings = np.empty((*edges.shape[:2], VOCAB_AA, VOCAB_AA))
    packed = np.zeros((n_families, seq_len, -(-seq_len // 8)), dtype=np.uint8)
    for d, index in enumerate(all_ids.T):
        structure, topology, contact, signature = _domain_streams(cfg, d)
        start = d * length
        sites = slice(start, start + length)
        slots = slice(d * n_contacts, (d + 1) * n_contacts)
        scaffold, depth, angles = _domain_scaffolds(structure, size, lattice)
        xyz[:, sites] = scaffold[index]
        burial[:, sites] = depth[index]
        geom[:, sites] = angles[index]
        favored = signature.integers(VOCAB_AA, size=(size, n_signatures, 1))
        np.put_along_axis(fields[:, sites][:, -n_signatures:], favored[index], -cfg.beta_cons, axis=2)
        if bijective:
            # Choose one edge per twin slot. The unused sites stay uniform and independent.
            left = np.empty((size, n_contacts), dtype=np.int16)
            left[:, :BIJECTIVE_CHOICE_CONTACTS] = (
                2 + 2 * np.arange(BIJECTIVE_CHOICE_CONTACTS)
                + topology.integers(2, size=(size, BIJECTIVE_CHOICE_CONTACTS))
            )
            left[:, BIJECTIVE_CHOICE_CONTACTS:] = 18 + np.arange(BIJECTIVE_FIXED_CONTACTS)
            permutations = contact.random((size, n_contacts, VOCAB_AA)).argsort(axis=-1)
            couplings[:, slots] = -cfg.beta_contact * (np.eye(VOCAB_AA)[permutations[index]] - 1 / VOCAB_AA)
            right = left + 32
        else:
            left = np.broadcast_to(root_offsets, (size, n_contacts))
            right = np.broadcast_to(leaf_offsets, (size, n_contacts))
            anchors, partners = directed_domain_tables(cfg, d, size)
            # The root field is -beta_root on its anchor. E_ij(a, b) = -ln P(b | a, b*(a)) is normalized
            # over b, so a star's leaves sum out exactly and its root marginal ignores the partners.
            root_fields = fields[:, start + DIRECTED_HEADERS : start + DIRECTED_HEADERS + DIRECTED_ROOTS]
            np.put_along_axis(root_fields, anchors[index][..., None], -cfg.beta_root, axis=2)
            for rows in np.array_split(np.arange(n_families), max(1, n_families // 256)):
                couplings[rows, slots] = -directed_leaf_log_probability(cfg, partners[index[rows]])
        edges[:, slots] = start + np.stack((left, right), axis=-1)[index]
        dist_sq = np.square(scaffold).sum(axis=-1)
        distances = dist_sq[:, :, None] + dist_sq[:, None, :] - 2 * scaffold @ scaffold.transpose(0, 2, 1)
        sep = np.arange(length)
        contacts = (distances < CONTACT_CUTOFF_ANGSTROM**2) & (np.abs(sep[:, None] - sep) >= min_separation)
        if not contacts[np.arange(size)[:, None], left, right].all():
            raise ValueError("Domain contact outside geometric cutoff")
        _pack_domain_contacts(packed, contacts, index, start)

    # Contacts connect singleton blocks, so block IDs are absolute sites.
    empty = np.empty(0)
    return SyntheticHamiltonian(
        config=cfg, domain_pairs=pairs, motif_table_ids=ids,
        multihop_chords=empty, blocks_3mer=empty, blocks_4mer=empty, blocks_5mer=empty,
        e_3mer=empty, e_4mer_c5=empty, e_5mer_c5=empty,
        g1_table=empty, g2_table=empty, g3_perm=empty, e_hop1_pair=universal, e_hop3_target=empty,
        scaffolds_xyz=xyz, burial=burial, local_geom_mu=geom,
        contacts_packed=packed, site_fields=fields, contact_edges=edges,
        contact_block_ids=edges, contact_rel_pos=np.zeros_like(edges, dtype=np.int8),
        contact_couplings=couplings, log_z_univ=0.0, log_z_families=np.zeros(n_families),
    )


class ExactBlockTreeSolver:
    """GPU-vectorized exact partition function, exact likelihood, and exact ancestral sampler."""

    def __init__(self, ham: SyntheticHamiltonian, device: torch.device | str = "cpu") -> None:
        self.ham = ham
        self.device = torch.device(device)

        self.c5 = torch.tensor(AA_TO_CLASS5_NP, dtype=torch.long, device=self.device)
        self.c4 = torch.tensor(AA_TO_CLASS4_NP, dtype=torch.long, device=self.device)
        # Class-5 membership index table [5, 4] (exact 4 AAs per class)
        c5_members = np.stack([np.flatnonzero(AA_TO_CLASS5_NP == k) for k in range(5)], axis=0)
        self.c5_members = torch.tensor(c5_members, dtype=torch.long, device=self.device)

        self.seq_len = ham.seq_len
        # The bijective control and the motif model add family terms to the universal energy.
        # Directed families replace the universal leaf law, which marginalizes their tables,
        # and keep only the universal headers.
        self.universal_in_family = ham.domain_pairs is None or ham.config.zero_marginal_bijective
        if ham.domain_pairs is not None:
            self.leaves = ham.config.leaves_per_root
            self.signatures = torch.as_tensor(ham.config.signature_sites, device=self.device)
            self.headers = torch.as_tensor(ham.config.header_sites, device=self.device)
            # Header h favors residue h mod 20 for any number of headers.
            self.header_fields = torch.zeros((len(self.headers), VOCAB_AA), dtype=torch.float64, device=self.device)
            order = torch.arange(len(self.headers), device=self.device)
            self.header_fields[order, order % VOCAB_AA] = -ham.config.beta_anchor
            self.pairs = torch.as_tensor(ham.domain_pairs, device=self.device)
            self.edges = torch.as_tensor(ham.contact_edges, device=self.device, dtype=torch.long)
            self.couplings = torch.as_tensor(ham.contact_couplings, device=self.device)
            self.e_hop1_pair = torch.as_tensor(ham.e_hop1_pair, device=self.device)
            # Leaf normalizer of every family pair per root state. It is constant for both contact modes.
            self.root_logits = torch.cat([
                torch.logsumexp(-chunk, dim=-1) for chunk in self.couplings.split(256)
            ]) if len(self.couplings) else self.couplings.new_zeros((0, self.edges.shape[1], VOCAB_AA))
            return

        self.chords = torch.tensor(ham.multihop_chords, dtype=torch.long, device=self.device)
        self.blocks_3mer = torch.tensor(ham.blocks_3mer, dtype=torch.long, device=self.device)
        self.blocks_4mer = torch.tensor(ham.blocks_4mer, dtype=torch.long, device=self.device)
        self.blocks_5mer = torch.tensor(ham.blocks_5mer, dtype=torch.long, device=self.device)

        self.e_3mer = torch.tensor(ham.e_3mer, dtype=torch.float64, device=self.device)
        self.e_4mer_c5 = torch.tensor(ham.e_4mer_c5, dtype=torch.float64, device=self.device)
        self.e_5mer_c5 = torch.tensor(ham.e_5mer_c5, dtype=torch.float64, device=self.device)

        self.g1_table = torch.tensor(ham.g1_table, dtype=torch.long, device=self.device)
        self.g2_table = torch.tensor(ham.g2_table, dtype=torch.long, device=self.device)
        self.g3_perm = torch.tensor(ham.g3_perm, dtype=torch.long, device=self.device)
        self.e_hop1_pair = torch.tensor(ham.e_hop1_pair, dtype=torch.float64, device=self.device)
        self.e_hop3_target = torch.tensor(ham.e_hop3_target, dtype=torch.float64, device=self.device)

        # Precompute indicator masks for chord DP: [16, 4_u1, 20, 20] and [16, 4_u2, 4_u1, 20]
        u_vals = torch.arange(4, device=self.device)
        self.g1_mask = self.g1_table[:, None, :, :] == u_vals[None, :, None, None]
        self.g2_mask = self.g2_table[:, None, :, :] == u_vals[None, :, None, None]

        # Precompute flattened coarse tuple grids for 4-mer [625, 4] and 5-mer [3125, 5]
        g4 = torch.cartesian_prod(*([torch.arange(5, device=self.device)] * 4))
        g5 = torch.cartesian_prod(*([torch.arange(5, device=self.device)] * 5))
        self.grid4 = g4  # [625, 4]
        self.grid5 = g5  # [3125, 5]
        self.e_4mer_flat = self.e_4mer_c5.reshape(N_BLOCKS_PER_ORDER, 625)
        self.e_5mer_flat = self.e_5mer_c5.reshape(N_BLOCKS_PER_ORDER, 3125)

    def _domain_stars(self, h, contact_block_ids, contact_couplings):
        """Eliminate independent rooted stars exactly, including arbitrary pinned fields.

        A star is one root ``i`` with ``m`` leaves ``j_1..j_m`` that are independent given the root, so

            ln Z_star = logsumexp_a [-h_i(a) + sum_u logsumexp_b (-E_u(a, b) - h_{j_u}(b))]

        costs ``O(20 * 20 * m)``. Consecutive pair slots share a root. Disjoint pairs are stars with one leaf.
        """
        h = h.clone()
        h[:, self.headers] += self.header_fields
        batch = torch.arange(len(h), device=self.device)[:, None]
        log_site = torch.logsumexp(-h, dim=-1)
        p = torch.softmax(-h, dim=-1)
        log_z = log_site.sum(dim=-1)
        factors = []
        if contact_block_ids is None or self.universal_in_family:
            factors.append((self.pairs.expand(len(h), -1, -1), self.e_hop1_pair))
        if contact_block_ids is not None:
            factors.append((contact_block_ids.to(self.device).long(), contact_couplings.to(self.device).double()))
        for edges, energy in factors:
            i, j = edges.unbind(-1)
            root = i[:, :: self.leaves]
            logits = -energy - h[batch, j, None, :]
            message = torch.logsumexp(logits, dim=-1)
            root_logits = -h[batch, root] + message.unflatten(1, (-1, self.leaves)).sum(dim=2)
            p_root = root_logits.softmax(-1)
            p[batch, root] = p_root
            given_root = p_root.repeat_interleave(self.leaves, dim=1)
            p[batch, j] = (given_root[..., None] * logits.softmax(-1)).sum(dim=-2)
            log_z += (torch.logsumexp(root_logits, -1) - log_site[batch, root]).sum(-1) - log_site[batch, j].sum(-1)
        return p, log_z

    def _header_energy(self, seqs):
        return self.header_fields.T.gather(0, seqs[:, self.headers]).sum(-1)

    def _shared_energy(self, seqs):
        """Universal terms inside every family energy. Directed families keep the headers alone."""
        if self.universal_in_family:
            return self.compute_universal_energy(seqs)
        return self._header_energy(seqs)

    def _sample_domains(self, fids, h, gen):
        batch = torch.arange(len(h), device=self.device)[:, None]
        seq = torch.randint(VOCAB_AA, h.shape[:2], generator=gen, device=self.device)
        if self.universal_in_family:
            # Universal class pairs have uniform marginals. Draw the right endpoint given the left.
            i, j = self.pairs.unbind(-1)
            rows = self.e_hop1_pair[torch.arange(len(i), device=self.device), seq[:, i]]
            seq[:, j] = self._sample_categorical_2d(-rows, gen)
        # Draw each star root from its exact marginal, then every leaf from the chosen row.
        # Gather only that row per contact, even when a family occurs many times.
        ids = torch.as_tensor(fids, device=self.device, dtype=torch.long)
        i, j = self.edges[ids].unbind(-1)
        slots = torch.arange(i.size(1), device=self.device)
        root = i[:, :: self.leaves]
        marginal = -h[batch, root] + self.root_logits[ids].unflatten(1, (-1, self.leaves)).sum(dim=2)
        seq[batch, root] = self._sample_categorical_2d(marginal, gen)
        rows = self.couplings[ids[:, None], slots, seq[batch, i]]
        seq[batch, j] = self._sample_categorical_2d(-rows, gen)
        seq[:, self.signatures] = self._sample_categorical_2d(-h[:, self.signatures], gen)
        seq[:, self.headers] = self._sample_categorical_2d(-self.header_fields.expand(len(h), -1, -1), gen)
        return seq.byte().cpu().numpy()

    @torch.no_grad()
    def compute_log_z_from_fields(
        self,
        site_fields: torch.Tensor,
        contact_block_ids: torch.Tensor | None = None,
        contact_rel_pos: torch.Tensor | None = None,
        contact_couplings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact analytical ``log Z`` in ``float64`` for batch ``B`` of site fields ``[B, L, 20]``."""
        h = site_fields.to(device=self.device, dtype=torch.float64)
        if self.ham.domain_pairs is not None:
            return self._domain_stars(h, contact_block_ids, contact_couplings)[1]
        bsz = h.shape[0]

        # 1) Exact 16 x 3-hop chords log Z: sum_{u1, u2} via tree elimination
        h_c = h[:, self.chords, :]  # [B, 16, 4, 20]
        # Pair (i_0, i_1) energy: [B, 16, 20, 20]
        neg_e01 = -(h_c[:, :, 0, :, None] + h_c[:, :, 1, None, :] + self.e_hop1_pair[None, :, :, :])
        # Group by u1 in 0..3 -> log_w1 [B, 16, 4]
        masked_01 = torch.where(
            self.g1_mask[None, :, :, :, :],
            neg_e01[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )
        log_w1 = torch.logsumexp(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1)  # [B, 16, 4]

        # Combine u1 with s_{i_2}: [B, 16, 4_u1, 20] -> group by u2 in 0..3 -> log_w2 [B, 16, 4]
        neg_12 = log_w1[:, :, :, None] - h_c[:, :, 2, None, :]
        masked_12 = torch.where(
            self.g2_mask[None, :, :, :, :],
            neg_12[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )
        log_w2 = torch.logsumexp(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1)  # [B, 16, 4]

        # Combine u2 with s_{i_3}: [B, 16, 4_u2, 20]
        neg_23 = log_w2[:, :, :, None] - h_c[:, :, 3, None, :] - self.e_hop3_target[None, :, :, :]
        log_z_chords = torch.logsumexp(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), dim=-1).sum(dim=-1)  # [B]

        # 2) Compute per-block uncoupled log Z [B, 48] AND per-position marginal log Z_blk(s_r) [B, 48, 5, 20]
        # Store marginal log Z_A(s_r) padded to max block length 5: [B, 48, 5, 20]
        block_log_z_marginal = torch.full(
            (bsz, N_LOCAL_BLOCKS, 5, VOCAB_AA), -1.0e30, dtype=torch.float64, device=self.device
        )
        block_log_z = torch.zeros((bsz, N_LOCAL_BLOCKS), dtype=torch.float64, device=self.device)

        # (a) 3-mer blocks (indices 0..15): exact [B, 16, 20, 20, 20]
        h3 = h[:, self.blocks_3mer, :]  # [B, 16, 3, 20]
        neg_e3 = -(
            self.e_3mer[None, :, :, :, :]
            + h3[:, :, 0, :, None, None]
            + h3[:, :, 1, None, :, None]
            + h3[:, :, 2, None, None, :]
        )
        block_log_z[:, 0:16] = torch.logsumexp(neg_e3.reshape(bsz, 16, 8000), dim=-1)
        block_log_z_marginal[:, 0:16, 0, :] = torch.logsumexp(neg_e3, dim=(3, 4))
        block_log_z_marginal[:, 0:16, 1, :] = torch.logsumexp(neg_e3, dim=(2, 4))
        block_log_z_marginal[:, 0:16, 2, :] = torch.logsumexp(neg_e3, dim=(2, 3))

        # Helper: log class-5 weights [B, n_blk, len_blk, 5] = log sum_{a in c5(k)} exp(-h[a])
        h4 = h[:, self.blocks_4mer, :]  # [B, 16, 4, 20]
        log_c4 = torch.logsumexp(-h4[:, :, :, self.c5_members], dim=-1)  # [B, 16, 4, 5]
        neg_e4_c = (
            -self.e_4mer_flat[None, :, :]
            + log_c4[:, :, 0, self.grid4[:, 0]]
            + log_c4[:, :, 1, self.grid4[:, 1]]
            + log_c4[:, :, 2, self.grid4[:, 2]]
            + log_c4[:, :, 3, self.grid4[:, 3]]
        )  # [B, 16, 625]
        block_log_z[:, 16:32] = torch.logsumexp(neg_e4_c, dim=-1)
        neg_e4_nd = neg_e4_c.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            # Marginal over the other 3 coarse variables -> [B, 16, 5], subtract own log_c4[:, :, r] & add -h4
            log_env_c = torch.logsumexp(neg_e4_nd, dim=sum_dims) - log_c4[:, :, r, :]
            block_log_z_marginal[:, 16:32, r, :] = log_env_c[:, :, self.c5] - h4[:, :, r, :]

        # (c) 5-mer blocks (indices 32..47): [B, 16, 3125]
        h5 = h[:, self.blocks_5mer, :]  # [B, 16, 5, 20]
        log_c5 = torch.logsumexp(-h5[:, :, :, self.c5_members], dim=-1)  # [B, 16, 5, 5]
        neg_e5_c = (
            -self.e_5mer_flat[None, :, :]
            + log_c5[:, :, 0, self.grid5[:, 0]]
            + log_c5[:, :, 1, self.grid5[:, 1]]
            + log_c5[:, :, 2, self.grid5[:, 2]]
            + log_c5[:, :, 3, self.grid5[:, 3]]
            + log_c5[:, :, 4, self.grid5[:, 4]]
        )  # [B, 16, 3125]
        block_log_z[:, 32:48] = torch.logsumexp(neg_e5_c, dim=-1)
        neg_e5_nd = neg_e5_c.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e5_nd, dim=sum_dims) - log_c5[:, :, r, :]
            block_log_z_marginal[:, 32:48, r, :] = log_env_c[:, :, self.c5] - h5[:, :, r, :]

        total_log_z = log_z_chords + block_log_z.sum(dim=-1)
        if contact_block_ids is None or contact_rel_pos is None or contact_couplings is None:
            return total_log_z

        # 3) Exact adjustment for disjoint inter-block contact edges:
        # Each active edge (A, rA) -- (B, rB) replaces (log Z_A + log Z_B) with
        # log sum_{a, b} exp(log Z_A(a) + log Z_B(b) - J(a, b)).
        blk_ids = contact_block_ids.to(device=self.device, dtype=torch.long)  # [B, K, 2]
        rel_ids = contact_rel_pos.to(device=self.device, dtype=torch.long)    # [B, K, 2]
        j_coup = contact_couplings.to(device=self.device, dtype=torch.float64)  # [B, K, 20, 20]

        active = blk_ids[:, :, 0] >= 0  # [B, K]
        safe_blk = blk_ids.clamp(min=0)
        safe_rel = rel_ids.clamp(min=0)

        b_arange = torch.arange(bsz, device=self.device)[:, None]
        log_za_vec = block_log_z_marginal[b_arange, safe_blk[:, :, 0], safe_rel[:, :, 0], :]  # [B, K, 20]
        log_zb_vec = block_log_z_marginal[b_arange, safe_blk[:, :, 1], safe_rel[:, :, 1], :]  # [B, K, 20]
        log_za_tot = block_log_z[b_arange, safe_blk[:, :, 0]]  # [B, K]
        log_zb_tot = block_log_z[b_arange, safe_blk[:, :, 1]]  # [B, K]

        joint_pair = log_za_vec[:, :, :, None] + log_zb_vec[:, :, None, :] - j_coup
        log_z_ab = torch.logsumexp(joint_pair.reshape(bsz, -1, 400), dim=-1)  # [B, K]
        delta_edge = torch.where(active, log_z_ab - log_za_tot - log_zb_tot, torch.zeros_like(log_z_ab))
        return total_log_z + delta_edge.sum(dim=-1)

    @torch.no_grad()
    def compute_universal_energy(self, sequences: torch.Tensor) -> torch.Tensor:
        """Compute exact universal energy ``E_univ(S)`` in ``float64`` for ``sequences [N, L]``."""
        seqs = sequences.to(device=self.device, dtype=torch.long)
        n_seq = seqs.shape[0]
        if self.ham.domain_pairs is not None:
            i, j = self.pairs.unbind(-1)
            slots = torch.arange(len(i), device=self.device)
            return self._header_energy(seqs) + self.e_hop1_pair[slots, seqs[:, i], seqs[:, j]].sum(-1)
        b_idx3 = torch.arange(N_BLOCKS_PER_ORDER, device=self.device)[None, :]

        # 3-mer
        s3 = seqs[:, self.blocks_3mer]  # [N, 16, 3]
        e3 = self.e_3mer[b_idx3, s3[:, :, 0], s3[:, :, 1], s3[:, :, 2]].sum(dim=-1)

        # 4-mer
        s4 = self.c5[seqs[:, self.blocks_4mer]]  # [N, 16, 4]
        e4 = self.e_4mer_c5[b_idx3, s4[:, :, 0], s4[:, :, 1], s4[:, :, 2], s4[:, :, 3]].sum(dim=-1)

        # 5-mer
        s5 = self.c5[seqs[:, self.blocks_5mer]]  # [N, 16, 5]
        e5 = self.e_5mer_c5[
            b_idx3, s5[:, :, 0], s5[:, :, 1], s5[:, :, 2], s5[:, :, 3], s5[:, :, 4]
        ].sum(dim=-1)

        # 3-hop chords
        sc = seqs[:, self.chords]  # [N, 16, 4]
        q_idx = torch.arange(N_MULTIHOP_CHORDS, device=self.device)[None, :]
        u1 = self.g1_table[q_idx, sc[:, :, 0], sc[:, :, 1]]
        u2 = self.g2_table[q_idx, u1, sc[:, :, 2]]
        e_c = (
            self.e_hop1_pair[q_idx, sc[:, :, 0], sc[:, :, 1]]
            + self.e_hop3_target[q_idx, u2, sc[:, :, 3]]
        ).sum(dim=-1)

        return (e3 + e4 + e5 + e_c).reshape(n_seq)

    @torch.no_grad()
    def compute_family_energy(
        self,
        sequences: torch.Tensor,
        family_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact paired ``E_true^{(m_n)}(S_n)`` for ``sequences [N, L]`` and ``family_ids [N]``."""
        seqs = sequences.to(device=self.device, dtype=torch.long)
        fids = family_ids.to(dtype=torch.long).cpu().numpy()
        e_univ = self._shared_energy(seqs)

        h_batch = torch.tensor(self.ham.site_fields[fids], dtype=torch.float64, device=self.device)
        e_sites = h_batch.gather(dim=-1, index=seqs[:, :, None]).squeeze(-1).sum(dim=-1)

        edges = torch.tensor(self.ham.contact_edges[fids], dtype=torch.long, device=self.device)
        coups = torch.tensor(self.ham.contact_couplings[fids], dtype=torch.float64, device=self.device)
        active = edges[:, :, 0] >= 0
        safe_edges = edges.clamp(min=0)
        si = seqs.gather(dim=1, index=safe_edges[:, :, 0])  # [N, K]
        sj = seqs.gather(dim=1, index=safe_edges[:, :, 1])  # [N, K]
        n_arange = torch.arange(seqs.shape[0], device=self.device)[:, None]
        k_arange = torch.arange(self.ham.contact_edges.shape[1], device=self.device)[None, :]
        j_vals = coups[n_arange, k_arange, si, sj]
        e_contacts = torch.where(active, j_vals, torch.zeros_like(j_vals)).sum(dim=-1)

        return e_univ + e_sites + e_contacts

    @torch.no_grad()
    def compute_all_families_nll_bits_per_res(
        self,
        sequences: torch.Tensor,
        *,
        family_range: tuple[int, int] = (0, M_SEEN_FAMILIES),
        fam_chunk_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate exact ``(E_true^{(m)}(S) + log Z^{(m)}) / (L ln 2)`` across ``m in [f_lo, f_hi)``.

        Returns ``(best_nll_bits_per_res, mixture_nll_bits_per_res, best_family_ids)``.
        """
        seqs = sequences.to(device=self.device, dtype=torch.long)
        n_seq = seqs.shape[0]
        f_lo, f_hi = int(family_range[0]), int(family_range[1])
        n_fams = f_hi - f_lo
        if n_fams <= 0:
            raise ValueError(f"Empty family_range={family_range}")

        e_univ = self._shared_energy(seqs)  # [N]
        dtype = torch.float64 if self.ham.domain_pairs is not None else torch.float32
        one_hot = torch.nn.functional.one_hot(seqs, num_classes=VOCAB_AA).to(dtype)
        one_hot_flat = one_hot.reshape(n_seq, self.seq_len * VOCAB_AA)

        all_nll_nats = torch.empty((n_seq, n_fams), dtype=torch.float64, device=self.device)
        k_arange = torch.arange(self.ham.contact_edges.shape[1], device=self.device)[None, :, None]

        for start in range(f_lo, f_hi, fam_chunk_size):
            end = min(f_hi, start + fam_chunk_size)
            c_sz = end - start
            # Fast GEMM for site fields: [N, 5120] @ [5120, c_sz]
            h_mat = torch.tensor(
                self.ham.site_fields[start:end].reshape(c_sz, self.seq_len * VOCAB_AA).T,
                dtype=dtype,
                device=self.device,
            )
            e_site_chunk = (one_hot_flat @ h_mat).to(torch.float64)  # [N, c_sz]

            # Vectorized gather for pairwise contacts per family
            edges_c = torch.tensor(self.ham.contact_edges[start:end], dtype=torch.long, device=self.device)  # [c_sz, K, 2]
            coups_c = torch.tensor(
                self.ham.contact_couplings[start:end], dtype=dtype, device=self.device
            )  # [c_sz, K, 20, 20]
            active_c = edges_c[:, :, 0] >= 0  # [c_sz, K]
            safe_e = edges_c.clamp(min=0)
            # seqs[:, safe_e[:, :, 0]] -> [N, c_sz, K] via flattened gather
            si = seqs[:, safe_e[:, :, 0].reshape(-1)].reshape(n_seq, c_sz, self.ham.contact_edges.shape[1])
            sj = seqs[:, safe_e[:, :, 1].reshape(-1)].reshape(n_seq, c_sz, self.ham.contact_edges.shape[1])
            c_arange = torch.arange(c_sz, device=self.device)[:, None, None]
            # Transpose [N, c_sz, K] -> [c_sz, K, N] for direct indexing into coups_c [c_sz, K, 20, 20]
            si_t = si.permute(1, 2, 0)
            sj_t = sj.permute(1, 2, 0)
            j_val = coups_c[c_arange, k_arange, si_t, sj_t]  # [c_sz, K, N]
            j_val = torch.where(active_c[:, :, None], j_val, torch.zeros_like(j_val))
            e_cont_chunk = j_val.sum(dim=1).T.to(torch.float64)  # [N, c_sz]

            log_z_c = torch.tensor(
                self.ham.log_z_families[start:end], dtype=torch.float64, device=self.device
            )[None, :]
            all_nll_nats[:, start - f_lo : end - f_lo] = (
                e_univ[:, None] + e_site_chunk + e_cont_chunk + log_z_c
            )

        best_nats, best_rel_idx = all_nll_nats.min(dim=-1)
        best_family_ids = best_rel_idx + f_lo
        log_mix_prob = torch.logsumexp(-all_nll_nats, dim=-1) - math.log(float(n_fams))
        denom = float(self.seq_len) * LN2
        return best_nats / denom, (-log_mix_prob) / denom, best_family_ids

    @torch.no_grad()
    def sample_equilibrium_sequences(
        self,
        family_ids: np.ndarray,
        *,
        seed: int,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Draw exact zero-burn-in equilibrium ancestral samples ``uint8[N, L]`` on GPU/CPU."""
        n_total = int(family_ids.shape[0])
        out = np.empty((n_total, self.seq_len), dtype=np.uint8)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        for start in range(0, n_total, batch_size):
            end = min(n_total, start + batch_size)
            fids = family_ids[start:end]
            out[start:end] = self._sample_batch(fids, gen)
        return out

    def _sample_categorical_2d(self, logits: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """Exact Gumbel-max categorical sampling over last dimension of ``logits [..., C]``."""
        orig_shape = logits.shape[:-1]
        n_cat = logits.shape[-1]
        flat = logits.reshape(-1, n_cat)
        u = torch.rand(flat.shape, dtype=torch.float64, device=self.device, generator=gen).clamp(
            1.0e-15, 1.0 - 1.0e-15
        )
        gumbel = -torch.log(-torch.log(u))
        return (flat + gumbel).argmax(dim=-1).reshape(orig_shape)

    @torch.no_grad()
    def _sample_batch(self, fids: np.ndarray, gen: torch.Generator) -> np.ndarray:
        bsz = int(fids.shape[0])
        h = torch.tensor(self.ham.site_fields[fids], dtype=torch.float64, device=self.device)  # [B, L, 20]
        if self.ham.domain_pairs is not None:
            return self._sample_domains(fids, h, gen)
        seqs = torch.zeros((bsz, self.seq_len), dtype=torch.long, device=self.device)
        b_arange = torch.arange(bsz, device=self.device)

        # 1) Ancestral sampling of 16 x 3-hop chords: sample (u2, s_i3) -> (u1, s_i2) -> (s_i0, s_i1)
        h_c = h[:, self.chords, :]  # [B, 16, 4, 20]
        neg_e01 = -(h_c[:, :, 0, :, None] + h_c[:, :, 1, None, :] + self.e_hop1_pair[None, :, :, :])
        masked_01 = torch.where(
            self.g1_mask[None, :, :, :, :],
            neg_e01[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )  # [B, 16, 4_u1, 20, 20]
        log_w1 = torch.logsumexp(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1)

        neg_12 = log_w1[:, :, :, None] - h_c[:, :, 2, None, :]
        masked_12 = torch.where(
            self.g2_mask[None, :, :, :, :],
            neg_12[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )  # [B, 16, 4_u2, 4_u1, 20]
        log_w2 = torch.logsumexp(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1)

        neg_23 = log_w2[:, :, :, None] - h_c[:, :, 3, None, :] - self.e_hop3_target[None, :, :, :]
        idx_23 = self._sample_categorical_2d(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), gen)
        u2_samp = idx_23 // VOCAB_AA
        s3_samp = idx_23 % VOCAB_AA

        q_arange = torch.arange(N_MULTIHOP_CHORDS, device=self.device)[None, :]
        b_grid = b_arange[:, None]
        logits_12 = masked_12[b_grid, q_arange, u2_samp].reshape(bsz, N_MULTIHOP_CHORDS, 80)
        idx_12 = self._sample_categorical_2d(logits_12, gen)
        u1_samp = idx_12 // VOCAB_AA
        s2_samp = idx_12 % VOCAB_AA

        logits_01 = masked_01[b_grid, q_arange, u1_samp].reshape(bsz, N_MULTIHOP_CHORDS, 400)
        idx_01 = self._sample_categorical_2d(logits_01, gen)
        s0_samp = idx_01 // VOCAB_AA
        s1_samp = idx_01 % VOCAB_AA

        seqs[:, self.chords[:, 0]] = s0_samp
        seqs[:, self.chords[:, 1]] = s1_samp
        seqs[:, self.chords[:, 2]] = s2_samp
        seqs[:, self.chords[:, 3]] = s3_samp

        # 2) Compute per-block marginal log Z_blk(s_r) [B, 48, 5, 20] so coupled contacts sample first
        block_log_z_marginal = torch.full(
            (bsz, N_LOCAL_BLOCKS, 5, VOCAB_AA), -1.0e30, dtype=torch.float64, device=self.device
        )

        h3 = h[:, self.blocks_3mer, :]  # [B, 16, 3, 20]
        neg_e3 = -(
            self.e_3mer[None, :, :, :, :]
            + h3[:, :, 0, :, None, None]
            + h3[:, :, 1, None, :, None]
            + h3[:, :, 2, None, None, :]
        )
        block_log_z_marginal[:, 0:16, 0, :] = torch.logsumexp(neg_e3, dim=(3, 4))
        block_log_z_marginal[:, 0:16, 1, :] = torch.logsumexp(neg_e3, dim=(2, 4))
        block_log_z_marginal[:, 0:16, 2, :] = torch.logsumexp(neg_e3, dim=(2, 3))

        h4 = h[:, self.blocks_4mer, :]
        log_c4 = torch.logsumexp(-h4[:, :, :, self.c5_members], dim=-1)
        neg_e4_c = (
            -self.e_4mer_flat[None, :, :]
            + log_c4[:, :, 0, self.grid4[:, 0]]
            + log_c4[:, :, 1, self.grid4[:, 1]]
            + log_c4[:, :, 2, self.grid4[:, 2]]
            + log_c4[:, :, 3, self.grid4[:, 3]]
        )
        neg_e4_nd = neg_e4_c.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e4_nd, dim=sum_dims) - log_c4[:, :, r, :]
            block_log_z_marginal[:, 16:32, r, :] = log_env_c[:, :, self.c5] - h4[:, :, r, :]

        h5 = h[:, self.blocks_5mer, :]
        log_c5 = torch.logsumexp(-h5[:, :, :, self.c5_members], dim=-1)
        neg_e5_c = (
            -self.e_5mer_flat[None, :, :]
            + log_c5[:, :, 0, self.grid5[:, 0]]
            + log_c5[:, :, 1, self.grid5[:, 1]]
            + log_c5[:, :, 2, self.grid5[:, 2]]
            + log_c5[:, :, 3, self.grid5[:, 3]]
            + log_c5[:, :, 4, self.grid5[:, 4]]
        )
        neg_e5_nd = neg_e5_c.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e5_nd, dim=sum_dims) - log_c5[:, :, r, :]
            block_log_z_marginal[:, 32:48, r, :] = log_env_c[:, :, self.c5] - h5[:, :, r, :]

        # 3) Sample coupled contact endpoints (S_i, S_j) jointly from exact 20x20 block-marginal posterior
        pinned_rel = torch.full((bsz, N_LOCAL_BLOCKS), -1, dtype=torch.long, device=self.device)
        pinned_aa = torch.full((bsz, N_LOCAL_BLOCKS), -1, dtype=torch.long, device=self.device)

        blk_ids = torch.tensor(self.ham.contact_block_ids[fids], dtype=torch.long, device=self.device)
        rel_ids = torch.tensor(self.ham.contact_rel_pos[fids], dtype=torch.long, device=self.device)
        j_coup = torch.tensor(self.ham.contact_couplings[fids], dtype=torch.float64, device=self.device)

        active = blk_ids[:, :, 0] >= 0
        safe_blk = blk_ids.clamp(min=0)
        safe_rel = rel_ids.clamp(min=0)
        log_za_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 0], safe_rel[:, :, 0], :]
        log_zb_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 1], safe_rel[:, :, 1], :]
        joint_pair = log_za_vec[:, :, :, None] + log_zb_vec[:, :, None, :] - j_coup
        pair_idx = self._sample_categorical_2d(
            joint_pair.reshape(bsz, MAX_COUPLED_CONTACTS_PER_FAMILY, 400), gen
        )
        aa_a = pair_idx // VOCAB_AA
        aa_b = pair_idx % VOCAB_AA

        for k in range(MAX_COUPLED_CONTACTS_PER_FAMILY):
            act_k = active[:, k]
            if not bool(act_k.any()):
                continue
            rows = b_arange[act_k]
            ba = safe_blk[act_k, k, 0]
            bb = safe_blk[act_k, k, 1]
            pinned_rel[rows, ba] = safe_rel[act_k, k, 0]
            pinned_aa[rows, ba] = aa_a[act_k, k]
            pinned_rel[rows, bb] = safe_rel[act_k, k, 1]
            pinned_aa[rows, bb] = aa_b[act_k, k]

        # 4) Condition each local block on its optional single pinned residue via -1e30 energy mask!
        # Since pinning (r, aa) simply masks h_block[b, blk, r, != aa] = +1e30, exact sampling is unified!
        aa_grid = torch.arange(VOCAB_AA, device=self.device)[None, None, None, :]

        # (a) Sample 3-mer blocks (0..15)
        r3_grid = torch.arange(3, device=self.device)[None, None, :, None]
        pin_r3 = pinned_rel[:, 0:16, None, None]
        pin_a3 = pinned_aa[:, 0:16, None, None]
        mask_pin3 = (pin_r3 >= 0) & (r3_grid == pin_r3) & (aa_grid != pin_a3)
        h3_cond = torch.where(mask_pin3, torch.full_like(h3, 1.0e25), h3)
        logits_3 = -(
            self.e_3mer[None, :, :, :, :]
            + h3_cond[:, :, 0, :, None, None]
            + h3_cond[:, :, 1, None, :, None]
            + h3_cond[:, :, 2, None, None, :]
        ).reshape(bsz, 16, 8000)
        idx3 = self._sample_categorical_2d(logits_3, gen)
        seqs[:, self.blocks_3mer[:, 0]] = idx3 // 400
        seqs[:, self.blocks_3mer[:, 1]] = (idx3 // 20) % 20
        seqs[:, self.blocks_3mer[:, 2]] = idx3 % 20

        # (b) Sample 4-mer blocks (16..31): first sample coarse 5^4 tuple, then fine AA within each class
        r4_grid = torch.arange(4, device=self.device)[None, None, :, None]
        pin_r4 = pinned_rel[:, 16:32, None, None]
        pin_a4 = pinned_aa[:, 16:32, None, None]
        mask_pin4 = (pin_r4 >= 0) & (r4_grid == pin_r4) & (aa_grid != pin_a4)
        h4_cond = torch.where(mask_pin4, torch.full_like(h4, 1.0e25), h4)
        log_c4_cond = torch.logsumexp(-h4_cond[:, :, :, self.c5_members], dim=-1)  # [B, 16, 4, 5]
        logits_4c = (
            -self.e_4mer_flat[None, :, :]
            + log_c4_cond[:, :, 0, self.grid4[:, 0]]
            + log_c4_cond[:, :, 1, self.grid4[:, 1]]
            + log_c4_cond[:, :, 2, self.grid4[:, 2]]
            + log_c4_cond[:, :, 3, self.grid4[:, 3]]
        )
        idx4_c = self._sample_categorical_2d(logits_4c, gen)  # [B, 16] in 0..624
        chosen_c4 = self.grid4[idx4_c]  # [B, 16, 4] in 0..4
        members4 = self.c5_members[chosen_c4]  # [B, 16, 4, 4]
        fine_logits4 = -h4_cond.gather(dim=-1, index=members4)  # [B, 16, 4, 4]
        fine_choice4 = self._sample_categorical_2d(fine_logits4, gen)  # [B, 16, 4] in 0..3
        s4_out = members4.gather(dim=-1, index=fine_choice4[:, :, :, None]).squeeze(-1)
        for r in range(4):
            seqs[:, self.blocks_4mer[:, r]] = s4_out[:, :, r]

        # (c) Sample 5-mer blocks (32..47)
        r5_grid = torch.arange(5, device=self.device)[None, None, :, None]
        pin_r5 = pinned_rel[:, 32:48, None, None]
        pin_a5 = pinned_aa[:, 32:48, None, None]
        mask_pin5 = (pin_r5 >= 0) & (r5_grid == pin_r5) & (aa_grid != pin_a5)
        h5_cond = torch.where(mask_pin5, torch.full_like(h5, 1.0e25), h5)
        log_c5_cond = torch.logsumexp(-h5_cond[:, :, :, self.c5_members], dim=-1)
        logits_5c = (
            -self.e_5mer_flat[None, :, :]
            + log_c5_cond[:, :, 0, self.grid5[:, 0]]
            + log_c5_cond[:, :, 1, self.grid5[:, 1]]
            + log_c5_cond[:, :, 2, self.grid5[:, 2]]
            + log_c5_cond[:, :, 3, self.grid5[:, 3]]
            + log_c5_cond[:, :, 4, self.grid5[:, 4]]
        )
        idx5_c = self._sample_categorical_2d(logits_5c, gen)
        chosen_c5 = self.grid5[idx5_c]  # [B, 16, 5]
        members5 = self.c5_members[chosen_c5]  # [B, 16, 5, 4]
        fine_logits5 = -h5_cond.gather(dim=-1, index=members5)
        fine_choice5 = self._sample_categorical_2d(fine_logits5, gen)
        s5_out = members5.gather(dim=-1, index=fine_choice5[:, :, :, None]).squeeze(-1)
        for r in range(5):
            seqs[:, self.blocks_5mer[:, r]] = s5_out[:, :, r]

        return seqs.cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def compute_exact_marginals_from_fields(
        self,
        site_fields: torch.Tensor,
        contact_block_ids: torch.Tensor | None = None,
        contact_rel_pos: torch.Tensor | None = None,
        contact_couplings: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact float64 single-site marginals ``p_site [B, L, 20]`` and ``log_z [B]`` via cavity BP."""
        h = site_fields.to(device=self.device, dtype=torch.float64)
        if self.ham.domain_pairs is not None:
            return self._domain_stars(h, contact_block_ids, contact_couplings)
        bsz = h.shape[0]
        p_site = torch.zeros((bsz, self.seq_len, VOCAB_AA), dtype=torch.float64, device=self.device)

        # 1) Exact 3-hop chords forward-backward
        h_c = h[:, self.chords, :]
        neg_e01 = -(h_c[:, :, 0, :, None] + h_c[:, :, 1, None, :] + self.e_hop1_pair[None, :, :, :])
        masked_01 = torch.where(
            self.g1_mask[None, :, :, :, :],
            neg_e01[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )
        log_w1 = torch.logsumexp(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1)

        neg_12 = log_w1[:, :, :, None] - h_c[:, :, 2, None, :]
        masked_12 = torch.where(
            self.g2_mask[None, :, :, :, :],
            neg_12[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=self.device),
        )
        log_w2 = torch.logsumexp(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1)

        neg_23 = log_w2[:, :, :, None] - h_c[:, :, 3, None, :] - self.e_hop3_target[None, :, :, :]
        log_z_chords = torch.logsumexp(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), dim=-1).sum(dim=-1)
        p_u2_s3 = torch.softmax(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 20
        )
        p_site[:, self.chords[:, 3], :] = p_u2_s3.sum(dim=2)
        p_u2 = p_u2_s3.sum(dim=3)

        p_u1_s2_cond = torch.softmax(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 4, 20
        )
        p_u1_s2 = (p_u2[:, :, :, None, None] * p_u1_s2_cond).sum(dim=2)
        p_site[:, self.chords[:, 2], :] = p_u1_s2.sum(dim=2)
        p_u1 = p_u1_s2.sum(dim=3)

        p_s01_cond = torch.softmax(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 20, 20
        )
        p_s01 = (p_u1[:, :, :, None, None] * p_s01_cond).sum(dim=2)
        p_site[:, self.chords[:, 0], :] = p_s01.sum(dim=3)
        p_site[:, self.chords[:, 1], :] = p_s01.sum(dim=2)

        # 2) Uncoupled local blocks & cavity fields
        block_log_z_marginal = torch.full(
            (bsz, N_LOCAL_BLOCKS, 5, VOCAB_AA), -1.0e30, dtype=torch.float64, device=self.device
        )
        block_log_z = torch.zeros((bsz, N_LOCAL_BLOCKS), dtype=torch.float64, device=self.device)

        h3 = h[:, self.blocks_3mer, :]
        neg_e3 = -(
            self.e_3mer[None, :, :, :, :]
            + h3[:, :, 0, :, None, None]
            + h3[:, :, 1, None, :, None]
            + h3[:, :, 2, None, None, :]
        )
        block_log_z[:, 0:16] = torch.logsumexp(neg_e3.reshape(bsz, 16, 8000), dim=-1)
        block_log_z_marginal[:, 0:16, 0, :] = torch.logsumexp(neg_e3, dim=(3, 4))
        block_log_z_marginal[:, 0:16, 1, :] = torch.logsumexp(neg_e3, dim=(2, 4))
        block_log_z_marginal[:, 0:16, 2, :] = torch.logsumexp(neg_e3, dim=(2, 3))

        h4 = h[:, self.blocks_4mer, :]
        log_c4 = torch.logsumexp(-h4[:, :, :, self.c5_members], dim=-1)
        neg_e4_c = (
            -self.e_4mer_flat[None, :, :]
            + log_c4[:, :, 0, self.grid4[:, 0]]
            + log_c4[:, :, 1, self.grid4[:, 1]]
            + log_c4[:, :, 2, self.grid4[:, 2]]
            + log_c4[:, :, 3, self.grid4[:, 3]]
        )
        block_log_z[:, 16:32] = torch.logsumexp(neg_e4_c, dim=-1)
        neg_e4_nd = neg_e4_c.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e4_nd, dim=sum_dims) - log_c4[:, :, r, :]
            block_log_z_marginal[:, 16:32, r, :] = log_env_c[:, :, self.c5] - h4[:, :, r, :]

        h5 = h[:, self.blocks_5mer, :]
        log_c5 = torch.logsumexp(-h5[:, :, :, self.c5_members], dim=-1)
        neg_e5_c = (
            -self.e_5mer_flat[None, :, :]
            + log_c5[:, :, 0, self.grid5[:, 0]]
            + log_c5[:, :, 1, self.grid5[:, 1]]
            + log_c5[:, :, 2, self.grid5[:, 2]]
            + log_c5[:, :, 3, self.grid5[:, 3]]
            + log_c5[:, :, 4, self.grid5[:, 4]]
        )
        block_log_z[:, 32:48] = torch.logsumexp(neg_e5_c, dim=-1)
        neg_e5_nd = neg_e5_c.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e5_nd, dim=sum_dims) - log_c5[:, :, r, :]
            block_log_z_marginal[:, 32:48, r, :] = log_env_c[:, :, self.c5] - h5[:, :, r, :]

        total_log_z = log_z_chords + block_log_z.sum(dim=-1)
        h_eff = h.clone()

        if contact_block_ids is not None and contact_rel_pos is not None and contact_couplings is not None:
            blk_ids = contact_block_ids.to(device=self.device, dtype=torch.long)
            rel_ids = contact_rel_pos.to(device=self.device, dtype=torch.long)
            j_coup = contact_couplings.to(device=self.device, dtype=torch.float64)
            active = blk_ids[:, :, 0] >= 0
            safe_blk = blk_ids.clamp(min=0)
            safe_rel = rel_ids.clamp(min=0)
            b_arange = torch.arange(bsz, device=self.device)
            b_grid = b_arange[:, None]
            log_za_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 0], safe_rel[:, :, 0], :]
            log_zb_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 1], safe_rel[:, :, 1], :]
            log_za_tot = block_log_z[b_grid, safe_blk[:, :, 0]]
            log_zb_tot = block_log_z[b_grid, safe_blk[:, :, 1]]
            joint_pair = log_za_vec[:, :, :, None] + log_zb_vec[:, :, None, :] - j_coup
            log_z_ab = torch.logsumexp(joint_pair.reshape(bsz, -1, 400), dim=-1)
            delta_edge = torch.where(active, log_z_ab - log_za_tot - log_zb_tot, torch.zeros_like(log_z_ab))
            total_log_z = total_log_z + delta_edge.sum(dim=-1)

            # Map (block, rel) -> sequence position for cavity update
            all_pos = torch.full((N_LOCAL_BLOCKS, 5), 0, dtype=torch.long, device=self.device)
            all_pos[0:16, 0:3] = self.blocks_3mer
            all_pos[16:32, 0:4] = self.blocks_4mer
            all_pos[32:48, 0:5] = self.blocks_5mer
            msg_a = torch.logsumexp(log_zb_vec[:, :, None, :] - j_coup, dim=-1)
            msg_b = torch.logsumexp(log_za_vec[:, :, :, None] - j_coup, dim=-2)
            for k in range(blk_ids.shape[1]):
                act_k = active[:, k]
                if not bool(act_k.any()):
                    continue
                rows = b_arange[act_k]
                pi = all_pos[safe_blk[act_k, k, 0], safe_rel[act_k, k, 0]]
                pj = all_pos[safe_blk[act_k, k, 1], safe_rel[act_k, k, 1]]
                h_eff[rows, pi, :] = h_eff[rows, pi, :] - msg_a[act_k, k, :]
                h_eff[rows, pj, :] = h_eff[rows, pj, :] - msg_b[act_k, k, :]

        # 3) Exact post-coupling local block marginals
        h3_e = h_eff[:, self.blocks_3mer, :]
        neg_e3_e = -(
            self.e_3mer[None, :, :, :, :]
            + h3_e[:, :, 0, :, None, None]
            + h3_e[:, :, 1, None, :, None]
            + h3_e[:, :, 2, None, None, :]
        )
        p3_nd = torch.softmax(neg_e3_e.reshape(bsz, 16, 8000), dim=-1).reshape(bsz, 16, 20, 20, 20)
        p_site[:, self.blocks_3mer[:, 0], :] = p3_nd.sum(dim=(3, 4))
        p_site[:, self.blocks_3mer[:, 1], :] = p3_nd.sum(dim=(2, 4))
        p_site[:, self.blocks_3mer[:, 2], :] = p3_nd.sum(dim=(2, 3))

        h4_e = h_eff[:, self.blocks_4mer, :]
        log_c4_e = torch.logsumexp(-h4_e[:, :, :, self.c5_members], dim=-1)
        neg_e4_e = (
            -self.e_4mer_flat[None, :, :]
            + log_c4_e[:, :, 0, self.grid4[:, 0]]
            + log_c4_e[:, :, 1, self.grid4[:, 1]]
            + log_c4_e[:, :, 2, self.grid4[:, 2]]
            + log_c4_e[:, :, 3, self.grid4[:, 3]]
        )
        p4_nd = torch.softmax(neg_e4_e, dim=-1).reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            p_cls = p4_nd.sum(dim=sum_dims)
            p_site[:, self.blocks_4mer[:, r], :] = p_cls[:, :, self.c5] * torch.exp(
                -h4_e[:, :, r, :] - log_c4_e[:, :, r, self.c5]
            )

        h5_e = h_eff[:, self.blocks_5mer, :]
        log_c5_e = torch.logsumexp(-h5_e[:, :, :, self.c5_members], dim=-1)
        neg_e5_e = (
            -self.e_5mer_flat[None, :, :]
            + log_c5_e[:, :, 0, self.grid5[:, 0]]
            + log_c5_e[:, :, 1, self.grid5[:, 1]]
            + log_c5_e[:, :, 2, self.grid5[:, 2]]
            + log_c5_e[:, :, 3, self.grid5[:, 3]]
            + log_c5_e[:, :, 4, self.grid5[:, 4]]
        )
        p5_nd = torch.softmax(neg_e5_e, dim=-1).reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            p_cls = p5_nd.sum(dim=sum_dims)
            p_site[:, self.blocks_5mer[:, r], :] = p_cls[:, :, self.c5] * torch.exp(
                -h5_e[:, :, r, :] - log_c5_e[:, :, r, self.c5]
            )

        return p_site, total_log_z

    @torch.no_grad()
    def compute_exact_mlm15_7pass_bayes_entropy(
        self,
        sequences: np.ndarray | torch.Tensor,
        family_ids: np.ndarray | torch.Tensor,
        *,
        eval_seed: int = 20261213,
        n_groups: int = 7,
        batch_size: int = 64,
    ) -> dict[str, float]:
        """Compute exact analytical 7-pass MLM-15% conditional Bayes entropies (L_H_mlm15*, L_F_mlm15*) vs AR."""
        seqs_np = np.asarray(sequences, dtype=np.int64)
        fids_np = np.asarray(family_ids, dtype=np.int64)
        n_seq = int(seqs_np.shape[0])
        if n_seq == 0:
            raise ValueError("Cannot compute MLM-15% Bayes entropy on empty sequences")

        # Build exact 7-pass disjoint mask groups per sequence
        groups_np = np.empty((n_seq, self.seq_len), dtype=np.int16)
        for i in range(n_seq):
            rng_i = np.random.Generator(np.random.PCG64([int(eval_seed), int(i)]))
            groups_np[i] = (rng_i.permutation(self.seq_len) % int(n_groups)).astype(np.int16)

        aa_grid = torch.arange(VOCAB_AA, device=self.device, dtype=torch.long)[None, None, :]
        pin_inf = torch.tensor(1.0e25, dtype=torch.float64, device=self.device)
        sum_mlm_h_bits = 0.0
        sum_mlm_f_bits = 0.0
        sum_ar_h_bits = 0.0
        sum_ar_f_bits = 0.0
        denom_seq = float(self.seq_len) * LN2

        for start in range(0, n_seq, batch_size):
            end = min(n_seq, start + batch_size)
            bsz = end - start
            s_t = torch.tensor(seqs_np[start:end], dtype=torch.long, device=self.device)
            f_sub = fids_np[start:end]
            f_t = torch.tensor(f_sub, dtype=torch.long, device=self.device)
            g_t = torch.tensor(groups_np[start:end], dtype=torch.long, device=self.device)

            # Exact joint AR chain-rule NLLs on the exact same sequences
            e_u = self.compute_universal_energy(s_t)
            e_f = self.compute_family_energy(s_t, f_t)
            lz_f = torch.tensor(self.ham.log_z_families[f_sub], dtype=torch.float64, device=self.device)
            sum_ar_f_bits += float(((e_u + float(self.ham.log_z_univ)) / denom_seq).sum().item())
            sum_ar_h_bits += float(((e_f + lz_f) / denom_seq).sum().item())

            h_fam = torch.tensor(self.ham.site_fields[f_sub], dtype=torch.float64, device=self.device)
            h_zero = torch.zeros_like(h_fam)
            c_blk = torch.tensor(self.ham.contact_block_ids[f_sub], dtype=torch.long, device=self.device)
            c_rel = torch.tensor(self.ham.contact_rel_pos[f_sub], dtype=torch.long, device=self.device)
            c_coup = torch.tensor(self.ham.contact_couplings[f_sub], dtype=torch.float64, device=self.device)

            not_obs_aa = aa_grid != s_t[:, :, None]  # [B, L, 20]
            b_bits_h = torch.zeros((bsz,), dtype=torch.float64, device=self.device)
            b_bits_f = torch.zeros((bsz,), dtype=torch.float64, device=self.device)
            for g in range(int(n_groups)):
                mask_g = g_t == g  # [B, L]
                obs_pin = (~mask_g)[:, :, None] & not_obs_aa
                h_fam_pin = torch.where(obs_pin, pin_inf, h_fam)
                h_univ_pin = torch.where(obs_pin, pin_inf, h_zero)

                p_h, _ = self.compute_exact_marginals_from_fields(h_fam_pin, c_blk, c_rel, c_coup)
                p_f, _ = self.compute_exact_marginals_from_fields(h_univ_pin)

                p_h_true = p_h.gather(dim=-1, index=s_t[:, :, None]).squeeze(-1).clamp(min=1e-300)
                p_f_true = p_f.gather(dim=-1, index=s_t[:, :, None]).squeeze(-1).clamp(min=1e-300)
                b_bits_h += torch.where(mask_g, -torch.log2(p_h_true), torch.zeros_like(p_h_true)).sum(dim=-1)
                b_bits_f += torch.where(mask_g, -torch.log2(p_f_true), torch.zeros_like(p_f_true)).sum(dim=-1)

            sum_mlm_h_bits += float((b_bits_h / float(self.seq_len)).sum().item())
            sum_mlm_f_bits += float((b_bits_f / float(self.seq_len)).sum().item())

        l_h_mlm = sum_mlm_h_bits / float(n_seq)
        l_f_mlm = sum_mlm_f_bits / float(n_seq)
        l_h_ar = sum_ar_h_bits / float(n_seq)
        l_f_ar = sum_ar_f_bits / float(n_seq)
        return {
            "L_H_mlm15_star": float(l_h_mlm),
            "L_F_mlm15_star": float(l_f_mlm),
            "L_H_ar_star": float(l_h_ar),
            "L_F_ar_star": float(l_f_ar),
            "mlm15_vs_ar_gap_H_bits_per_res": float(l_h_ar - l_h_mlm),
            "mlm15_vs_ar_gap_F_bits_per_res": float(l_f_ar - l_f_mlm),
            "n_sequences_evaluated": int(n_seq),
        }


def compute_multihop_circuit_targets(
    sequences: np.ndarray,
    ham: SyntheticHamiltonian,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ground-truth ``1-hop``, ``2-hop``, ``3-hop`` circuit labels.

    Returns:
      - ``hop1_chord``: ``uint8[N, 16]`` (values ``0..3`` at ``chords[:, 1]``)
      - ``hop2_chord``: ``uint8[N, 16]`` (values ``0..3`` at ``chords[:, 2]``)
      - ``hop3_chord``: ``uint8[N, 16]`` (values ``0..3`` at ``chords[:, 3]``)
      - ``pos_labels``: ``int8[N, 3, L]`` (``0..3`` at active hop positions, ``-1`` elsewhere)
    """
    seqs = np.asarray(sequences, dtype=np.int64)
    n_seq = seqs.shape[0]
    sc = seqs[:, ham.multihop_chords]  # [N, 16, 4]
    q_idx = np.arange(N_MULTIHOP_CHORDS)[None, :]
    u1 = ham.g1_table[q_idx, sc[:, :, 0], sc[:, :, 1]]  # uint8[N, 16]
    u2 = ham.g2_table[q_idx, u1, sc[:, :, 2]]           # uint8[N, 16]
    u3 = ham.g3_perm[q_idx, u2]                         # uint8[N, 16]

    pos_labels = np.full((n_seq, 3, ham.seq_len), -1, dtype=np.int8)
    pos_labels[:, 0, ham.multihop_chords[:, 1]] = u1.astype(np.int8)
    pos_labels[:, 1, ham.multihop_chords[:, 2]] = u2.astype(np.int8)
    pos_labels[:, 2, ham.multihop_chords[:, 3]] = u3.astype(np.int8)
    return u1, u2, u3, pos_labels


def _apply_motif_sharing(
    cfg: HamiltonianConfig,
    *,
    m_train: int,
    blocks_3mer: np.ndarray,
    blocks_4mer: np.ndarray,
    blocks_5mer: np.ndarray,
    site_fields: np.ndarray,
    contact_block_ids: np.ndarray,
    contact_couplings: np.ndarray,
) -> np.ndarray:
    """Apply cross-cluster motif-table sharing across ``B = 48`` block modules.

    For each block module ``b in 0..47``, clusters ``0..m_train-1`` are ordered by
    an independent seeded dyadic-shell permutation so every canonical prefix ``0..M-1``
    bijectively maps to ranks ``1..M``. Rank ``r`` opens a fresh motif table drawn
    i.i.d. from ``G_0`` when ``floor(r^alpha) > floor((r-1)^alpha)``, and otherwise
    reuses uniformly from the ``floor(r^alpha)`` opened tables in module ``b``.
    Unseen-fold clusters ``m >= m_train`` remain untouched (fresh draws from ``G_0``).
    """
    alpha = float(cfg.motif_sharing_alpha)
    table_ids = np.zeros((m_train, N_LOCAL_BLOCKS), dtype=np.int32)
    if alpha >= 1.0 - 1e-12:
        for b in range(N_LOCAL_BLOCKS):
            rng_b = np.random.Generator(np.random.PCG64(cfg.master_seed + 7919 + b))
            perm = np.arange(m_train, dtype=np.int32)
            lo = 0
            shell = 16
            while lo < m_train:
                hi = min(m_train, shell)
                perm[lo:hi] = lo + rng_b.permutation(hi - lo)
                lo = hi
                shell *= 2
            table_ids[:, b] = perm
        return table_ids

    pos_modules: list[list[int]] = []
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, blocks_3mer[sc])) + [base + 0, base + 4])
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, blocks_4mer[sc])) + [base + 9])
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, blocks_5mer[sc])) + [base + 15])

    site_raw = site_fields[:m_train].copy()
    coup_raw = contact_couplings[:m_train].copy()

    hydro = AA_PHYSCHEM_20X3[:, 0].copy()
    hydro -= hydro.mean()
    vol = AA_PHYSCHEM_20X3[:, 1].copy()
    vol -= vol.mean()
    charge = np.zeros(VOCAB_AA, dtype=np.float32)
    for ch, val in (("D", -1.0), ("E", -1.0), ("K", 1.0), ("R", 1.0), ("H", 0.4)):
        charge[AA20.index(ch)] = val
    base_pair = _zero_sum_marginalize_nd(
        (
            -0.55 * np.outer(hydro, hydro)
            + 0.45 * np.outer(charge, charge)
            + 0.18 * np.outer(vol, vol)
        ).astype(np.float32)
    )
    rng_j = np.random.Generator(np.random.PCG64(cfg.master_seed + 8881))

    # Index any existing G_0 contact coupling matrix for (m, b_owner) so opened tables reuse exact G_0 draws
    existing_j: dict[tuple[int, int], np.ndarray] = {}
    for m in range(m_train):
        for slot in range(contact_block_ids.shape[1]):
            bi = int(contact_block_ids[m, slot, 0])
            bj = int(contact_block_ids[m, slot, 1])
            if bi < 0:
                continue
            b_own = min(bi, bj)
            if (m, b_own) not in existing_j:
                existing_j[(m, b_own)] = coup_raw[m, slot].copy()

    j_tables: dict[tuple[int, int], np.ndarray] = {}
    for b in range(N_LOCAL_BLOCKS):
        rng_b = np.random.Generator(np.random.PCG64(cfg.master_seed + 7919 + b))
        perm = np.arange(m_train, dtype=np.int32)
        lo = 0
        shell = 16
        while lo < m_train:
            hi = min(m_train, shell)
            perm[lo:hi] = lo + rng_b.permutation(hi - lo)
            lo = hi
            shell *= 2

        opened_src: list[int] = []
        for r in range(1, m_train + 1):
            m = int(perm[r - 1])
            k_curr = int(math.floor(float(r) ** alpha))
            k_prev = int(math.floor(float(r - 1) ** alpha))
            if k_curr > k_prev or not opened_src:
                tid = len(opened_src)
                opened_src.append(m)
                if (m, b) in existing_j:
                    j_tables[(b, tid)] = existing_j[(m, b)]
                else:
                    coev = rng_j.standard_normal((VOCAB_AA, VOCAB_AA)).astype(np.float32) * 0.42
                    coev = 0.5 * (coev + coev.T)
                    dw = float(rng_j.uniform(0.65, 1.35))
                    j_tables[(b, tid)] = (
                        cfg.beta_contact * dw * _zero_sum_marginalize_nd(base_pair + coev)
                    )
            else:
                tid = int(rng_b.integers(0, len(opened_src)))
            table_ids[m, b] = tid
            src_m = opened_src[tid]
            site_fields[m, pos_modules[b], :] = site_raw[src_m, pos_modules[b], :]

    for m in range(m_train):
        for slot in range(contact_block_ids.shape[1]):
            bi = int(contact_block_ids[m, slot, 0])
            bj = int(contact_block_ids[m, slot, 1])
            if bi < 0:
                continue
            b_own = min(bi, bj)
            contact_couplings[m, slot] = j_tables[(b_own, int(table_ids[m, b_own]))]

    return table_ids


def build_synthetic_hamiltonian(
    config: HamiltonianConfig | None = None,
    *,
    n_families: int = M_TOTAL_FAMILIES,
    n_seen_families: int | None = None,
    device: torch.device | str = "cpu",
) -> SyntheticHamiltonian:
    """Build and analytically normalize the full ``SyntheticHamiltonian``."""
    cfg = config or HamiltonianConfig()
    dev = torch.device(device)
    eff_seen = (
        int(n_seen_families)
        if n_seen_families is not None
        else min(int(n_families), M_SEEN_FAMILIES)
    )
    eff_seen = max(0, min(int(n_families), eff_seen))
    if cfg.mode == "coherent_domains":
        ham = _build_domains(cfg, n_families, eff_seen)
        solver = ExactBlockTreeSolver(ham, dev)
        # Permuting the favored residue and pair shift preserves Z exactly.
        h = torch.as_tensor(ham.site_fields[:1], device=dev)
        ham.log_z_univ = solver.compute_log_z_from_fields(torch.zeros_like(h)).item()
        ham.log_z_families.fill(solver.compute_log_z_from_fields(
            h, torch.as_tensor(ham.contact_block_ids[:1]), None, torch.as_tensor(ham.contact_couplings[:1])
        ).item())
        return ham
    rng = np.random.Generator(np.random.PCG64(cfg.master_seed))

    chords, b3, b4, b5 = _build_universal_topology(rng)
    e3, e4, e5, g1, g2, g3, e_h1, e_h3 = _build_universal_potentials(cfg, rng)

    scaffolds, burial, geom_mu, contacts_packed = generate_compact_3d_scaffolds(
        n_families,
        seed=cfg.master_seed + 101,
        device=dev,
    )
    site_fields, c_edges, c_blks, c_rels, c_coups = _build_family_hamiltonians(
        cfg,
        rng,
        blocks_3mer=b3,
        blocks_4mer=b4,
        blocks_5mer=b5,
        scaffolds_xyz=scaffolds,
        burial=burial,
        local_geom_mu=geom_mu,
        contacts_packed=contacts_packed,
    )

    motif_table_ids: np.ndarray | None = None
    if eff_seen > 0:
        motif_table_ids = _apply_motif_sharing(
            cfg,
            m_train=eff_seen,
            blocks_3mer=b3,
            blocks_4mer=b4,
            blocks_5mer=b5,
            site_fields=site_fields,
            contact_block_ids=c_blks,
            contact_couplings=c_coups,
        )

    # Instantiate temporary Hamiltonian with placeholder log_z, then solve exact float64 log_z!
    ham = SyntheticHamiltonian(
        config=cfg,
        multihop_chords=chords,
        blocks_3mer=b3,
        blocks_4mer=b4,
        blocks_5mer=b5,
        e_3mer=e3,
        e_4mer_c5=e4,
        e_5mer_c5=e5,
        g1_table=g1,
        g2_table=g2,
        g3_perm=g3,
        e_hop1_pair=e_h1,
        e_hop3_target=e_h3,
        log_z_univ=0.0,
        scaffolds_xyz=scaffolds,
        burial=burial,
        local_geom_mu=geom_mu,
        contacts_packed=contacts_packed,
        site_fields=site_fields,
        contact_edges=c_edges,
        contact_block_ids=c_blks,
        contact_rel_pos=c_rels,
        contact_couplings=c_coups,
        log_z_families=np.zeros(n_families, dtype=np.float64),
        motif_table_ids=motif_table_ids,
    )

    solver = ExactBlockTreeSolver(ham, device=dev)
    zero_field = torch.zeros((1, ham.seq_len, VOCAB_AA), dtype=torch.float64, device=dev)
    ham.log_z_univ = float(solver.compute_log_z_from_fields(zero_field).item())

    log_z_fams = np.empty(n_families, dtype=np.float64)
    chunk = 512
    for start in range(0, n_families, chunk):
        end = min(n_families, start + chunk)
        lz = solver.compute_log_z_from_fields(
            torch.tensor(site_fields[start:end], dtype=torch.float64, device=dev),
            torch.tensor(c_blks[start:end], dtype=torch.long, device=dev),
            torch.tensor(c_rels[start:end], dtype=torch.long, device=dev),
            torch.tensor(c_coups[start:end], dtype=torch.float64, device=dev),
        )
        log_z_fams[start:end] = lz.cpu().numpy()
    ham.log_z_families = log_z_fams
    return ham


RULEBOOK_ADDRESS = 4
RULEBOOK_TARGETS = 28
RULEBOOK_BLOCKS = 12
RULEBOOK_LENGTH = RULEBOOK_BLOCKS * (RULEBOOK_ADDRESS + RULEBOOK_TARGETS)
RULEBOOK_MAX_BITS = 1_500_000


def global_rulebook_layout(B_bits):
    """Return active symbol count and public number of address words per row.

    A uniform draw from all 20**4 words cannot give equiprobable rows when N
    does not divide 20**4. Order words by three differences from the first
    digit, then the first digit. Each consecutive orbit of 20 words contains
    every symbol once per position. Give groups of 20 rows equal alias counts
    and leftover rows whole orbits. Sampling a uniform row then a uniform alias
    keeps every address digit uniform and makes row acquisition exact.
    The unshared control uses the largest dial's local layout.
    """
    if type(B_bits) is not int or not 0 <= B_bits <= RULEBOOK_MAX_BITS:
        raise ValueError("Invalid global rulebook bit budget")
    symbols = round((B_bits or RULEBOOK_MAX_BITS) / H0_BITS)
    if not symbols:
        raise ValueError("Budget too small for a shared symbol")
    n = math.ceil(symbols / RULEBOOK_TARGETS)
    orbits = VOCAB_AA ** (RULEBOOK_ADDRESS - 1)
    groups, tail = divmod(n, VOCAB_AA)
    if not groups:
        counts = np.full(n, orbits // n)
        counts[:orbits % n] += 1
        return symbols, counts * VOCAB_AA
    per_tail = max(1, orbits // n)
    size, extra = divmod(orbits - tail * per_tail, groups)
    counts = np.full(n, per_tail * VOCAB_AA)
    counts[:groups * VOCAB_AA] = size
    counts[:extra * VOCAB_AA] += 1
    return symbols, counts


def global_rulebook_indices(addresses, B_bits):
    """Decode each public four-symbol address independently of its targets."""
    _, counts = global_rulebook_layout(B_bits)
    words = np.asarray(addresses, dtype=np.int64)
    if words.shape[-1] != RULEBOOK_ADDRESS or np.any((words < 0) | (words >= VOCAB_AA)):
        raise ValueError("Invalid global rulebook address")
    first = words[..., :1]
    digits = np.concatenate((first, (words[..., 1:] - first) % VOCAB_AA), axis=-1)
    return np.searchsorted(counts.cumsum(), digits @ (VOCAB_AA ** np.arange(RULEBOOK_ADDRESS)), side="right")


def sample_global_rulebook(B_bits, n_sequences, *, seed=0, split_index=0):
    """Draw singleton rows. Only the shared table stream is common to T and F."""
    symbols, counts = global_rulebook_layout(B_bits)
    if type(n_sequences) is not int or n_sequences <= 0:
        raise ValueError("Expected a positive number of sequences")
    rng = np.random.default_rng([seed, 1, split_index])
    keys = rng.integers(len(counts), size=(n_sequences, RULEBOOK_BLOCKS))
    codes = (counts.cumsum() - counts)[keys] + rng.integers(counts[keys])
    digits = codes[..., None] // (VOCAB_AA ** np.arange(RULEBOOK_ADDRESS)) % VOCAB_AA
    digits[..., 1:] = (digits[..., 1:] + digits[..., :1]) % VOCAB_AA
    if B_bits:
        table = np.random.default_rng([seed, 0]).integers(
            VOCAB_AA, size=(len(counts), RULEBOOK_TARGETS), dtype=np.uint8)
        targets = table[keys]
    else:
        # Materialize only the visited rows of each independent private table.
        unique, inverse = np.unique(keys + len(counts) * np.arange(n_sequences)[:, None], return_inverse=True)
        table = rng.integers(VOCAB_AA, size=(len(unique), RULEBOOK_TARGETS), dtype=np.uint8)
        targets = table[inverse.reshape(keys.shape)]
    tail = symbols - (len(counts) - 1) * RULEBOOK_TARGETS
    last = keys == len(counts) - 1
    targets[last, tail:] = rng.integers(VOCAB_AA, size=(last.sum(), RULEBOOK_TARGETS - tail), dtype=np.uint8)
    return np.concatenate((digits.astype(np.uint8), targets), axis=-1).reshape(n_sequences, RULEBOOK_LENGTH)
