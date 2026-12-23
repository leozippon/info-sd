"""Exact acquisition, addresses and local private-table control."""

import math

import numpy as np
import pytest

from src.infosd.synthetic_pool import (
    compute_global_rulebook_true_demand, global_rulebook_indices, sample_global_rulebook,
)
from src.infosd.synthetic_pool.hamiltonian import global_rulebook_layout


@pytest.mark.parametrize("bits", [0, 32_000, 128_000, 512_000, 1_500_000])
def test_exact_rulebook(bits):
    truth = compute_global_rulebook_true_demand(bits)
    n, tail = truth["N_entries"], truth["r_last"]
    total = truth["K_global_true_bits"]
    assert abs(total - bits) < math.log2(20)
    expected = 1 - (1 - 1 / n) ** (4096 * 12)
    assert truth["K_global_acquired_bits"] == pytest.approx(total * expected)
    if bits:
        assert truth["acquired_fraction"] > 0.98
        assert total == pytest.approx(((n - 1) * 28 + tail) * math.log2(20))
        assert 0 < truth["L_F_bayes_bits_per_res"] < 0.7
    else:
        assert total == truth["acquired_fraction"] == 0
        assert 4.31 < truth["L_F_bayes_bits_per_res"] <= math.log2(20)

    # Exact public address law over all words. Every row has equal probability.
    words = np.indices((20,) * 4).reshape(4, -1).T
    keys = global_rulebook_indices(words, bits)
    _, counts = global_rulebook_layout(bits)
    np.testing.assert_array_equal(np.bincount(keys), counts)
    for digit in words.T:
        np.testing.assert_allclose(np.bincount(digit, 1 / (n * counts[keys])), 1 / 20)

    train = sample_global_rulebook(bits, 4096)
    assert train.shape == (4096, 384) and train.dtype == np.uint8
    test = sample_global_rulebook(bits, 512, split_index=1)
    blocks = np.vstack((train, test)).reshape(-1, 32)
    keys = global_rulebook_indices(blocks[:, :4], bits)
    _, first, ids = np.unique(keys, return_index=True, return_inverse=True)
    matched = first[ids[4096 * 12:]]
    common = (matched < 4096 * 12) & (keys[4096 * 12:] != n - 1)
    equal = np.all(blocks[matched[common], 4:] == blocks[4096 * 12:][common, 4:], axis=1)
    assert common.any() and (equal.all() if bits else not equal.any())
    if not bits:
        # Repeated visits to a private row within one sequence still agree.
        composite = np.repeat(np.arange(len(blocks) // 12), 12) * n + keys
        _, first, ids = np.unique(composite, return_index=True, return_inverse=True)
        assert len(first) < len(keys)
        np.testing.assert_array_equal(blocks[first[ids], 4:4+tail], blocks[:, 4:4+tail])


def test_invalid_rulebook():
    with pytest.raises(ValueError):
        compute_global_rulebook_true_demand(32_000, M=-1)
    with pytest.raises(ValueError):
        sample_global_rulebook(-1, 8)
