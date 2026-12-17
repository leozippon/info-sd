import math

import numpy as np
import pytest

from src.infosd.capacity_scaling import scaling_law as law


def test_surface_blind_scale_and_curve():
    planted = dict(P_0=42000, A=82000, alpha=0.74, n_half=21, gamma=1.55, B=19, beta=0.64, b=0.12, tau=0.48)

    def dataset(name, counts):
        d = sum(counts) * 180
        t = (np.array(counts) - 1) ** 1.55
        mass = sum(t / (t + 20**1.55))
        k = 42000 + 19 * d**0.64 + 82000 * mass**0.74
        ceiling = 0.64 + 0.03 * math.log(d) + 0.06 * math.log1p(mass) + 0.3 * mass / len(counts)
        rungs = [
            dict(
                P_total=p,
                L_F_cal=4,
                SE=0.002,
                L_H_cal=law.H_0 - ceiling + 0.12 * 0.48 * np.logaddexp(0, math.log(k / p) / 0.48),
            )
            for p in np.geomspace(10000, 1e9, 15)
        ]
        return dict(
            dataset=name,
            D=d,
            cluster_counts=counts,
            rungs=rungs,
            P_sat=k / math.expm1(0.01 / (0.12 * 0.48)) ** 0.48,
        )

    train = [dataset(f"M{m}_n{n}", [n] * m) for m in (8, 32, 128, 512) for n in (1, 4, 16, 64, 128, 512)]
    targets = [
        dataset("few", [512] * 16),
        dataset("many", [8] * 1024),
        dataset("mixed", [1, 2, 16, 256] * 40),
    ]
    fits = law.compare_capacity_surfaces(train, targets)
    fit = fits["unified_shared_clustered"]
    assert fit["collapse"]["params"] == pytest.approx(planted, rel=1e-5)
    assert fit["metrics"]["r2"] == pytest.approx(1)
    assert fit["metrics"]["rmse"] < 1e-7 < fits["token_1d"]["metrics"]["rmse"]
    assert fit["metrics"]["mean_abs_log_error"] < 1e-6
    for t in fit["blind"]:
        assert 0 <= t["regret_bits_per_res"] < 0.02
        assert t["dataset"] not in fit["collapse"]["L_inf"]
    with pytest.raises(ValueError, match="calibration"):
        law.fit_continuous_capacity_surface(train + [dict(targets[0], role="blind")])
    with pytest.raises(ValueError, match="multiplicities"):
        law.fit_continuous_capacity_surface([dict(train[0], cluster_counts=[0]), *train[1:]])
    with pytest.raises(ValueError, match="surface"):
        law.fit_continuous_capacity_surface(train, form="invalid")
