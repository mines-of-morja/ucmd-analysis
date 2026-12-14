"""Cross-point aggregation (campaign.py): parameter recovery from synthetic points."""

from __future__ import annotations

import json

import pytest

from ucmd_analysis.campaign import aggregate
from ucmd_analysis.gruber import alpha_diss, dcw_predict, mass_action_predict

CS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def _eta(c: float) -> float:
    return 0.8 + 1.3 * c + 0.9 * c**2


def _rho(c: float) -> float:
    return 1.20 + 0.06 * c


def _point(c: float, sigma: float, rep: int) -> dict:
    def v(x: float) -> dict:
        return {"mean": x * (1 + 0.001 * rep), "sem": 0.001 * x}

    return {
        "trajectory": f"c{c}_s{rep}",
        "viscosity": {"viscosity_mPa_s": v(_eta(c))},
        "density": {"density_g_cm3": v(_rho(c))},
        "transport": {"kappa_S_per_m": v(sigma / 10.0)},
        "clusters": {"free_cation_fraction": v(float(alpha_diss(c, 0.04)))},
    }


def _points(sigma_of_c) -> list:
    return [(c, _point(c, sigma_of_c(c), rep)) for c in CS for rep in (0, 1)]


def test_dcw_parameters_are_recovered() -> None:
    out = aggregate(_points(lambda c: float(dcw_predict(c, _eta(c), _rho(c), 1.285, 0.922))),
                    n_boot=20, salt_molar_mass_g_mol=151.9)  # fmt: skip
    p = out["dcw_gamma2"]["params"]
    assert p["alpha"] == pytest.approx(0.922, abs=0.01)
    assert p["A"] == pytest.approx(1.285, abs=0.02)
    assert out["dcw_gamma2"]["rmse_log10"] < 0.01
    assert out["walden"]["rmse_log10"] < 0.01
    assert out["points"]["1"]["replicas"] == 2
    assert out["ka_md_L_per_mol"]["1"] == pytest.approx(0.04, rel=0.05)
    assert out["nu_e"]["nu_e_cm3_per_mol"] > 0
    json.dumps(out)


def test_mass_action_parameters_are_recovered() -> None:
    def sigma(c: float) -> float:
        return float(mass_action_predict(c, _eta(c), 0.04, 27.64, 0.834))

    out = aggregate(_points(sigma), n_boot=20)
    p = out["mass_action"]["params"]
    assert p["alpha_W"] == pytest.approx(0.834, abs=0.02)
    assert p["Ka_L_mol"] == pytest.approx(0.04, rel=0.3)


def test_points_without_a_step_are_listed_and_not_used() -> None:
    points = _points(lambda c: float(dcw_predict(c, _eta(c), _rho(c), 1.285, 0.922)))
    del points[0][1]["viscosity"]
    out = aggregate(points, n_boot=5)
    assert out["skipped"] == [{"c": 0.25, "trajectory": "c0.25_s0"}]
    assert out["points"]["0.25"]["replicas"] == 1
