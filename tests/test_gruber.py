"""GRU-1: the DCW and mass-action fits of Gruber et al. 2026 on synthetic data with a known answer,
and Table I's RMSE from the paper's SI1 grid (skipped without the file)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis.gruber import (
    GRUBER_TABLE_I,
    alpha_diss,
    bootstrap,
    dcw_predict,
    fit_dcw,
    fit_mass_action,
    ka_from_alpha_diss,
    mass_action_predict,
    misfit,
    nu_e_from_density,
    walden_consistency,
)

SI1 = Path(
    os.environ.get(
        "UCMD_GRUBER_SI1",
        Path(__file__).resolve().parents[2]
        / "Lit/Gruber_2026_J._Electrochem._Soc._173_120518_SI1.csv",
    )
)


def grid(seed: int = 1) -> tuple[np.ndarray, ...]:
    """10 concentrations at 4 temperatures, with η(c, T) and ρ(c, T) of the right size."""
    rng = np.random.default_rng(seed)
    c = np.repeat([0.25, 0.5, 0.75, 1.0, 1.2, 1.5, 1.75, 2.0, 2.5, 3.0], 4)
    t = np.tile([-10.0, 5.0, 25.0, 45.0], 10)
    eta = 1.5 * np.exp(0.9 * c) * np.exp(1500.0 * (1.0 / (t + 273.15) - 1.0 / 298.15))
    rho = 1.195 + 0.075 * c - 0.0009 * (t - 25.0) + rng.normal(size=c.size) * 0.002
    return c, eta, rho


def test_alpha_and_ka_are_inverse_and_limits_hold() -> None:
    c = np.array([0.25, 1.0, 3.0])
    ka = 0.7
    a = alpha_diss(c, ka)
    np.testing.assert_allclose(ka_from_alpha_diss(a, c), ka, rtol=1e-12)
    assert alpha_diss(1.0, 0.0) == 1.0  # no association
    assert alpha_diss(1e-6, 1e-3) == pytest.approx(1.0, abs=1e-8)  # small K_a c, stable form
    assert 0.0 < alpha_diss(3.0, 50.0) < 0.25


def test_dcw_ols_recovers_a_known_law_exactly_and_with_noise() -> None:
    c, eta, rho = grid()
    sigma = dcw_predict(c, eta, rho, 1.3, 0.92, 1.8)
    free = fit_dcw(c, eta, rho, sigma, gamma=None)
    assert free.params["A"] == pytest.approx(1.3, abs=1e-10)
    assert free.params["alpha"] == pytest.approx(0.92, abs=1e-10)
    assert free.params["gamma"] == pytest.approx(1.8, abs=1e-10)
    assert free.rmse_log10 < 1e-10
    noisy = sigma * 10.0 ** (np.random.default_rng(2).normal(size=sigma.size) * 0.02)
    fixed = fit_dcw(c, eta, rho, noisy, gamma=2.0)
    assert fixed.params["gamma"] == 2.0 and fixed.stderr["gamma"] == 0.0
    assert fixed.rmse_log10 == pytest.approx(0.02, rel=0.5)
    # the SE of the covariance matrix covers the refit scatter over repeated noise draws
    alphas = []
    for seed in range(200):
        y = sigma * 10.0 ** (np.random.default_rng(100 + seed).normal(size=sigma.size) * 0.02)
        alphas.append(fit_dcw(c, eta, rho, y, gamma=1.8).params["alpha"])
    one = fit_dcw(c, eta, rho, noisy, gamma=1.8)
    assert np.std(alphas) == pytest.approx(one.stderr["alpha"], rel=0.3)


def test_mass_action_recovers_its_parameters() -> None:
    c, eta, _ = grid()
    truth = {"ka": 0.3, "lam": 27.0, "aw": 0.83}
    sigma = mass_action_predict(c, eta, truth["ka"], truth["lam"], truth["aw"])
    fit = fit_mass_action(c, eta, sigma)
    assert fit.params["Ka_L_mol"] == pytest.approx(truth["ka"], rel=1e-5)
    assert fit.params["Lambda_inf"] == pytest.approx(truth["lam"], rel=1e-5)
    assert fit.params["alpha_W"] == pytest.approx(truth["aw"], abs=1e-6)
    assert not fit.at_bound
    noisy = sigma * 10.0 ** (np.random.default_rng(3).normal(size=sigma.size) * 0.01)
    fit = fit_mass_action(c, eta, noisy)
    for name, key in (("Ka_L_mol", "ka"), ("Lambda_inf", "lam"), ("alpha_W", "aw")):
        assert abs(fit.params[name] - truth[key]) < 4 * fit.stderr[name]


def test_mass_action_without_association_reports_the_bound() -> None:
    c, eta, _ = grid()
    fit = fit_mass_action(c, eta, mass_action_predict(c, eta, 0.0, 25.0, 0.9))
    assert fit.at_bound and fit.params["Ka_L_mol"] < 1e-5


def test_the_parametric_bootstrap_spreads_by_the_given_errors() -> None:
    c, eta, rho = grid()
    sigma = dcw_predict(c, eta, rho, 1.285, 0.922, 2.0)
    out = bootstrap(
        lambda s: fit_dcw(c, eta, rho, s, gamma=2.0),
        [sigma],
        [0.02 * sigma],
        n_boot=200,
        seed=4,
    )
    assert out["alpha"]["median"] == pytest.approx(0.922, abs=0.01)
    assert out["alpha"]["p84"] > out["alpha"]["p16"]
    assert out["alpha"]["n"] == 200
    again = bootstrap(
        lambda s: fit_dcw(c, eta, rho, s), [sigma], [0.02 * sigma], n_boot=200, seed=4
    )
    assert again == out  # the seed fixes it


def test_nu_e_from_a_linear_density_matches_the_hand_value() -> None:
    # A1.5 §4: rho_tilde = 91.2 g/mol, rho(1 M) = 1.1762 -> nu_e = (151.9 - 91.2)/(1.1762 - 0.0912)
    c = np.array([0.5, 1.0, 1.5, 2.0])
    rho_s = 1.1762 - 0.0912
    rho = rho_s + 0.0912 * c
    out = nu_e_from_density(c, rho, 151.905)
    assert out["nu_e_cm3_per_mol"] == pytest.approx((151.905 - 91.2) / rho_s, rel=1e-12)
    assert out["nu_e_cm3_per_mol"] == pytest.approx(55.9, abs=0.1)
    assert out["rho_tilde_g_per_mol"] == pytest.approx(91.2, rel=1e-12)
    assert out["nu_e_sem_cm3_per_mol"] == pytest.approx(0.0, abs=1e-9)
    noisy = rho + np.array([1e-4, -1e-4, -1e-4, 1e-4])
    assert nu_e_from_density(c, noisy, 151.905)["nu_e_sem_cm3_per_mol"] > 0.0
    with pytest.raises(ValueError, match="three"):
        nu_e_from_density(c[:2], rho[:2], 151.905)


def test_walden_consistency_is_exact_for_the_papers_own_law() -> None:
    c, eta, rho = grid()
    p = GRUBER_TABLE_I["dcw"]
    sigma = dcw_predict(c, eta, rho, p["A"], p["alpha"], p["gamma"])
    out = walden_consistency(c, eta, rho, sigma)
    assert out["rmse_log10"] < 1e-12 and abs(out["mean_log10_ratio"]) < 1e-12
    off = walden_consistency(c, eta, rho, 0.8 * sigma)
    assert off["mean_log10_ratio"] == pytest.approx(np.log10(0.8))


def test_lengths_must_agree() -> None:
    with pytest.raises(ValueError, match="same length"):
        fit_dcw([1.0, 2.0], [1.0], [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="cannot fit"):
        fit_dcw([1.0, 2.0], [1.0, 2.0], [1.0, 1.1], [1.0, 2.0], gamma=None)


# -- the paper's SI1 grid ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def si1() -> dict[str, np.ndarray]:
    if not SI1.exists():
        pytest.skip(f"SI1 grid not found ({SI1}); set UCMD_GRUBER_SI1")
    d = np.genfromtxt(SI1, delimiter=",", skip_header=22, names=True)
    keep = np.isfinite(d["sigma_mS_cm"]) & (d["T_degC"] <= 45)
    return {k: d[k][keep] for k in d.dtype.names}


def test_table_i_rmse_from_the_printed_parameters(si1) -> None:
    c, eta, rho, sigma = (si1[k] for k in ("c_mol_L", "eta_mPas", "rho_g_cm3", "sigma_mS_cm"))
    assert len(c) == 110
    p = GRUBER_TABLE_I["dcw"]
    rmse_log, rmse_lin = misfit(sigma, dcw_predict(c, eta, rho, p["A"], p["alpha"], p["gamma"]))
    assert (round(rmse_log, 3), round(rmse_lin, 3)) == (0.020, 0.236)
    m = GRUBER_TABLE_I["mass_action"]
    pred = mass_action_predict(c, eta, m["Ka_L_mol"], m["Lambda_inf"], m["alpha_W"])
    rmse_log, rmse_lin = misfit(sigma, pred)
    assert (round(rmse_log, 3), round(rmse_lin, 3)) == (0.032, 0.233)
    a = alpha_diss(np.array([0.25, 3.0]), m["Ka_L_mol"])
    np.testing.assert_allclose(a, [0.99, 0.90], atol=0.005)  # the paper's text


def test_the_fits_reproduce_table_i_within_their_errors(si1) -> None:
    c, eta, rho, sigma = (si1[k] for k in ("c_mol_L", "eta_mPas", "rho_g_cm3", "sigma_mS_cm"))
    dcw = fit_dcw(c, eta, rho, sigma, gamma=2.0)
    assert dcw.params["A"] == pytest.approx(1.285, abs=0.005)
    assert dcw.params["alpha"] == pytest.approx(0.922, abs=0.005)
    free = fit_dcw(c, eta, rho, sigma, gamma=None)
    assert free.params["gamma"] == pytest.approx(1.97, abs=0.05)
    ma = fit_mass_action(c, eta, sigma)  # the paper's objective: linear least squares in mS/cm
    assert ma.params["Ka_L_mol"] == pytest.approx(0.040, abs=0.002)
    assert ma.params["Lambda_inf"] == pytest.approx(27.64, abs=0.05)
    assert ma.params["alpha_W"] == pytest.approx(0.834, abs=0.002)
    assert (round(ma.rmse_log10, 3), round(ma.rmse_mS_cm, 3)) == (0.031, 0.233)
    in_logs = fit_mass_action(c, eta, sigma, space="log10")
    assert in_logs.rmse_log10 < ma.rmse_log10 and in_logs.rmse_mS_cm > ma.rmse_mS_cm
