"""Raman spectrum from a polarizability time series (A10 core; test A10.1 of the design).

Known answer: one harmonic mode Q(t) = A cos(ω₀t + φ) with derivative tensor D = ∂α/∂Q gives
one line at ω₀ with areas I_iso = a′²A²/2 and I_VH = (A²/2)·Tr β′²/10, so the depolarization
ratio is ρ = 3γ′² / (45a′² + 4γ′²) with a′ = Tr D/3, β′ = D − a′·1, γ′² = (3/2) Tr β′².
The rotational invariants do not depend on the orientation of the mode; the lab-frame
off-diagonal column matches I_VH only after averaging over orientations.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.raman import band, polarizability_parts, raman_spectrum
from ucmd_analysis.spectra import harmonic_correction

DT, T = 0.002, 298.15  # ps, K
NU0, AMP = 1000.0, 0.3  # cm⁻¹, mode amplitude
ALPHA0 = np.diag([9.0, 8.0, 7.5])
D = np.array([[1.0, 0.3, 0.1], [0.3, 0.4, -0.2], [0.1, -0.2, -0.2]])


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _mode(n: int, rot: np.ndarray, phase: float = 0.4) -> np.ndarray:
    t = np.arange(n) * DT
    q = AMP * np.cos(2 * np.pi * NU0 * c.SPEED_OF_LIGHT_CM_PER_PS * t + phase)
    alpha = ALPHA0 + q[:, None, None] * D
    return rot @ alpha @ rot.T


def _expected() -> tuple[float, float, float]:
    a = np.trace(D) / 3
    beta = D - a * np.eye(3)
    tr_b2 = np.sum(beta * beta)
    gamma2 = 1.5 * tr_b2
    return a * a * AMP**2 / 2, AMP**2 / 2 * tr_b2 / 10, 3 * gamma2 / (45 * a * a + 4 * gamma2)


def test_parts():
    rng = np.random.default_rng(2)
    alpha = _mode(10, _rotation(rng))
    iso, aniso = polarizability_parts(alpha)
    assert np.trace(aniso, axis1=1, axis2=2) == pytest.approx(np.zeros(10), abs=1e-12)
    assert iso[:, None, None] * np.eye(3) + aniso == pytest.approx(alpha)


def test_refusals():
    with pytest.raises(ValueError, match="shape"):
        polarizability_parts(np.zeros((4, 3)))
    bad = np.zeros((4, 3, 3))
    bad[:, 0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        polarizability_parts(bad)
    with pytest.raises(ValueError, match="max lag"):
        raman_spectrum(np.zeros((100, 3, 3)), DT, T, max_lag_ps=1.0, n_blocks=5)


def test_single_mode_line_areas_and_depolarization():
    """A10.1: position ±1 cm⁻¹, areas and ρ within 2 %."""
    res = raman_spectrum(_mode(25000, _rotation(np.random.default_rng(3))), DT, T,
                         max_lag_ps=5.0, n_blocks=5)  # fmt: skip
    iso, vh, rho = _expected()
    b = band(res, 900.0, 1100.0)
    assert b["I_iso"]["mean"] == pytest.approx(iso, rel=0.02)
    assert b["I_VH"]["mean"] == pytest.approx(vh, rel=0.02)
    assert b["I_VV"]["mean"] == pytest.approx(iso + 4 / 3 * vh, rel=0.02)
    assert b["depolarization_ratio"]["mean"] == pytest.approx(rho, rel=0.02)
    nu, s = res["wavenumber_cm"], res["classical"]["I_VV"]["mean"]
    w = (nu > 900) & (nu < 1100)
    assert np.sum(nu[w] * s[w]) / np.sum(s[w]) == pytest.approx(NU0, abs=1.0)


def test_invariants_do_not_depend_on_orientation():
    rng = np.random.default_rng(4)
    a = raman_spectrum(_mode(6000, np.eye(3)), DT, T, max_lag_ps=2.0, n_blocks=2)
    b = raman_spectrum(_mode(6000, _rotation(rng)), DT, T, max_lag_ps=2.0, n_blocks=2)
    for key in ("I_iso", "I_VH", "I_VV"):
        assert b["classical"][key]["mean"] == pytest.approx(
            a["classical"][key]["mean"], rel=1e-9, abs=1e-12)  # fmt: skip


def test_offdiag_column_matches_after_orientation_average():
    rng = np.random.default_rng(5)
    vh, off = [], []
    for _ in range(300):
        b = band(raman_spectrum(_mode(3000, _rotation(rng), rng.uniform(0, 2 * np.pi)), DT, T,
                                max_lag_ps=2.0, n_blocks=1), 900.0, 1100.0)  # fmt: skip
        vh.append(b["I_VH"]["mean"])
        off.append(b["I_VH_offdiag"]["mean"])
    assert np.mean(off) == pytest.approx(np.mean(vh), rel=0.10)


def test_harmonic_column_is_the_classical_one_times_the_factor():
    res = raman_spectrum(_mode(4000, np.eye(3)), DT, T, max_lag_ps=1.0, n_blocks=2)
    qc = harmonic_correction(res["wavenumber_cm"], T)
    assert res["harmonic"]["I_VV"]["mean"] == pytest.approx(
        res["classical"]["I_VV"]["mean"] * qc, rel=1e-12, abs=1e-15)  # fmt: skip


def test_empty_block_enters_the_totals_as_zero_and_leaves_the_ratio():
    """A10 §5 point 4. The bound/free series of `raman_model` are totals over the members of a
    block; a block with no member is a sum over no molecule, α ≡ 0. Its spectrum is the total
    of no molecule, zero, and that zero belongs in the block mean of a total: with one molecule
    present in 3 of 4 blocks the mean band area is 3/4 of one molecule's. The depolarization
    ratio is a ratio per block, 0/0 for such a block: it is left out and counted, not entered
    as a number (before this test the 0/0 made the mean NaN with only a RuntimeWarning)."""
    alpha = _mode(4000, np.eye(3))
    alpha[1000:2000] = 0.0  # block 1 of 4: no member
    res = raman_spectrum(alpha, DT, T, max_lag_ps=1.0, n_blocks=4)
    assert res["empty_blocks"] == [1]
    assert not np.any(res["blocks"]["I_VV"][1])
    assert any("block(s) 1" in note for note in res["notes"])
    iso, vh, rho = _expected()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no 0/0 anywhere
        b = band(res, 900.0, 1100.0)
    assert b["I_iso"]["mean"] == pytest.approx(0.75 * iso, rel=0.02)
    assert b["I_VV"]["mean"] == pytest.approx(0.75 * (iso + 4 / 3 * vh), rel=0.02)
    r = b["depolarization_ratio"]
    assert r["n_blocks"] == 3 and r["empty_blocks"] == [1]
    assert r["mean"] == pytest.approx(rho, rel=0.02)
    keep = [0, 2, 3]
    nu = res["wavenumber_cm"]
    w = (nu >= 900.0) & (nu <= 1100.0)
    vh_k, vv_k = (res["blocks"][key][keep][:, w].sum(axis=1) for key in ("I_VH", "I_VV"))
    per = vh_k / vv_k
    assert r["mean"] == pytest.approx(per.mean(), rel=1e-12)


def test_no_empty_block_keeps_the_ratio_over_all_blocks():
    res = raman_spectrum(_mode(4000, np.eye(3)), DT, T, max_lag_ps=1.0, n_blocks=4)
    assert res["empty_blocks"] == []
    r = band(res, 900.0, 1100.0)["depolarization_ratio"]
    assert r["n_blocks"] == 4 and r["empty_blocks"] == []


def test_series_without_any_member_has_zero_areas_and_no_ratio():
    """A class with no member in any block (e.g. VC:bound in a segment where no VC binds): the
    areas are the total of no molecule, 0, and stay usable; ρ is 0/0 in every block, so it is
    undefined: NaN with n_blocks = 0, stated, without a RuntimeWarning and without an error
    that would stop a loop over all series (review of ucmd-analysis#23, finding 3)."""
    res = raman_spectrum(np.zeros((4000, 3, 3)), DT, T, max_lag_ps=1.0, n_blocks=4)
    assert res["empty_blocks"] == [0, 1, 2, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = band(res, 900.0, 1100.0)
    for key in ("I_iso", "I_VH", "I_VV"):
        assert b[key]["mean"] == 0.0 and b[key]["sem"] == 0.0
    r = b["depolarization_ratio"]
    assert r["n_blocks"] == 0 and r["empty_blocks"] == [0, 1, 2, 3]
    assert np.isnan(r["mean"]) and np.isnan(r["sem"])
