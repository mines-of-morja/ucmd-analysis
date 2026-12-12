"""Shared spectral core (A9/A10): correlation, cosine transform, units, quantum correction.

Known answers: the brute-force autocorrelation; the discrete sum rule c·Δν̃·(S₀ + 2ΣS + S_end)
= C(0), exact by the inverse DFT; a cosine correlation gives one line at its frequency with
area C(0); at 2 fs the Nyquist wavenumber is 1/(2·dt·c) = 8339.1 cm⁻¹; βħω = 1 at 208.51 cm⁻¹
and 300 K.
"""

from __future__ import annotations

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.spectra import autocorrelation, cosine_spectrum, harmonic_correction, taper

DT = 0.002  # ps


def test_autocorrelation_matches_direct_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 3))
    direct = [np.sum(x[: 50 - k] * x[k:]) / (50 - k) for k in range(20)]
    assert autocorrelation(x, 20) == pytest.approx(direct, rel=1e-12, abs=1e-12)


def test_autocorrelation_refuses_lags_beyond_the_series():
    with pytest.raises(ValueError, match="max_lag"):
        autocorrelation(np.zeros(10), 11)


@pytest.mark.parametrize("window", ["none", "hann"])
@pytest.mark.parametrize("pad", [1, 4])
def test_discrete_sum_rule_is_exact(window, pad):
    acf = np.exp(-np.arange(300) * DT / 0.05) * np.cos(np.arange(300) * 0.7)
    nu, s = cosine_spectrum(acf, DT, window=window, pad=pad)
    step = nu[1] - nu[0]
    total = c.SPEED_OF_LIGHT_CM_PER_PS * step * (s[0] + 2 * s[1:-1].sum() + s[-1])
    assert total == pytest.approx(acf[0], rel=1e-10)


def test_units_of_the_axis():
    nu, _ = cosine_spectrum(np.ones(1000), DT, pad=1)
    assert nu[-1] == pytest.approx(8339.1, abs=0.05)  # 1/(2·0.002 ps·0.0299792458 cm/ps)
    assert nu[1] - nu[0] == pytest.approx(1 / (2000 * DT * 0.0299792458), rel=1e-12)


def test_cosine_correlation_gives_one_line_with_its_area():
    t = np.arange(2501) * DT
    nu0 = 1000.0
    acf = np.cos(2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS * t)
    nu, s = cosine_spectrum(acf, DT)
    w = (nu > 900) & (nu < 1100)
    assert np.sum(nu[w] * s[w]) / np.sum(s[w]) == pytest.approx(nu0, abs=1.0)
    area = 2 * c.SPEED_OF_LIGHT_CM_PER_PS * (nu[1] - nu[0]) * s[w].sum()
    assert area == pytest.approx(1.0, rel=0.02)


def test_harmonic_correction():
    assert harmonic_correction(np.array([0.0]), 300.0)[0] == 1.0
    assert harmonic_correction(np.array([208.51]), 300.0)[0] == pytest.approx(
        1 / (1 - np.exp(-1)), rel=1e-4)  # fmt: skip
    assert harmonic_correction(np.array([1.0]), 1e6)[0] == pytest.approx(1.0, rel=1e-5)


def test_taper():
    w = taper(5)
    assert w[0] == 1.0 and w[-1] == pytest.approx(0.0, abs=1e-15)
    assert taper(5, "none") == pytest.approx(np.ones(5))
    with pytest.raises(ValueError, match="window"):
        taper(5, "gauss")
