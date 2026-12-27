"""Known answers for the MSD of particles in a harmonic trap (PLAN.md A1 ✓, "harmonic cases for the
MSD"): a circular orbit, exact to round-off, and Brownian particles, within their sampling error."""

from __future__ import annotations

import numpy as np

from ucmd_analysis import constants as c
from ucmd_analysis.msd import self_msd


def test_circular_orbits_in_a_harmonic_trap_give_the_exact_msd() -> None:
    """r = A (e₁ cos ωt + e₂ sin ωt) solves r'' = −ω²r, and |r(t+s) − r(s)|² = 2A²(1 − cos ωt)
    for every origin s, so the MSD has no sampling error.

    Tolerance: the running sum of msd_series does N subtractions on a sum of 2N·A², a round-off
    of at most N·2⁻⁵³·2N·A², divided by N − m ≥ N/2 origins: 4N·2⁻⁵³·A² = 4.4e-13 A² here. The FFT
    adds a few 1e-16·log₂N·A². Hence 1e-12 of the largest A²."""
    n, dt, omega = 1000, 0.05, 1.3  # frames, ps, rad/ps
    amplitude = np.array([0.05, 0.1, 0.3])  # nm, one particle each
    phase = np.array([0.0, 0.7, 2.1])
    e1, e2 = np.array([1, 2, 2]) / 3, np.array([2, 1, -2]) / 3
    t = np.arange(n) * dt
    angle = omega * t[:, None] + phase
    x = amplitude[:, None] * (np.cos(angle)[..., None] * e1 + np.sin(angle)[..., None] * e2)
    want = 2 * np.mean(amplitude**2) * (1 - np.cos(omega * t))
    lags = slice(0, n // 2 + 1)
    assert np.abs(self_msd(x)[lags] - want[lags]).max() < 1e-12 * amplitude.max() ** 2


def brownian_msd_se(n: int, lag: int, rho: float, variance: float, coordinates: int) -> float:
    """Exact standard error of the time-averaged squared displacement of one coordinate at `lag`,
    averaged over independent coordinates with autocovariance C(j) = variance·rho^|j|.

    The displacements d_k = x_{k+m} − x_k are Gaussian with D(j) = 2C(j) − C(j+m) − C(j−m), and
    cov(d_k², d_l²) = 2 D(k−l)² (Isserlis), so with M = n − m origins the mean of d² has the
    variance (2/M) Σ_{|j|<M} (1 − |j|/M) D(j)²."""
    origins = n - lag
    j = np.arange(origins)
    d = variance * (2 * rho**j - rho ** (j + lag) - rho ** np.abs(j - lag))
    terms = (1 - j / origins) * d**2
    return float(np.sqrt(2 / origins * (terms[0] + 2 * terms[1:].sum()) / coordinates))


def test_brownian_particles_in_a_harmonic_trap_give_the_analytic_msd() -> None:
    """Overdamped motion in U = ½k r²: MSD(t) = (6 k_B T/k)(1 − exp(−t/τ)), from 6Dt with
    D = k_B T/(kτ) at short times to the plateau 6 k_B T/k.

    The trajectory is the exact discrete process (stationary start, x' = ρx + √(1−ρ²) σξ), so
    the estimator is unbiased at every lag and its standard error is known (brownian_msd_se).
    Tolerance: 5 standard errors at each of the 200 lags up to 10 τ. The estimator averages some
    10⁴ or more independent terms, so it is close to Gaussian; the chance that a correct MSD fails
    at any lag is below 200 · 5.7e-7 = 1.2e-4 for one seed (Bonferroni)."""
    frames, particles, dt, tau = 4000, 100, 0.1, 2.0  # ps
    spring, temperature = 500.0, 300.0  # kJ/mol/nm², K
    variance = c.BOLTZMANN_KJMOL_PER_K * temperature / spring  # nm² per coordinate
    rho = np.exp(-dt / tau)
    rng = np.random.default_rng(20261227)
    x = np.sqrt(variance) * rng.normal(size=(frames, particles, 3))
    for k in range(1, frames):
        x[k] = rho * x[k - 1] + np.sqrt(1 - rho**2) * x[k]
    lags = np.arange(1, 201)
    want = 6 * variance * (1 - np.exp(-lags * dt / tau))
    # three coordinates add up to |Δr|²: three times the mean over 3·particles coordinates
    se = np.array([3 * brownian_msd_se(frames, m, rho, variance, 3 * particles) for m in lags])
    assert (se / want).max() < 0.01  # the test resolves 5 % at every lag, or it says nothing
    assert np.abs((self_msd(x)[lags] - want) / se).max() < 5
