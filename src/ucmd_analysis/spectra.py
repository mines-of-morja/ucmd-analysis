"""Spectra from time-correlation functions: the core shared by IR/VDOS (A9) and Raman (A10).

Design: UnitcellMD docs/design/A8-spectra-and-stefan-maxwell.md §3–§5.

- **Correlation:** C(k·dt) = Σ_components Σ_t x(t)·x(t+k) / (N − k) (unbiased, FFT with zero
  padding). The caller subtracts the mean; the estimator gets noisy for lags near N.
- **Transform:** S(ν̃) = ∫ C(t) w(t) e^{−iωt} dt = dt·[C₀ + 2 Σ_{k≥1} C_k w_k cos(ω t_k)],
  ω = 2π c ν̃, with the lag window w (one-sided Hann by default; it sets the line width).
  Zero padding interpolates the axis for display; it does not add resolution.
- **Sum rule:** (1/2π) ∫ S dω = C(0), i.e. 2c ∫₀^∞ S(ν̃) dν̃ = C(0) on the discrete axis
  (end points weighted ½). Units of S: [x]²·ps; ν̃ in cm⁻¹.
- **Quantum correction:** the classical S is the headline. The harmonic factor
  βħω / (1 − e^{−βħω}) is returned separately; it is a model assumption (delegated 2026-12-04).
"""

from __future__ import annotations

import numpy as np

from . import constants as c

WINDOWS = ("hann", "none")


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased autocorrelation of x (frames, ...), summed over components, lags 0..max_lag−1."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    if not 1 <= max_lag <= n:
        raise ValueError(f"max_lag {max_lag} must lie in 1..{n} (number of frames)")
    flat = x.reshape(n, -1)
    f = np.fft.rfft(flat, n=2 * n, axis=0)
    acf = np.fft.irfft((f * f.conj()).real, n=2 * n, axis=0)[:max_lag].sum(axis=1)
    return acf / (n - np.arange(max_lag))


def taper(n: int, kind: str = "hann") -> np.ndarray:
    """One-sided lag window: w₀ = 1, Hann falls to 0 at lag n−1."""
    if kind not in WINDOWS:
        raise ValueError(f"window {kind!r}: use one of {WINDOWS}")
    if kind == "none":
        return np.ones(n)
    if n < 2:
        raise ValueError("a Hann window needs at least 2 lags")
    return 0.5 * (1.0 + np.cos(np.pi * np.arange(n) / (n - 1)))


def cosine_spectrum(acf: np.ndarray, dt_ps: float, *, window: str = "hann",
                    pad: int = 4) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(ν̃ in cm⁻¹, S in [acf]·ps) of an even correlation function sampled at lags k·dt."""
    if pad < 1:
        raise ValueError("pad must be ≥ 1")
    g = np.asarray(acf, dtype=float) * taper(len(acf), window)
    m = len(g)
    length = 2 * m * pad
    even = np.zeros(length)
    even[:m] = g
    even[length - m + 1 :] = g[:0:-1]
    spectrum = np.fft.rfft(even).real * dt_ps
    wavenumber = np.fft.rfftfreq(length, dt_ps) / c.SPEED_OF_LIGHT_CM_PER_PS
    return wavenumber, spectrum


def harmonic_correction(wavenumber_cm: np.ndarray, temperature_K: float) -> np.ndarray:
    """βħω / (1 − e^{−βħω}) for ω = 2π c ν̃; 1 at ν̃ = 0."""
    hc_over_kt = (c.PLANCK_CONSTANT_J_S * c.SPEED_OF_LIGHT_M_PER_S / c.CM_IN_M
                  / (c.BOLTZMANN_J_PER_K * temperature_K))  # fmt: skip
    x = np.asarray(wavenumber_cm, dtype=float) * hc_over_kt
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = x[nz] / -np.expm1(-x[nz])
    return out
