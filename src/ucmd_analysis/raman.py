"""Raman spectrum from a time series of the system polarizability tensor (A10, core only).

Design: UnitcellMD docs/design/A8-spectra-and-stefan-maxwell.md §5 and docs/design/A10-raman.md.
How α(t) is built from a trajectory (QM derivatives per molecule) is not part of this module.

- **Parts:** ᾱ = Tr α / 3 (isotropic), β = α − ᾱ·1 (anisotropic, traceless).
- **Spectra** (fluctuations δ about the mean of each block):
  I_iso ← ⟨δᾱ(0) δᾱ(t)⟩;  I_VH ← (1/10) ⟨Tr δβ(0) δβ(t)⟩;  I_VV = I_iso + (4/3) I_VH.
  For an isotropic sample ⟨α_zz²⟩ = a² + 4γ²/45 and ⟨α_xz²⟩ = γ²/15 with γ² = (3/2) Tr β²
  (D. A. Long, The Raman Effect, Wiley 2002, ch. 5 [eq. no. to be checked]); the trace form
  uses all five traceless components and is invariant under rotation of the sample.
- **Consistency column:** I_VH_offdiag from the lab-frame components ⟨δα_xy δα_xy⟩ (mean of
  xy, xz, yz). It equals I_VH only for an isotropic sample, within its noise.
- **Intensities:** classical headline; the harmonic column multiplies by βħω/(1 − e^{−βħω}).
  No Stokes (ω_L − ω)⁴ factor. Units: [α]²·ps, ν̃ in cm⁻¹.
- **Errors:** spectra per contiguous block; mean ± sem over blocks.
- **Empty blocks:** a block whose α is zero in every frame is a sum over no molecule (a
  bound/free class of `raman_model` without a member in that block; a real molecule has
  Tr α > 0). The series are totals, so its spectrum, zero, is the correct total and stays in
  the block means. Ratios per block (`band`'s depolarization ratio) are 0/0 there: such blocks
  are left out and listed, never entered as a number (A10 §5, point 4). If every block is
  empty, ρ is undefined: NaN with `n_blocks` = 0, and the zero areas stay.
"""

from __future__ import annotations

import numpy as np

from . import constants as c
from .spectra import autocorrelation, cosine_spectrum, harmonic_correction
from .uncertainty import blocks, mean_sem

SERIES = ("I_iso", "I_VH", "I_VV", "I_VH_offdiag")
_OFFDIAG = ((0, 1), (0, 2), (1, 2))


def polarizability_parts(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ᾱ (frames,), β (frames, 3, 3)) of a symmetric polarizability series (frames, 3, 3)."""
    a = np.asarray(alpha, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (3, 3):
        raise ValueError(f"alpha must have shape (frames, 3, 3), got {a.shape}")
    scale = np.abs(a).max()
    if scale > 0 and np.abs(a - a.transpose(0, 2, 1)).max() > 1e-8 * scale:
        raise ValueError("alpha is not symmetric; the static polarizability tensor must be")
    iso = np.trace(a, axis1=1, axis2=2) / 3.0
    return iso, a - iso[:, None, None] * np.eye(3)


def _block_spectra(alpha: np.ndarray, dt_ps: float, n_lag: int, window: str,
                   pad: int) -> tuple[np.ndarray, dict]:  # fmt: skip
    iso, aniso = polarizability_parts(alpha)
    d_iso = iso - iso.mean()
    d_aniso = aniso - aniso.mean(axis=0)
    off = np.stack([alpha[:, i, j] for i, j in _OFFDIAG], axis=1)
    acf = {
        "I_iso": autocorrelation(d_iso, n_lag),
        "I_VH": autocorrelation(d_aniso, n_lag) / 10.0,
        "I_VH_offdiag": autocorrelation(off - off.mean(axis=0), n_lag) / len(_OFFDIAG),
    }
    acf["I_VV"] = acf["I_iso"] + 4.0 / 3.0 * acf["I_VH"]
    out = {}
    for key in SERIES:
        nu, out[key] = cosine_spectrum(acf[key], dt_ps, window=window, pad=pad)
    return nu, out


def raman_spectrum(alpha: np.ndarray, dt_ps: float, temperature_K: float, *,
                   max_lag_ps: float, n_blocks: int = 5, window: str = "hann",
                   pad: int = 4) -> dict:  # fmt: skip
    """Isotropic, VH and VV Raman spectra of α(t) sampled every dt_ps, block mean ± sem."""
    alpha = np.asarray(alpha, dtype=float)
    n_lag = round(max_lag_ps / dt_ps) + 1
    size = alpha.shape[0] // n_blocks
    if size < n_lag:
        raise ValueError(
            f"blocks of {size} frames are shorter than the max lag of {n_lag} frames "
            f"({max_lag_ps} ps); use fewer blocks or a shorter max lag"
        )
    cuts = blocks(alpha.shape[0], n_blocks)
    per = [_block_spectra(alpha[s], dt_ps, n_lag, window, pad) for s in cuts]
    empty = [k for k, s in enumerate(cuts) if not np.any(alpha[s])]
    nu = per[0][0]
    stacked = {k: np.stack([p[1][k] for p in per]) for k in SERIES}
    qc = harmonic_correction(nu, temperature_K)

    def summary(values: np.ndarray) -> dict:
        sem = values.std(axis=0, ddof=1) / np.sqrt(n_blocks) if n_blocks > 1 else np.nan * nu
        return {"mean": values.mean(axis=0), "sem": sem}

    return {
        "wavenumber_cm": nu,
        "classical": {k: summary(v) for k, v in stacked.items()},
        "harmonic": {k: summary(v * qc) for k, v in stacked.items()},
        "blocks": stacked,
        "empty_blocks": empty,
        "settings": {
            "dt_ps": dt_ps,
            "max_lag_ps": (n_lag - 1) * dt_ps,
            "n_blocks": n_blocks,
            "block_ps": size * dt_ps,
            "window": window,
            "pad": pad,
            "temperature_K": temperature_K,
        },
        "notes": [
            "classical spectra are the headline; 'harmonic' = classical × βħω/(1−e^{−βħω})",
            "no Stokes (ω_L−ω)⁴ factor; spectra in [α]²·ps on a ν̃ axis in cm⁻¹",
            "I_VH from the rotational invariant Tr δβδβ/10; I_VH_offdiag is the lab-frame check",
            *(
                [
                    f"block(s) {', '.join(map(str, empty))} (from 0) hold α ≡ 0, a sum over no "
                    "molecule: their spectrum is the total of no molecule, 0, and stays in the "
                    "means; ratios per block leave them out"
                ]
                if empty
                else []
            ),
        ],
    }


def band(result: dict, lo_cm: float, hi_cm: float) -> dict:
    """Band areas 2c∫S dν̃ over [lo, hi] per series (block mean ± sem) and ρ = I_VH / I_VV.

    By the sum rule of `spectra` the area of an isolated band is its share of C(0). The areas
    are totals and keep every block. ρ is a ratio per block, so the blocks listed in
    `result["empty_blocks"]` (α ≡ 0, no member) are left out of it; `n_blocks` and
    `empty_blocks` in its entry say which blocks entered. A series without a member in any
    block keeps its areas, the total of no molecule, 0; its ρ is 0/0 in every block, so it is
    undefined: NaN, with `n_blocks` = 0 saying why (no warning, no error that would stop a
    loop over all series).
    """
    nu = result["wavenumber_cm"]
    w = (nu >= lo_cm) & (nu <= hi_cm)
    if w.sum() < 2:
        raise ValueError(f"band {lo_cm}–{hi_cm} cm⁻¹ holds fewer than 2 axis points")
    step = nu[1] - nu[0]
    areas = {k: 2.0 * c.SPEED_OF_LIGHT_CM_PER_PS * step * v[:, w].sum(axis=1)
             for k, v in result["blocks"].items()}  # fmt: skip
    out = {k: dict(zip(("mean", "sem"), mean_sem(v), strict=True)) for k, v in areas.items()}
    empty = sorted(result.get("empty_blocks", []))
    keep = [k for k in range(len(areas["I_VV"])) if k not in empty]
    if keep:
        rho_mean, rho_sem = mean_sem(areas["I_VH"][keep] / areas["I_VV"][keep])
    else:  # no member in any block: 0/0 everywhere, ρ undefined
        rho_mean = rho_sem = float("nan")
    out["depolarization_ratio"] = {
        "mean": rho_mean,
        "sem": rho_sem,
        "n_blocks": len(keep),
        "empty_blocks": empty,
    }
    return out
