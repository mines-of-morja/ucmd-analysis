"""Fickian salt diffusion coefficient D± of a binary 1:1 salt (A11; ADR 0024 draft, R8).

With the Onsager coefficients in the solvent-fixed frame (fluxes J_i = −Σ_j L⁰_ij ∇μ̃_j, μ̃ per
particle), zero current and μ_salt = μ₊ + μ₋ = 2 k_B T ln(c f±) give J_salt = −D± ∇c with

    D± = (2 k_B T·TDF / c) · (L⁰₊₊L⁰₋₋ − (L⁰₊₋)²) / (L⁰₊₊ + L⁰₋₋ − 2L⁰₊₋),
    TDF = 1 + d ln f± / d ln c   (molarity basis; `TDF_newman` of thermodynamic_factor.py).

L here is the ion block of `transport` (1/(J m s)), c the salt number concentration (1/m³), so
D± comes out in m²/s. Known answer: uncorrelated ideal ions, L⁰_ii = c D_i/(k_B T), L⁰₊₋ = 0,
TDF = 1, give D± = 2 D₊D₋/(D₊ + D₋) (Nernst–Hartley; Newman & Thomas-Alyea, Electrochemical
Systems, 3rd ed., 2004, dilute binary electrolyte [eq. no. to be checked]).

Frame: the trajectory gives L in the barycentric (COM) frame. With Σ_i M_i J_i^M = 0 and the
solvent merged to one mass-weighted pseudo-species 0 (exactly the SOL frame of frames.py),
J_i⁰ = J_i^M − (c_i/c₀) J₀^M with J₀^M = −(Σ_ions M_j J_j^M)/M₀ and c₀M₀ = ρ₀ the solvent mass
concentration, so J⁰ = T J^M with T_ij = δ_ij + c_i M_j/ρ₀ and L⁰ = T L^M Tᵀ. For a 1:1 salt
c_i M_j/ρ₀ = ω_j/ω₀ with the mass fractions ω of frames.py; the t₊ of the transformed L⁰ is
Eq. 2 of the frames note, t₊⁰ = (t₊^COM − ω₋)/ω₀, which `sol_from_com` checks independently.

Frame note: this D± is in the solvent-velocity frame (Newman's convention). Restricted-diffusion
experiments measure in the volume-average frame (Newman & Chapman 1973); the difference is
second order for dilute salt and is stated here, not corrected.
"""

from __future__ import annotations

import numpy as np

from .constants import AVOGADRO_PER_MOL, BOLTZMANN_J_PER_K
from .uncertainty import mean_sem


def salt_diffusion(L_pp: float, L_mm: float, L_pm: float, c: float, temperature_K: float,
                   tdf: float) -> float:  # fmt: skip
    """D± (m²/s) from the solvent-frame ion block (1/(J m s)), salt number concentration c
    (1/m³), temperature (K) and the thermodynamic factor (molarity basis)."""
    if not tdf > 0:
        raise ValueError("the thermodynamic factor must be positive")
    det = L_pp * L_mm - L_pm**2
    total = L_pp + L_mm - 2.0 * L_pm
    return (2.0 * BOLTZMANN_J_PER_K * temperature_K * tdf / c) * det / total


def solvent_frame_l(L_pp: float, L_mm: float, L_pm: float, omega_plus: float, omega_minus: float,
                    omega_0: float) -> tuple[float, float, float]:  # fmt: skip
    """The ion block L^M (barycentric) transformed to the solvent-fixed frame, L⁰ = T L^M Tᵀ
    with T_ij = δ_ij + ω_j/ω₀ (1:1 salt, module docstring). Returns (L⁰₊₊, L⁰₋₋, L⁰₊₋)."""
    a_p, a_m = omega_plus / omega_0, omega_minus / omega_0
    t = np.array([[1.0 + a_p, a_m], [a_p, 1.0 + a_m]])
    l0 = t @ np.array([[L_pp, L_pm], [L_pm, L_mm]]) @ t.T
    return float(l0[0, 0]), float(l0[1, 1]), float(l0[0, 1])


def salt_diffusion_from_transport(result: dict, tdf: float) -> dict:
    """D± from the result of `transport` (with `_blocks` for block errors) and a TDF.

    Refused without the SOL frame: that is exactly the case of a non-binary salt or a charged
    extra species (frames.py). Per block the COM-frame L is transformed and D± evaluated;
    mean ± sem follow from the blocks (`uncertainty.mean_sem`)."""
    frames = result["_meta"].get("frames", {})
    if "omega_0" not in frames:
        reason = frames.get("not_reported", "no solvent frame reported")
        raise ValueError(f"D± needs a binary 1:1 salt in neutral solvent ({reason})")
    omega_0, omega_minus = frames["omega_0"], frames["omega_minus"]
    omega_plus = 1.0 - omega_0 - omega_minus
    c_n = frames["c_e_mol_per_L"] * 1e3 * AVOGADRO_PER_MOL  # 1/m³
    temperature_K = result["_meta"]["temperature_K"]

    def one(lpp: float, lmm: float, lpm: float) -> float:
        l0 = solvent_frame_l(lpp, lmm, lpm, omega_plus, omega_minus, omega_0)
        return salt_diffusion(*l0, c_n, temperature_K, tdf)

    per_block = result.get("_blocks")
    if per_block and "L_pp" in per_block:
        values = [
            one(*v)
            for v in zip(per_block["L_pp"], per_block["L_mm"], per_block["L_pm"], strict=True)
        ]
    else:
        values = [one(result["L_pp"]["mean"], result["L_mm"]["mean"], result["L_pm"]["mean"])]
    mean, sem = mean_sem(values)
    return {
        "D_pm_m2_per_s": {"mean": mean, "sem": sem, "blocks": values},
        "frame": "solvent",
        "tdf": tdf,
    }
