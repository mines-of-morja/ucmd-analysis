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

Volume frame: with the same ∇c and zero current the salt flux relative to the volume-average
velocity is c₀ν₀ times the one relative to the solvent, so

    D±^VOL = (1 − c ν_e)·D±^SOL,   ν_e the partial molar volume of the salt, c₀ν₀ = 1 − c ν_e,

first order in c: 5.7 % at 1 M with ν_e = 56.8 cm³/mol (Lundgren 2015, EC:DEC). It agrees
with Lehnert 2025 Eq. 9 when their TDF^Ψ ∝ 1/Ψ₀ (their SI Eq. S10). The split of ν_e into ions
does not enter. It is reported when `transport` had ν_e (UnitcellMD design A11 §2, decided
2026-12-22). Which frame a measured D± is in comes from its source: Nyman 2008's "apparent
diffusion coefficient" (their Table 1) is (1 − c ν_e) times their solvent-frame coefficient,
i.e. D±^VOL; Lehnert 2025 (Fig. 4) compares MD D±^VOL with the measured D± of Landesfeind 2019
and Valøen 2005.
"""

from __future__ import annotations

from collections.abc import Sequence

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


def salt_diffusion_from_transport(result: dict, tdf: float | Sequence[float]) -> dict:
    """D± from the result of `transport` (with `_blocks` for block errors) and the TDF.

    Refused without the SOL frame: that is exactly the case of a non-binary salt or a charged
    extra species (frames.py). Per block the COM-frame L is transformed and D± evaluated;
    mean ± sem follow from the blocks (`uncertainty.mean_sem`).

    `tdf` is one value, or one value per block of the same trajectory and the same blocks (as
    `thermodynamic_factor` gives them in `TDF_newman["blocks"]`): each block's D± then uses its
    own TDF, so the TDF's error, and its correlation with L, are in the sem (GRU-1).

    With ν_e in the result (`transport(..., nu_e_cm3_per_mol=...)`) the volume-frame value
    D±^VOL = (1 − c ν_e)·D±^SOL is added. Its `err_nu_e` = c·D±^SOL·err(ν_e) is a separate part,
    not added to the sem, and null without an error of ν_e (as for t₊^VOL in transport.py)."""
    frames = result["_meta"].get("frames", {})
    if "omega_0" not in frames:
        reason = frames.get("not_reported", "no solvent frame reported")
        raise ValueError(f"D± needs a binary 1:1 salt in neutral solvent ({reason})")
    omega_0, omega_minus = frames["omega_0"], frames["omega_minus"]
    omega_plus = 1.0 - omega_0 - omega_minus
    c_n = frames["c_e_mol_per_L"] * 1e3 * AVOGADRO_PER_MOL  # 1/m³
    temperature_K = result["_meta"]["temperature_K"]

    per_block = result.get("_blocks")
    if per_block and "L_pp" in per_block:
        ls = list(zip(per_block["L_pp"], per_block["L_mm"], per_block["L_pm"], strict=True))
        have_blocks = True
    else:
        ls = [(result["L_pp"]["mean"], result["L_mm"]["mean"], result["L_pm"]["mean"])]
        have_blocks = False
    tdf_out: float | dict
    if isinstance(tdf, Sequence | np.ndarray):
        tdfs = [float(t) for t in tdf]
        if not have_blocks or len(tdfs) != len(ls):
            got = f"{len(ls)} blocks of L" if have_blocks else "no blocks of L"
            raise ValueError(
                f"{len(tdfs)} TDF blocks need as many blocks of L from the same trajectory "
                f"(transport keep_blocks=True); got {got}"
            )
        tdf_mean, tdf_sem = mean_sem(tdfs)
        tdf_out = {"mean": tdf_mean, "sem": tdf_sem, "blocks": tdfs}
    else:
        tdfs = [float(tdf)] * len(ls)
        tdf_out = float(tdf)

    def one(lpp: float, lmm: float, lpm: float, t: float) -> float:
        l0 = solvent_frame_l(lpp, lmm, lpm, omega_plus, omega_minus, omega_0)
        return salt_diffusion(*l0, c_n, temperature_K, t)

    values = [one(*lb, t) for lb, t in zip(ls, tdfs, strict=True)]
    mean, sem = mean_sem(values)
    out: dict = {"D_pm_SOL_m2_per_s": {"mean": mean, "sem": sem, "blocks": values},
                 "tdf": tdf_out}  # fmt: skip
    nu_e = frames.get("nu_e_cm3_per_mol")
    if nu_e is None:
        out["not_reported"] = "D_pm_VOL: needs nu_e_cm3_per_mol in transport"
        return out
    c_e = frames["c_e_mol_per_L"] * 1e-3  # mol/cm³
    factor = 1.0 - c_e * nu_e
    vol = [factor * v for v in values]
    vol_mean, vol_sem = mean_sem(vol)
    nu_e_err = frames.get("nu_e_err_cm3_per_mol")
    out["D_pm_VOL_m2_per_s"] = {
        "mean": vol_mean,
        "sem": vol_sem,
        "blocks": vol,
        "err_nu_e": None if nu_e_err is None else c_e * abs(mean) * nu_e_err,
    }
    out["volume_factor"] = factor
    return out
