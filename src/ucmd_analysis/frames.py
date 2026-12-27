"""Reference frames of the transference number (A1.5; ADR 0013 and design/A1.5.md of UnitcellMD).

t₊ depends on the reference velocity; κ does not. Three frames are reported for a 1:1 salt:

- COM: barycentric, the native MD frame;
- SOL: the mass-weighted velocity of all neutral species together (EC + EMC as one solvent),
  Newman's t₊⁰;
- VOL: the volume-averaged velocity (eNMR, Lehnert 2025), from SOL and the partial molar volumes:
  t₊^VOL = (1 − c_e ν_e) t₊^SOL + c_e (ν_e − ν₊)                       (Eq. 3 of the note)

A frame with reference displacement R changes the collective displacement of ion species i to
X_i = Σ_a Δr_a − N_i R. SOL is computed from such displacements; Eq. 2 of the note,
t₊^SOL = (t₊^COM − ω₋)/ω₀ with the mass fractions ω, is an independent check of it.

ν_e (the salt) is an input, in cm³/mol, whose source the caller records. How it splits into ν₊ and
ν₋ is a convention; both conventions of ADR 0013 are always reported, A as the central value and B
as its band.

VOLsp (only on request, with a partial molar volume ν_s for every solvent species): Eq. 3 splits
the solvent's share c₀ν₀ between EC and EMC by mass, i.e. by the SOL velocity. The volume average
of A1.5 §2.1, v_VOL = Σ_k c_k ν_k v_k over all species (weights c_k ν_k: Kilchert 2023 Eqs. 5–6,
Lehnert 2025 SI Table S4), splits it by volume. With φ_s = N_s ν_s / Σ_j N_j ν_j the volume fraction
of s within the solvent, the weights are

  Ψ_s = (1 − c_e ν_e) φ_s,   Ψ₊ = c_e ν₊,   Ψ₋ = c_e (ν_e − ν₊),   Σ Ψ = 1,

equal to c_k ν_k when the caller's volumes close (Σ_k c_k ν_k = 1, Euler's theorem for the box);
otherwise the solvent keeps Eq. 3's share 1 − c_e ν_e and the misfit is reported. By Eq. 1 of the
note, t₊^VOLsp = c₀ν₀ Σ_s φ_s t₊^(s) + c_e ν₋, so it differs from Eq. 3 by
c₀ν₀ Σ_s (φ_s − w_s) t₊^(s), w the mass fraction; with two solvents that is
c₀ν₀ (φ_EC − w_EC)(t₊^EC − t₊^EMC) (review RV-4). The two agree for equal partial specific
volumes ν_s/M_s. Which ν_s to use is the author's choice (A1.5 §2.2, note of 2026-12-24); there
are no defaults.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .fit import FitWindow, slope
from .io import System
from .msd import cross_msd, msd_series


@dataclass(frozen=True)
class IonVolumeConvention:
    nu_plus_cm3_per_mol: float
    err_cm3_per_mol: float | None  # as stated by the source; None if it states none
    source: str


#: ADR 0013: A is the central value, B the stated band.
ION_VOLUME_CONVENTIONS = {
    "A": IonVolumeConvention(
        -9.0, 2.0, "Li+ in PC at 25 C, TATB/TPTB scale: Marcus & Hefter, Chem. Rev. 104, 3405 "
        "(2004), Table 15",
    ),
    "B": IonVolumeConvention(
        1.1, None, "intrinsic volume of Li+: Marcus & Hefter, Chem. Rev. 104, 3405 (2004), Table 40"
    ),
}  # fmt: skip


@dataclass(frozen=True)
class FrameValue:
    t_plus: float
    t_minus: float
    total: float  # L₊₊ + L₋₋ − 2L₊₋ (∝ κ), slope units nm²/ps


def frame_t_plus(x_plus: np.ndarray, x_minus: np.ndarray, lags_ps: np.ndarray,
                 window: FitWindow) -> FrameValue:  # fmt: skip
    """t₊ of a 1:1 salt from the collective ion displacements X_i (frames, 3) in one frame."""
    lpp = slope(lags_ps, msd_series(x_plus), window)
    lmm = slope(lags_ps, msd_series(x_minus), window)
    lpm = slope(lags_ps, cross_msd(x_plus, x_minus), window)
    total = lpp + lmm - 2 * lpm
    return FrameValue((lpp - lpm) / total, (lmm - lpm) / total, total)


def sol_from_com(t_plus_com: float, omega_minus: float, omega_0: float) -> float:
    """Eq. 2 of the note; ω₋ and ω₀ are the mass fractions of the anion and of the solvent."""
    return (t_plus_com - omega_minus) / omega_0


def vol_from_sol(t_plus_sol: float, c_e_mol_per_cm3: float, nu_e_cm3_per_mol: float,
                 nu_plus_cm3_per_mol: float) -> float:  # fmt: skip
    """Eq. 3 of the note, with c₀ν₀ = 1 − c_e ν_e and ν₋ = ν_e − ν₊."""
    c_e, nu_e = c_e_mol_per_cm3, nu_e_cm3_per_mol
    return (1 - c_e * nu_e) * t_plus_sol + c_e * (nu_e - nu_plus_cm3_per_mol)


@dataclass(frozen=True)
class SolventFrame:
    """The solvent of a 1:1 electrolyte: all neutral species, as one mass-weighted body."""

    names: tuple[str, ...]
    masses_amu: dict[str, float]  # total mass per species
    omega_minus: float
    omega_0: float

    def displacement(self, com: dict[str, np.ndarray]) -> np.ndarray:
        """Centre of mass of the solvent, (frames, 3), in the frame of the given coordinates."""
        total = sum(self.masses_amu[n] for n in self.names)
        return sum(self.masses_amu[n] / total * com[n].mean(axis=1) for n in self.names)


def solvent_frame(system: System, cation: str, anion: str) -> SolventFrame | str:
    """The solvent frame, or the reason (a sentence) why there is none."""
    sp = system.species
    if not (sp[cation].count == sp[anion].count
            and sp[cation].formal_charge == -sp[anion].formal_charge):  # fmt: skip
        return "the SOL and VOL frames need a 1:1 salt with equal numbers of cations and anions"
    names = tuple(n for n in sp if n not in (cation, anion))
    if not names:
        return "no solvent: every species is an ion"
    for n in names:
        if sp[n].formal_charge != 0 or abs(sp[n].charge) > 1e-9:
            return f"{n} is charged ({sp[n].formal_charge:+d} e), so it is not a solvent"
    masses = {n: float(sp[n].masses.sum()) * sp[n].count for n in sp}
    total = sum(masses.values())
    return SolventFrame(names, masses, masses[anion] / total, sum(masses[n] for n in names) / total)


@dataclass(frozen=True)
class SolventVolume:
    """Partial molar volume of one solvent species in the electrolyte, given by the caller."""

    nu_cm3_per_mol: float
    err_cm3_per_mol: float | None  # as stated by the source; None if it states none
    source: str


def check_solvent_volumes(volumes: Mapping[str, SolventVolume], solvent: tuple[str, ...]) -> None:
    """Every solvent species needs its own ν with a source, and nothing else may have one."""
    for n, v in volumes.items():
        if n not in solvent:
            raise ValueError(f"{n} is not a solvent species (solvent: {', '.join(solvent)})")
        if not isinstance(v, SolventVolume):
            raise ValueError(f"the volume of {n} must be a SolventVolume (value, error, source)")
        if not 0 < v.nu_cm3_per_mol < math.inf:
            raise ValueError(f"the partial molar volume of {n} must be positive and finite")
        if v.err_cm3_per_mol is not None and not 0 < v.err_cm3_per_mol < math.inf:
            raise ValueError(
                f"the error of the partial molar volume of {n} must be positive and finite"
            )
        if not v.source.strip():
            raise ValueError(f"the partial molar volume of {n} needs a source")
    missing = [n for n in solvent if n not in volumes]
    if missing:
        raise ValueError(
            f"no partial molar volume for {', '.join(missing)}: every solvent species needs one, "
            "there is no default"
        )


def volume_fractions(counts: Mapping[str, int],
                     nu_solvent_cm3_per_mol: Mapping[str, float]) -> dict[str, float]:  # fmt: skip
    """φ_s = N_s ν_s / Σ_j N_j ν_j, the volume fraction of each species within the solvent."""
    vol = {n: counts[n] * nu for n, nu in nu_solvent_cm3_per_mol.items()}
    total = sum(vol.values())
    return {n: x / total for n, x in vol.items()}


def volume_weights(counts: Mapping[str, int], cation: str, anion: str, c_e_mol_per_cm3: float,
                   nu_e_cm3_per_mol: float, nu_plus_cm3_per_mol: float,
                   nu_solvent_cm3_per_mol: Mapping[str, float]) -> dict[str, float]:  # fmt: skip
    """Weights Ψ_k of the VOLsp reference velocity Σ_k Ψ_k v_k (module docstring); Σ Ψ_k = 1."""
    c_e, nu_e = c_e_mol_per_cm3, nu_e_cm3_per_mol
    phi = volume_fractions(counts, nu_solvent_cm3_per_mol)
    psi = {n: (1 - c_e * nu_e) * f for n, f in phi.items()}
    psi[cation] = c_e * nu_plus_cm3_per_mol
    psi[anion] = c_e * (nu_e - nu_plus_cm3_per_mol)
    return psi
