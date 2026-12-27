"""Stefan–Maxwell diffusivities from the Onsager matrix of all species.

Convention (Fong et al., Macromolecules 53, 9503 (2020); Wheeler & Newman 2004). Species i has
number density c_i (1/m³), molecular mass M_i, and moves with velocity u_i relative to the
barycentre. The Onsager matrix L (1/(J m s)) is defined in the barycentric frame by

    J_i = c_i u_i = Σ_j L_ij f_j,   f_j = −∇μ_j (J/m, μ per molecule),   Σ_i M_i L_ij = 0,

with L_ij = 1/(6 k_B T V) d/dt ⟨Σ_a Δr_a^(i) · Σ_b Δr_b^(j)⟩ as in `transport`. The Stefan–Maxwell
equations are the pairwise friction balance

    c_i f_i = Σ_{j≠i} K_ij (u_i − u_j),   K_ij = K_ji = k_B T c_i c_j / (c_T Đ_ij),

c_T = Σ c_i. Writing it as f = F J gives F_ij = δ_ij Σ_k K_ik / c_i² − K_ij/(c_i c_j) (F c = 0:
a common velocity costs no friction). On the flux subspace Σ M_i J_i = 0 and with the Gibbs–Duhem
condition Σ c_i f_i = 0, L and F are each other's inverse; `stefan_maxwell_from_onsager` inverts
this exactly (pseudo-inverse of L, then the symmetric terms M bᵀ + b Mᵀ that F c = 0 fixes) and
reads K_ij from the off-diagonal of F. Đ_ij is symmetric and in m²/s. With n species there are
n(n−1)/2 values; the solvent–solvent ones are small differences of large numbers and noisy.

The measured L is symmetrised and projected onto Σ M_i L_ij = 0 (P L P, P = 1 − M Mᵀ/|M|²); how
far it was from that constraint is reported (`constraint_violation`).

`stefan_maxwell_green_kubo` is the Green–Kubo form of the same matrix, L_ij = 1/(3 k_B T V)
∫⟨J_i(0)·J_j(t)⟩dt with the species currents of `green_kubo` (A1.5), next to the Einstein form
over the same lags. Like A1.5 it checks the analysis, not the statistics.

Validation (A8 design §7 of UnitcellMD): A8.1, the round trip Đ → L → Đ
(`tests/test_stefan_maxwell.py`); A8.2, a synthetic trajectory with prescribed Đ whose L is built
by an independent route (the friction balance solved as a response problem), recovered within
3 block errors; A8.3, Green–Kubo against Einstein for every L_ij of that trajectory, within the
A1.5 criterion (`tests/test_stefan_maxwell_trajectory.py`).
"""

from __future__ import annotations

import numpy as np

from . import constants as c
from .fit import FitWindow, slope
from .green_kubo import running_integral, species_current
from .io import Trajectory
from .molecules import barycentric
from .msd import cross_msd, msd_series
from .uncertainty import blocks, mean_sem


def project_onsager(lmat: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetrise `lmat` and impose Σ_i M_i L_ij = 0. Returns (L', ‖L M‖/(‖L‖ ‖M‖))."""
    lsym = 0.5 * (lmat + lmat.T)
    m = np.asarray(masses, dtype=float)
    viol = float(np.linalg.norm(lsym @ m) / (np.linalg.norm(lsym) * np.linalg.norm(m)))
    p = np.eye(len(m)) - np.outer(m, m) / float(m @ m)
    return p @ lsym @ p, viol


def onsager_from_stefan_maxwell(dmat: np.ndarray, conc: np.ndarray, masses: np.ndarray,
                                kT: float) -> np.ndarray:  # fmt: skip
    """The forward map: Onsager matrix L of the Stefan–Maxwell diffusivities `dmat` (m²/s,
    symmetric, off-diagonal used), number densities `conc` (1/m³), masses, k_B T (J)."""
    n = len(conc)
    c_t = conc.sum()
    off = ~np.eye(n, dtype=bool)
    k = np.zeros((n, n))
    k[off] = (kT * np.outer(conc, conc) / (c_t * np.where(off, dmat, 1.0)))[off]
    f = -k / np.outer(conc, conc)
    f[np.diag_indices(n)] = k.sum(axis=1) / conc**2
    # orthonormal basis of the subspace Σ M_i J_i = 0
    z = np.linalg.svd(np.eye(n) - np.outer(masses, masses) / (masses @ masses))[0][:, : n - 1]
    return z @ np.linalg.inv(z.T @ f @ z) @ z.T


def stefan_maxwell_from_onsager(lmat: np.ndarray, conc: np.ndarray, masses: np.ndarray,
                                kT: float) -> np.ndarray:  # fmt: skip
    """Đ_ij (m²/s, symmetric, diagonal NaN) from a symmetric L with Σ_i M_i L_ij = 0 (see
    `project_onsager`), number densities `conc` (1/m³) and k_B T (J)."""
    conc = np.asarray(conc, dtype=float)
    m = np.asarray(masses, dtype=float)
    if np.linalg.norm(lmat @ m) > 1e-8 * np.linalg.norm(lmat) * np.linalg.norm(m):
        raise ValueError("L does not satisfy Σ_i M_i L_ij = 0; project it first")
    # On Σ M_i J_i = 0, F is the pseudo-inverse of L. The symmetric terms that vanish on that
    # subspace, M bᵀ + b Mᵀ, are fixed by F c = 0 (a common velocity costs no friction):
    #   β = b·c = −cᵀ F_S c / (2 M·c),  b = −(F_S c + β M)/(M·c).
    fs = np.linalg.pinv(lmat, hermitian=True)
    mc = float(m @ conc)
    beta = -float(conc @ fs @ conc) / (2.0 * mc)
    b = -(fs @ conc + beta * m) / mc
    f = fs + np.outer(m, b) + np.outer(b, m)
    k = -f * np.outer(conc, conc)
    out = kT * np.outer(conc, conc) / (conc.sum() * k)
    np.fill_diagonal(out, np.nan)
    return out


def _groups(traj: Trajectory, species: list[str] | None, merge: dict[str, list[str]] | None):
    """Names, masses (amu), counts and member weights of the analysed (pseudo-)species."""
    sys = traj.system
    base = species or [n for n in sys.species if sys.species[n].count > 0]
    merge = merge or {}
    merged = {m for group in merge.values() for m in group}
    unknown = [m for m in merged if m not in base]
    if unknown:
        raise ValueError(f"cannot merge {unknown[0]!r}: not a species of this analysis")
    names = [x for x in base if x not in merged] + list(merge)
    mass_of = {s: float(sys.species[s].masses.sum()) for s in base}
    count_of = {s: float(sys.species[s].count) for s in base}
    masses = np.empty(len(names))
    counts = np.empty(len(names))
    weight: dict[str, dict[str, float]] = {}  # name -> member -> multiplier of its Σ Δr
    for i, name in enumerate(names):
        members = merge.get(name, [name])
        counts[i] = sum(count_of[m] for m in members)
        masses[i] = sum(count_of[m] * mass_of[m] for m in members) / counts[i]
        weight[name] = {m: mass_of[m] / masses[i] if name in merge else 1.0 for m in members}
    return base, names, masses, counts, weight


def _frame_interval(traj: Trajectory) -> float:
    dt = np.diff(traj.times_ps)
    if len(dt) == 0 or not np.allclose(dt, dt[0], rtol=1e-6):
        raise ValueError("frames must be equally spaced")
    return float(dt[0])


def _record(results: dict[str, list[float]], names: list[str], lproj: np.ndarray,
            dsm: np.ndarray) -> None:  # fmt: skip
    n = len(names)
    for i in range(n):
        for j in range(i, n):
            results.setdefault(f"L_{names[i]}_{names[j]}", []).append(lproj[i, j])
            if i != j:
                results.setdefault(f"D_SM_{names[i]}_{names[j]}_m2_per_s", []).append(dsm[i, j])
                results.setdefault(f"inv_D_SM_{names[i]}_{names[j]}_s_per_m2", []).append(
                    1.0 / dsm[i, j]
                )


def stefan_maxwell(traj: Trajectory, temperature_K: float, *, species: list[str] | None = None,
                   merge: dict[str, list[str]] | None = None, n_blocks: int = 5,
                   window: FitWindow | None = None, keep_blocks: bool = False) -> dict:  # fmt: skip
    """L_ij of all species (barycentric frame) and the Stefan–Maxwell Đ_ij, with block errors.

    Species are the molecule types with a nonzero count (default: all, in manifest order). Keys:
    `L_<i>_<j>` (1/(J m s)), `D_SM_<i>_<j>_m2_per_s` for i before j; `_meta` has the inputs.

    `merge` = {"solvent": ["EC", "DMC", ...]} replaces those species by one pseudo-species (the
    usual pseudo-ternary Li⁺/PF6⁻/solvent): its number density is the sum, its mass the number
    average M̄, and its collective displacement Σ_i (M_i/M̄) Σ_a Δr_a, so that M̄ J_0 = Σ M_i J_i
    keeps Σ M_i L_ij = 0 exact. The six-species values are mostly noise at tens of ns.

    Đ_ij passes through a pole where the friction K_ij ∝ 1/Đ_ij changes sign, so a block or
    replica average of Đ is not meaningful for a weakly coupled pair (Li⁺–PF6⁻ here: a change of
    L₊₋ by its own noise moves Đ₊₋ from +7e-10 through ±∞ to −1e-10 m²/s). `inv_D_SM_*_s_per_m2`
    = 1/Đ_ij is the well-behaved quantity: average that, and read Đ from its mean.
    `keep_blocks` adds the per-block values under `_blocks`."""
    window = window or FitWindow()
    dt = _frame_interval(traj)
    sys = traj.system
    base, names, masses, counts, weight = _groups(traj, species, merge)
    n = len(names)
    com = {s: barycentric(traj, sys.species[s]) for s in base}
    kt = c.BOLTZMANN_J_PER_K * temperature_K
    results: dict[str, list[float]] = {}
    for block in blocks(len(traj), n_blocks):
        lags = np.arange(block.stop - block.start) * dt
        volume_m3 = float(traj.volumes_nm3()[block].mean()) * c.NM_IN_M**3
        sums = {
            name: sum(w * com[m][block].sum(axis=1) for m, w in weight[name].items())
            for name in names
        }
        lmat = np.empty((n, n))
        for i in range(n):
            for j in range(i, n):
                a, b = names[i], names[j]
                msd = msd_series(sums[a]) if i == j else cross_msd(sums[a], sums[b])
                s = slope(lags, msd, window) * c.NM2_PER_PS_IN_M2_PER_S
                lmat[i, j] = lmat[j, i] = s / (6.0 * kt * volume_m3)
        lproj, viol = project_onsager(lmat, masses)
        conc = counts / volume_m3
        dsm = stefan_maxwell_from_onsager(lproj, conc, masses, kt)
        results.setdefault("constraint_violation", []).append(viol)
        _record(results, names, lproj, dsm)
    out = {k: dict(zip(("mean", "sem"), mean_sem(v), strict=True)) for k, v in results.items()}
    out["_meta"] = {
        "temperature_K": temperature_K,
        "species": names,
        "merged": merge,
        "masses_amu": masses.tolist(),
        "frames": len(traj),
        "frame_interval_ps": dt,
        "blocks": n_blocks,
        "fit_window_fraction": [window.start, window.stop],
        "convention": "c_i f_i = sum_j K_ij (u_i - u_j), K_ij = kT c_i c_j/(c_T D_ij); "
        "barycentric frame, mu per molecule (module docstring)",
    }
    if keep_blocks:
        out["_blocks"] = dict(results)
    return out


def stefan_maxwell_green_kubo(traj: Trajectory, temperature_K: float, *,
                              plateau_ps: tuple[float, float], max_lag_ps: float,
                              species: list[str] | None = None,
                              merge: dict[str, list[str]] | None = None,
                              n_blocks: int = 5) -> dict:  # fmt: skip
    """Green–Kubo L_ij of all species and the Đ_ij from it, next to the Einstein form of
    `stefan_maxwell` fitted over the same lags (`plateau_ps`), on the same blocks.

    L_ij is the mean of the running integral over `plateau_ps` (no default: fix it before the
    comparison), with J_i = Σ_m w_m `species_current`(m) for the members m of species i (weights as
    in `stefan_maxwell`). Keys: `green_kubo` and `einstein_same_window` (each `L_<i>_<j>`,
    `D_SM_<i>_<j>_m2_per_s`, `inv_D_SM_<i>_<j>_s_per_m2`, `constraint_violation`; mean ± SEM over
    blocks) and `difference` (Green–Kubo − Einstein of every L_ij, paired by block). Both forms of
    one trajectory agree by construction when the sampling resolves the velocity correlation: this
    is a test of the analysis, not an independent estimate (A1.5)."""
    if traj.velocities_nm_per_ps is None:
        raise ValueError("the trajectory carries no velocities (read_h5md(..., velocities=True))")
    dt = _frame_interval(traj)
    lo, hi = plateau_ps
    if not 0 <= lo < hi <= max_lag_ps * (1 + 1e-9):
        raise ValueError(f"plateau window {lo}–{hi} ps must lie within 0–{max_lag_ps} ps")
    n_lag = round(max_lag_ps / dt) + 1
    size = len(traj) // n_blocks
    if size < 4 * n_lag:
        raise ValueError(
            f"blocks of {size} frames are too short for lags up to {max_lag_ps} ps ({n_lag} "
            "frames): at least four times as many are needed"
        )
    sys = traj.system
    base, names, masses, counts, weight = _groups(traj, species, merge)
    n = len(names)
    current = {s: species_current(traj, sys.species[s]) for s in base}
    flux = {name: sum(w * current[m] for m, w in weight[name].items()) for name in names}
    lags = np.arange(n_lag) * dt
    inside = (lags >= lo - 1e-9) & (lags <= hi + 1e-9)
    if not inside.any():
        raise ValueError(f"plateau window {lo}–{hi} ps holds no sample")
    kt = c.BOLTZMANN_J_PER_K * temperature_K
    gk: dict[str, list[float]] = {}
    for block in blocks(len(traj), n_blocks):
        volume_m3 = float(traj.volumes_nm3()[block].mean()) * c.NM_IN_M**3
        pre = c.NM2_PER_PS_IN_M2_PER_S / (3.0 * kt * volume_m3)
        lmat = np.empty((n, n))
        for i in range(n):
            for j in range(i, n):
                run = running_integral(flux[names[i]][block], flux[names[j]][block], dt, n_lag)
                lmat[i, j] = lmat[j, i] = pre * float(run[inside].mean())
        lproj, viol = project_onsager(lmat, masses)
        dsm = stefan_maxwell_from_onsager(lproj, counts / volume_m3, masses, kt)
        gk.setdefault("constraint_violation", []).append(viol)
        _record(gk, names, lproj, dsm)
    # exactly the lags of the window mean, as in `onsager_green_kubo`: `slope` truncates start·n
    # and stop·n, so lo/(n dt) and hi/(n dt) would land up to two frames early
    first, last = np.flatnonzero(inside)[[0, -1]]
    ein = stefan_maxwell(traj, temperature_K, species=species, merge=merge, n_blocks=n_blocks,
                         window=FitWindow((first + 0.5) / size, (last + 1.5) / size),
                         keep_blocks=True)  # fmt: skip
    same = ein["_blocks"]

    def stat(values) -> dict[str, float]:
        return dict(zip(("mean", "sem"), mean_sem(values), strict=True))

    return {
        "green_kubo": {k: stat(v) for k, v in gk.items()},
        "einstein_same_window": {k: stat(v) for k, v in same.items()},
        "difference": {
            k: stat(np.subtract(gk[k], same[k])) for k in gk if k.startswith("L_")
        },  # Green–Kubo − Einstein over the plateau window, paired by block
        "_meta": {
            "temperature_K": temperature_K,
            "species": names,
            "merged": merge or {},
            "masses_amu": masses.tolist(),
            "frames": len(traj),
            "frame_interval_ps": dt,
            "blocks": n_blocks,
            "plateau_ps": [lo, hi],
            "max_lag_ps": max_lag_ps,
            "note": "both forms use the same trajectory: agreement is a test of the analysis, "
            "not an independent estimate",
        },
    }
