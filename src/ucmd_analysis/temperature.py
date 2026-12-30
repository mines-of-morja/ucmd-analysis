"""ADR 0020's temperature checks: the molecule-centre temperature T_com and ΔT_half.

At 1 fs with flexible X–H bonds, velocity Verlet's on-step kinetic temperature lies below the
temperature of the slow degrees of freedom, which carry density, D and η, by (2/3)·ΔT_half
(ADR 0020, study 2026-11-28_v3-thermo-consistency). A thermostat on the on-step kinetic energy
at T₀ therefore holds the molecule centres at T₀ + (2/3)·ΔT_half.

- **T_com** is the kinetic temperature of the molecules' centres of mass, with 3 N_mol − 3
  degrees of freedom (the total momentum is removed during the run), from stored velocities. Its
  standard error is that of the means of ten consecutive blocks of frames. **The check** (ADR
  0020 item 2): |T_com − T₀| ≤ max(2 SE, 0.5 K). A run without velocities, or with fewer than ten
  velocity frames after the skip, is not checked, and that is not a pass (#119).
- **ΔT_half** = Δt² ⟨Σ_i F_i²/(4 m_i)⟩ / (N_dof k_B), N_dof = 3N − 3, the half-step minus
  on-step kinetic temperature, from stored forces. Several files are pooled as the mean of their
  means, with the standard error over files.
- **Targets:** a thermostat on the on-step kinetic energy (the engine's and the bridge's own
  Nosé–Hoover chain) needs T₀ − (2/3)·ΔT_half (ADR 0020 item 2); one on the half-step kinetic
  energy (OpenMM's NoseHooverIntegrator) needs T₀ + (1/3)·ΔT_half (ADR 0020, review of
  2026-12-22). The analysis always uses T₀, never the target.
- **Refused:** ΔT_half of a package with constraints (the stored forces carry no constraint
  force, and the formula assumes flexible bonds) and of a Drude package (Drude particles are not
  in the trajectory; ADR 0020's review sets Drude targets from a T_com measurement instead).
- **Drude packages and T_com:** the trajectory holds the cores only (spec trajectory-h5md.md §2),
  each with the atom's total mass, so a molecule's momentum is that of its cores moving with the
  whole mass. The Drude particles' motion relative to their cores is left out.

The behaviour is that of V-1's `com_temperature` and `t_com_check`
(studies/2026-11-28_v1-viscosity-gk/analyze.py) and of the Tscan chain's `dthalf.py`
(studies/2026-12-12_gruber-vc-Tscan-M1/chain); written here from the equations. Differences: the
molecules and masses come from the embedded system.json, and the skip counts from the first
force frame (dthalf.py counted from t = 0; the same for a run that starts at 0).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import constants as c

T_COM_TOLERANCE_K = 0.5  # ADR 0020 item 2: T_com within 2 SE or 0.5 K of T₀
T_COM_BLOCKS = 10  # V-1 analyze.py: the error from ten blocks of frames


def _doc(fh) -> dict:
    raw = fh["parameters/ucmd/system_json"][()]
    return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))


def molecules(doc: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """(atom masses amu, global molecule index per atom, number of molecules) in canonical order
    (spec system-package.md §4): components in list order, instances, atoms."""
    mass, index, n = [], [], 0
    for comp in doc["components"]:
        atoms = doc["molecule_types"][comp["molecule_type"]]["atoms"]
        for _ in range(comp["count"]):
            mass += [a["mass_amu"] for a in atoms]
            index += [n] * len(atoms)
            n += 1
    return np.array(mass, dtype=np.float64), np.array(index, dtype=np.int64), n


def com_temperature(path: Path | str, skip_ps: float = 0.0, *,
                    n_blocks: int = T_COM_BLOCKS) -> dict | None:  # fmt: skip
    """Molecule-centre temperature (K) of the velocity frames at t ≥ t_first + skip_ps, with the
    standard error of the means of `n_blocks` consecutive blocks (np.array_split). None if the
    file has no velocities or fewer than `n_blocks` frames after the skip."""
    import h5py

    with h5py.File(path, "r") as fh:
        if "particles/all/velocity" not in fh:
            return None
        mass, mol, n_mol = molecules(_doc(fh))
        g = fh["particles/all/velocity"]
        t = np.asarray(g["time"][()], dtype=np.float64)
        v = g["value"]
        if v.shape[1] != len(mass):
            raise ValueError(f"{path}: {v.shape[1]} atoms in the velocities, {len(mass)} in "
                             "system.json")  # fmt: skip
        m_mol = np.bincount(mol, weights=mass, minlength=n_mol)
        temps = []
        for k in np.flatnonzero(t >= t[0] + skip_ps):
            vk = np.asarray(v[k], dtype=np.float64)
            p = np.stack([np.bincount(mol, weights=mass * vk[:, a], minlength=n_mol)
                          for a in range(3)], axis=1)  # fmt: skip
            kinetic = 0.5 * float((p * p / m_mol[:, None]).sum())  # kJ/mol
            temps.append(2.0 * kinetic / ((3 * n_mol - 3) * c.BOLTZMANN_KJMOL_PER_K))
    if len(temps) < n_blocks:
        return None
    means = [float(np.mean(b)) for b in np.array_split(np.array(temps), n_blocks)]
    return {
        "T_com_K": float(np.mean(temps)),
        "se_K": float(np.std(means, ddof=1) / np.sqrt(n_blocks)),
        "frames": len(temps),
        "molecules": n_mol,
        "skip_ps": skip_ps,
    }


def t_com_check(path: Path | str, temperature_K: float, skip_ps: float = 0.0, *,
                tolerance_K: float = T_COM_TOLERANCE_K) -> dict:  # fmt: skip
    """ADR 0020's check of one run against T₀ = `temperature_K`: `ok` if T_com lies within
    max(2 SE, tolerance_K). A missing file, no velocities or too few frames give `ok` False with
    T_com None and the reason: not checked is not a pass."""
    path = Path(path)
    tc = com_temperature(path, skip_ps) if path.is_file() else None
    if tc is None:
        why = ("no trajectory file" if not path.is_file()
               else "no velocities, or fewer than ten frames after the skip")  # fmt: skip
        return {"T_com_K": None, "se_K": None, "ok": False, "reason": f"T_com not checked ({why})"}
    t, se = tc["T_com_K"], tc["se_K"]
    out = {"T_com_K": t, "se_K": se, "ok": bool(abs(t - temperature_K) <= max(2 * se, tolerance_K))}
    if not out["ok"]:
        out["reason"] = (f"T_com {t:.3f} ± {se:.3f} K is {t - temperature_K:+.3f} K from "
                         f"T0 = {temperature_K} K, outside max(2 SE, {tolerance_K} K)")  # fmt: skip
    return out


def _refuse_for_delta_t_half(path: Path | str, doc: dict) -> None:
    for name, mtype in doc["molecule_types"].items():
        if any("drude" in a for a in mtype["atoms"]):
            raise ValueError(
                f"{path}: molecule type {name} has Drude particles, which are not in the "
                "trajectory; ADR 0020 (review 2026-12-22) sets the target of a Drude run from a "
                "T_com measurement, not from ΔT_half"
            )
        if mtype.get("constraints"):
            raise ValueError(
                f"{path}: molecule type {name} has constraints; the stored forces carry no "
                "constraint force, and ΔT_half here assumes flexible bonds"
            )


def delta_t_half(paths: Sequence[Path | str], timestep_fs: float,
                 skip_ps: float = 0.0) -> dict:  # fmt: skip
    """ΔT_half (K) at the time step `timestep_fs` from the force frames at t ≥ t_first + skip_ps
    of each file; the mean of the files' means and its standard error over files."""
    import h5py

    per, frames, n_dof = [], [], None
    for path in paths:
        with h5py.File(path, "r") as fh:
            doc = _doc(fh)
            _refuse_for_delta_t_half(path, doc)
            if "particles/all/force" not in fh:
                raise ValueError(f"{path}: no forces; run with [output.trajectory] forces = true")
            mass, _, _ = molecules(doc)
            g = fh["particles/all/force"]
            t = np.asarray(g["time"][()], dtype=np.float64)
            f = g["value"]
            keep = np.flatnonzero(t >= t[0] + skip_ps)
            if not len(keep):
                raise ValueError(f"{path}: no force frame after the skip of {skip_ps} ps")
            s = [float(np.sum(np.asarray(f[k], dtype=np.float64) ** 2 / (4.0 * mass[:, None])))
                 for k in keep]  # fmt: skip
        n_dof = 3 * len(mass) - 3
        dt_ps = timestep_fs * 1e-3
        per.append(dt_ps * dt_ps * float(np.mean(s)) / (n_dof * c.BOLTZMANN_KJMOL_PER_K))
        frames.append(len(keep))
    v = np.array(per)
    return {
        "timestep_fs": timestep_fs,
        "dT_half_K": float(v.mean()),
        "dT_half_per_file_K": v.tolist(),
        "frames_per_file": frames,
        "stderr_K": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
        "degrees_of_freedom": n_dof,
        "skip_ps": skip_ps,
    }


def thermostat_targets(temperature_K: float, dt_half_K: float) -> dict:
    """Thermostat targets that put the molecule centres at T₀ (ADR 0020 and its review)."""
    return {
        "on_step": {
            "T_set_K": temperature_K - 2.0 / 3.0 * dt_half_K,
            "for": "a thermostat on the on-step kinetic energy: the engine's and the bridge's own "
            "Nosé–Hoover chain (ADR 0020 item 2)",
        },
        "half_step": {
            "T_set_K": temperature_K + dt_half_K / 3.0,
            "for": "a thermostat on the half-step kinetic energy: OpenMM's NoseHooverIntegrator "
            "(ADR 0020, review of 2026-12-22)",
        },
        "note": "the analysis uses T0, never the target; production runs check T_com",
    }
