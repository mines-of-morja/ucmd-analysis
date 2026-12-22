"""One state point of the Gruber campaign (GRU-1, design §6): every analysis in one dict.

Runs density, Green–Kubo viscosity (from the thermo table of the GK run), TDF, transport
with Yeh–Hummer from that viscosity, D± from that TDF (solvent frame; volume frame too when
ν_e is given, design A11 §2; the TDF of each block with the L of the same block, so the TDF's
error is in the sem of D±, and the TDF's validation state goes with D± as `tdf_validation`),
Stefan–Maxwell (solvent merged and six-species), and clusters
(α_MD, §6.8). A step that raises is recorded as `{"error": ...}` so the other steps are kept;
the cross-point fits (DCW, mass action, Walden) are in gruber.py and run over a set of points,
not here.
"""

from __future__ import annotations

import numpy as np

from . import constants as c
from .association import clusters_with_blocks, contacts
from .cli import _group, _r_cut, _skip
from .io import read_h5md
from .salt_diffusion import salt_diffusion_from_transport
from .stefan_maxwell import stefan_maxwell
from .thermodynamic_factor import thermodynamic_factor
from .transport import FitWindow, transport
from .uncertainty import blocks as block_slices
from .uncertainty import mean_sem
from .viscosity import green_kubo, read_tensor, shear_components


def _step(out: dict, name: str, fn) -> dict | None:
    try:
        out[name] = fn()
    except Exception as exc:
        out[name] = {"error": f"{type(exc).__name__}: {exc}"}
        return None
    return out[name]


def analyze_point(
    trajectory: str,
    temperature_K: float,
    *,
    cation: str = "Li",
    anion: str = "PF6",
    cation_atom: str = "Li",
    anion_atom: str = "P",
    thermo: str | None = None,
    skip_ps: float = 500.0,
    thermo_skip_ps: float = 0.0,
    k_max_per_nm: float = 4.0,
    r_cut_nm: str = "auto",
    n_blocks: int = 5,
    max_lag_ps: float = 5.0,
    nu_e_cm3_per_mol: float | None = None,
    nu_e_err_cm3_per_mol: float | None = None,
) -> dict:
    """All per-point results as one JSON-serialisable dict (SI units as in the subcommands)."""
    out: dict = {"trajectory": trajectory, "thermo": thermo, "temperature_K": temperature_K,
                 "skip_ps": skip_ps}  # fmt: skip
    traj = read_h5md(trajectory)
    k = _skip(traj, skip_ps)
    if k:
        traj = read_h5md(trajectory, start=k)
    out["frames"] = len(traj)

    def density() -> dict:
        rho = traj.system.total_mass_amu() * c.AMU_IN_G / (traj.volumes_nm3() * c.NM3_IN_CM3)
        mean, sem = mean_sem([rho[s].mean() for s in block_slices(len(rho), n_blocks)])
        return {"density_g_cm3": {"mean": mean, "sem": sem}}

    _step(out, "density", density)

    eta_pa_s = None
    if thermo:

        def viscosity() -> dict:
            t, p, volume = read_tensor(thermo, thermo_skip_ps)
            dt = float(np.median(np.diff(t)))
            res = green_kubo(shear_components(p), dt, volume, temperature_K,
                             n_blocks=n_blocks, max_lag_ps=max_lag_ps)  # fmt: skip
            eta = res["viscosity_Pa_s"]
            res["viscosity_mPa_s"] = {"mean": eta["mean"] * 1e3, "sem": eta["sem"] * 1e3}
            return res

        res = _step(out, "viscosity", viscosity)
        if res is not None:
            eta_pa_s = res["viscosity_Pa_s"]["mean"]

    tdf = _step(out, "tdf", lambda: thermodynamic_factor(
        traj, cation, anion, k_max_nm=k_max_per_nm, n_blocks=n_blocks))  # fmt: skip

    def transport_step() -> dict:
        res = transport(traj, temperature_K, cation, anion, n_blocks=n_blocks,
                        window=FitWindow(), viscosity_Pa_s=eta_pa_s,
                        nu_e_cm3_per_mol=nu_e_cm3_per_mol,
                        nu_e_err_cm3_per_mol=nu_e_err_cm3_per_mol, keep_blocks=True)  # fmt: skip
        if tdf is not None and "TDF_newman" in tdf:
            res["salt_diffusion"] = salt_diffusion_from_transport(res, tdf["TDF_newman"]["blocks"])
            res["salt_diffusion"]["tdf_validation"] = tdf["_meta"]["validation"]
        del res["_blocks"]
        return res

    _step(out, "transport", transport_step)

    solvents = [name for name in traj.system.species if name not in (cation, anion)]
    _step(out, "stefan_maxwell_merged", lambda: stefan_maxwell(
        traj, temperature_K, merge={"solvent": solvents}, n_blocks=n_blocks))  # fmt: skip
    _step(out, "stefan_maxwell_species", lambda: stefan_maxwell(
        traj, temperature_K, n_blocks=n_blocks))  # fmt: skip

    def clusters() -> dict:
        a = _group(traj.system, f"{cation}:{cation_atom}")
        b = _group(traj.system, f"{anion}:{anion_atom}")
        r_cut = _r_cut(traj, a, b, r_cut_nm)
        res = clusters_with_blocks(contacts(traj.positions_nm, traj.boxes_nm, a, b, r_cut),
                                   n_blocks)  # fmt: skip
        res.update({"r_cut_nm": r_cut, "frames": len(traj)})
        return res

    _step(out, "clusters", clusters)
    return out
