"""Per-point pipeline (point.py) on a synthetic Li/PF6/solvent trajectory and thermo table."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis.point import analyze_point

FRAMES, DT_PS, BOX = 6000, 0.5, 4.0
N_ION, N_S = 20, 80
MASS = {"Li": 6.94, "PF6": 144.96, "S": 90.0}


def _doc() -> dict:
    def mol(name: str, q: int, element: str) -> dict:
        atom = {"name": "X", "element": element, "mass_amu": MASS[name], "charge_e": 0.8 * q}
        return {"formal_charge_e": q, "atoms": [atom], "bonds": []}

    return {
        "atom_count": 2 * N_ION + N_S,
        "cell_nm": [[BOX, 0, 0], [0, BOX, 0], [0, 0, BOX]],
        "molecule_types": {
            "Li": mol("Li", 1, "Li"),
            "PF6": mol("PF6", -1, "P"),
            "S": mol("S", 0, "C"),
        },
        "components": [
            {"molecule_type": "Li", "count": N_ION},
            {"molecule_type": "PF6", "count": N_ION},
            {"molecule_type": "S", "count": N_S},
        ],
    }


def _write(tmp: Path) -> tuple[Path, Path]:
    import h5py

    rng = np.random.default_rng(2)
    sigma = np.array([0.09] * N_ION + [0.06] * N_ION + [0.15] * N_S)
    x = np.cumsum(rng.normal(size=(FRAMES, len(sigma), 3)) * sigma[None, :, None], axis=0)
    x += rng.uniform(0, BOX, (1, len(sigma), 3))
    times = np.arange(FRAMES) * DT_PS
    traj = tmp / "trajectory.h5"
    with h5py.File(traj, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = np.arange(FRAMES), times, x
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"] = np.arange(FRAMES), times
        e["value"] = np.tile(np.eye(3) * BOX, (FRAMES, 1, 1))
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(_doc())
        u.attrs["engine_version"] = "synthetic"
    n = 6000
    cols = ["time_ps", "volume_nm3", *(f"pressure_{k}_bar" for k in
                                       ("xx", "yy", "zz", "xy", "xz", "yz"))]  # fmt: skip
    table = np.column_stack([np.arange(n) * 0.01, np.full(n, BOX**3),
                             *rng.normal(0, 100, (6, n))])  # fmt: skip
    thermo = tmp / "thermo.tsv"
    np.savetxt(thermo, table, header="\t".join(cols), delimiter="\t", comments="# ")
    return traj, thermo


def test_every_step_reports_and_d_pm_uses_the_tdf(tmp_path: Path) -> None:
    traj, thermo = _write(tmp_path)
    out = analyze_point(str(traj), 300.0, thermo=str(thermo), skip_ps=10.0, max_lag_ps=0.2,
                        k_max_per_nm=4.0, cation_atom="Li", anion_atom="P",
                        nu_e_cm3_per_mol=60.0, nu_e_err_cm3_per_mol=3.0)  # fmt: skip
    steps = ("density", "viscosity", "tdf", "transport", "stefan_maxwell_merged",
             "stefan_maxwell_species", "clusters")  # fmt: skip
    for name in steps:
        assert "error" not in out[name], (name, out[name])
    assert out["density"]["density_g_cm3"]["mean"] > 0
    assert out["viscosity"]["viscosity_mPa_s"]["mean"] == pytest.approx(
        out["viscosity"]["viscosity_Pa_s"]["mean"] * 1e3
    )
    sd = out["transport"]["salt_diffusion"]
    # GRU-1: the TDF of each block goes with the L of the same block, so its error is in the sem
    assert sd["tdf"]["blocks"] == out["tdf"]["TDF_newman"]["blocks"]
    assert sd["tdf"]["mean"] == out["tdf"]["TDF_newman"]["mean"]
    assert sd["D_pm_SOL_m2_per_s"]["mean"] > 0
    # ucmd-analysis#3: D± takes the TDF's validation state with it (no electrolyte target passed)
    assert sd["tdf_validation"] == out["tdf"]["_meta"]["validation"]
    assert sd["tdf_validation"]["electrolyte_target_passed"] is False
    # UnitcellMD#82: with ν_e the volume frame is reported too (synthetic ν_e here)
    c_cm3 = out["transport"]["_meta"]["frames"]["c_e_mol_per_L"] * 1e-3
    assert sd["D_pm_VOL_m2_per_s"]["mean"] == pytest.approx(
        (1 - c_cm3 * 60.0) * sd["D_pm_SOL_m2_per_s"]["mean"], rel=1e-12
    )
    assert "D_Li_YH_m2_per_s" in out["transport"]  # viscosity from the GK step went in
    assert 0.0 <= out["clusters"]["free_cation_fraction"]["mean"] <= 1.0
    json.dumps(out)


def test_a_failing_step_does_not_lose_the_others(tmp_path: Path) -> None:
    traj, _ = _write(tmp_path)
    bad = tmp_path / "bad.tsv"
    bad.write_text("# time_ps\tvolume_nm3\n0\t64\n")
    out = analyze_point(str(traj), 300.0, thermo=str(bad), skip_ps=10.0, k_max_per_nm=4.0,
                        cation_atom="Li", anion_atom="P")  # fmt: skip
    assert "no pressure-tensor columns" in out["viscosity"]["error"]
    assert "error" not in out["transport"]
    assert "D_Li_YH_m2_per_s" not in out["transport"]
