"""ADR 0020's temperature checks: the molecule-centre temperature T_com and ΔT_half.

Known answers:
- T_com: velocities built so that every frame's molecule-centre kinetic energy is exactly
  (3 N_mol − 3) k_B T / 2, so T_com = T with standard error 0.
- ΔT_half = Δt² ⟨Σ_i F_i²/(4 m_i)⟩ / ((3N − 3) k_B): forces with a known Σ F²/(4m) per frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.cli import main
from ucmd_analysis.temperature import (
    T_COM_TOLERANCE_K,
    com_temperature,
    delta_t_half,
    t_com_check,
    thermostat_targets,
)

N_MOL = 40
MASSES = (12.0, 16.0)  # two atoms per molecule


def _doc(*, drude: bool = False, constraints: bool = False) -> dict:
    atoms = [{"name": "C", "element": "C", "mass_amu": MASSES[0], "charge_e": 0.0},
             {"name": "O", "element": "O", "mass_amu": MASSES[1], "charge_e": 0.0}]  # fmt: skip
    if drude:
        atoms[1]["drude"] = {"charge_e": -1.0, "k_kjmol_nm2": 418400.0, "mass_amu": 0.4,
                             "thole_a": 2.6}  # fmt: skip
    mtype = {"formal_charge_e": 0, "atoms": atoms, "bonds": [{"atoms": [0, 1]}]}
    if constraints:
        mtype["constraints"] = [{"atoms": [0, 1], "length_nm": 0.12}]
    # two components of the same type: the canonical molecule order runs over both
    return {"molecule_types": {"CO": mtype},
            "components": [{"molecule_type": "CO", "count": N_MOL // 2},
                           {"molecule_type": "CO", "count": N_MOL // 2}]}  # fmt: skip


def _velocities(rng: np.random.Generator, temperature_K: float) -> np.ndarray:
    """One frame: both atoms of a molecule move together, zero total momentum, molecule-centre
    kinetic energy exactly (3 N_mol − 3) k_B T / 2."""
    v_mol = rng.normal(size=(N_MOL, 3))
    v_mol -= v_mol.mean(axis=0)  # equal molecule masses: zero total momentum
    m_mol = sum(MASSES)
    kin = 0.5 * m_mol * float((v_mol**2).sum())
    v_mol *= np.sqrt(0.5 * (3 * N_MOL - 3) * c.BOLTZMANN_KJMOL_PER_K * temperature_K / kin)
    return np.repeat(v_mol, 2, axis=0)


def _write(path: Path, *, temperatures_K=None, forces=None, dt_frame_ps: float = 10.0,
           t0_ps: float = 0.0, doc: dict | None = None, seed: int = 1) -> None:  # fmt: skip
    """A spec H5MD file with what the temperature checks read: system_json, and a velocity
    and/or force group (cores only; Drude particles are not in the trajectory)."""
    import h5py

    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as fh:
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(doc or _doc())
        if temperatures_K is not None:
            n = len(temperatures_K)
            g = fh.create_group("particles/all/velocity")
            g["step"] = np.arange(n) * 1000
            g["time"] = t0_ps + np.arange(n) * dt_frame_ps
            g["value"] = np.array([_velocities(rng, t) for t in temperatures_K])
        if forces is not None:
            g = fh.create_group("particles/all/force")
            g["step"] = np.arange(len(forces)) * 1000
            g["time"] = t0_ps + np.arange(len(forces)) * dt_frame_ps
            g["value"] = forces


# ---- T_com


def test_the_molecule_centre_temperature_is_exact(tmp_path: Path) -> None:
    f = tmp_path / "t.h5"
    _write(f, temperatures_K=[298.15] * 30)
    out = com_temperature(f)
    assert out["T_com_K"] == pytest.approx(298.15, rel=1e-12)
    assert out["se_K"] == pytest.approx(0.0, abs=1e-9)
    assert out["frames"] == 30 and out["molecules"] == N_MOL


def test_the_skip_counts_from_the_first_frame_and_the_error_comes_from_ten_blocks(
    tmp_path: Path,
) -> None:
    f = tmp_path / "t.h5"
    temps = [400.0] * 5 + list(np.linspace(290.0, 300.0, 23))  # a hot start, then a ramp
    _write(f, temperatures_K=temps, t0_ps=1000.0)  # a continued run: times do not start at 0
    out = com_temperature(f, skip_ps=50.0)  # frames at t ≥ 1050 ps: the ramp alone
    ramp = np.array(temps[5:])
    assert out["frames"] == 23
    assert out["T_com_K"] == pytest.approx(ramp.mean(), rel=1e-12)
    means = [b.mean() for b in np.array_split(ramp, 10)]  # 23 frames: blocks of 3 and 2
    assert out["se_K"] == pytest.approx(np.std(means, ddof=1) / np.sqrt(10), rel=1e-9)


def test_the_check_passes_within_half_a_kelvin_or_two_standard_errors(tmp_path: Path) -> None:
    for offset, ok in ((0.4, True), (-0.4, True), (0.6, False), (-0.6, False)):
        f = tmp_path / f"t{offset}.h5"
        _write(f, temperatures_K=[300.0 + offset] * 20)
        check = t_com_check(f, 300.0)
        assert check["ok"] is ok, offset
        assert check["T_com_K"] == pytest.approx(300.0 + offset)
        if not ok:
            assert "outside max(2 SE, 0.5 K)" in check["reason"]
    # 2 SE beats 0.5 K when the run is noisy: 20 frames make ten blocks of two, and blocks
    # that alternate between 297.6 and 303.6 K give a mean of 300.6 K with an SE of 1 K
    f = tmp_path / "noisy.h5"
    temps = [300.6 + (3.0 if (k // 2) % 2 else -3.0) for k in range(20)]
    _write(f, temperatures_K=temps)
    check = t_com_check(f, 300.0)
    assert check["se_K"] == pytest.approx(1.0, rel=1e-9) and check["ok"] is True
    assert T_COM_TOLERANCE_K == 0.5


def test_a_run_that_cannot_be_checked_does_not_pass(tmp_path: Path) -> None:
    missing = t_com_check(tmp_path / "none.h5", 300.0)
    assert missing["ok"] is False and missing["T_com_K"] is None
    assert "not checked" in missing["reason"] and "no trajectory" in missing["reason"]
    f = tmp_path / "forces_only.h5"
    _write(f, forces=np.zeros((20, 2 * N_MOL, 3)))
    assert com_temperature(f) is None
    no_v = t_com_check(f, 300.0)
    assert no_v["ok"] is False and "no velocities" in no_v["reason"]
    short = tmp_path / "short.h5"
    _write(short, temperatures_K=[300.0] * 9)  # fewer than ten frames
    assert t_com_check(short, 300.0)["ok"] is False


# ---- ΔT_half


def test_delta_t_half_has_its_closed_form(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n_atoms = 2 * N_MOL
    m = np.tile(MASSES, N_MOL)
    paths, per_file = [], []
    for k in range(3):
        forces = rng.normal(0.0, 400.0, (12, n_atoms, 3))  # kJ/(mol nm)
        f = tmp_path / f"f{k}.h5"
        _write(f, forces=forces, dt_frame_ps=0.1)
        paths.append(f)
        kept = forces[2:]  # skip 0.15 ps: frames at 0.2 ps and later
        s = np.mean([np.sum(x**2 / (4.0 * m[:, None])) for x in kept])
        per_file.append((1e-3) ** 2 * s / ((3 * n_atoms - 3) * c.BOLTZMANN_KJMOL_PER_K))
    out = delta_t_half(paths, timestep_fs=1.0, skip_ps=0.15)
    assert out["dT_half_per_file_K"] == pytest.approx(per_file, rel=1e-12)
    assert out["dT_half_K"] == pytest.approx(np.mean(per_file), rel=1e-12)
    assert out["stderr_K"] == pytest.approx(np.std(per_file, ddof=1) / np.sqrt(3), rel=1e-9)
    assert out["frames_per_file"] == [10, 10, 10]
    assert out["degrees_of_freedom"] == 3 * n_atoms - 3
    # Δt² scaling
    half = delta_t_half(paths, timestep_fs=0.5, skip_ps=0.15)
    assert half["dT_half_K"] == pytest.approx(out["dT_half_K"] / 4, rel=1e-12)


def test_the_thermostat_targets_of_adr_0020() -> None:
    t = thermostat_targets(293.15, 5.394)
    assert t["on_step"]["T_set_K"] == pytest.approx(293.15 - 2.0 / 3.0 * 5.394)
    assert t["half_step"]["T_set_K"] == pytest.approx(293.15 + 5.394 / 3.0)
    # V-1's 1 M box: T_set = 289.554 K for 293.15 K, i.e. (2/3) ΔT_half = 3.596 K
    assert thermostat_targets(293.15, 1.5 * 3.596)["on_step"]["T_set_K"] == pytest.approx(
        289.554, abs=1e-3
    )


def test_delta_t_half_refuses_drude_and_constrained_packages(tmp_path: Path) -> None:
    f = tmp_path / "d.h5"
    _write(f, forces=np.ones((3, 2 * N_MOL, 3)), doc=_doc(drude=True))
    with pytest.raises(ValueError, match=r"Drude.*T_com"):
        delta_t_half([f], timestep_fs=1.0)
    g = tmp_path / "c.h5"
    _write(g, forces=np.ones((3, 2 * N_MOL, 3)), doc=_doc(constraints=True))
    with pytest.raises(ValueError, match="constraints"):
        delta_t_half([g], timestep_fs=1.0)
    h = tmp_path / "v.h5"
    _write(h, temperatures_K=[300.0] * 3)
    with pytest.raises(ValueError, match="no forces"):
        delta_t_half([h], timestep_fs=1.0)


# ---- CLI


def test_cli_t_com_and_dt_half(tmp_path: Path, capsys) -> None:
    f = tmp_path / "t.h5"
    _write(f, temperatures_K=[298.0] * 20)
    assert main(["t-com", str(f), "--temperature-K", "298.15"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["T_com_K"] == pytest.approx(298.0)
    g = tmp_path / "f.h5"
    _write(g, forces=np.full((5, 2 * N_MOL, 3), 300.0), dt_frame_ps=0.1)
    assert main(["dt-half", str(g), "--timestep-fs", "1", "--temperature-K", "293.15"]) == 0
    out = json.loads(capsys.readouterr().out)
    m = np.tile(MASSES, N_MOL)
    s = np.sum(3 * 300.0**2 / (4.0 * m))
    expected = 1e-6 * s / ((6 * N_MOL - 3) * c.BOLTZMANN_KJMOL_PER_K)
    assert out["dT_half_K"] == pytest.approx(expected, rel=1e-12)
    assert out["targets"]["on_step"]["T_set_K"] == pytest.approx(293.15 - 2 * expected / 3)
