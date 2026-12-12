"""Raman α(t) assembly from a trajectory and QM derivative models (A10 §2, §3, §5, §9).

Known answers: the Kabsch rotation is recovered exactly for rigid geometries; a rigid molecule
keeps α = R α0 Rᵀ; a displacement d in the reference frame adds Σ_k (∂α/∂x_k) d_k (in bohr)
before rotation. End to end: diatomic-like "CO" molecules with the bond oscillating at
1000 cm⁻¹ in their own frame, one shared orientation, so the system tensor is a rotated single
harmonic mode with the analytic depolarization ratio ρ = 3γ′²/(45a′² + 4γ′²) of ∂α/∂Q.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import cli
from ucmd_analysis import constants as c
from ucmd_analysis.io import read_h5md, read_h5md_chunks
from ucmd_analysis.raman import band, raman_spectrum
from ucmd_analysis.raman_model import (
    check_topology,
    kabsch,
    load_model,
    molecule_alpha,
    system_alpha,
)

BOHR = c.BOHR_IN_NM
DT_PS, N_FRAMES, NU0 = 0.002, 25000, 1000.0  # ps, frames, cm⁻¹
R0_NM, AMP_NM, BOX_NM = 0.12, 0.003, 6.0  # bond length, vibration amplitude, box
N_CO = 4
# For a linear molecule the Kabsch rotation about the bond axis is undefined, so the model of
# the diatomic-like "CO" is axisymmetric about the bond (z) — as a real diatomic's α is. The
# answer is then independent of the arbitrary z rotation.
ALPHA0 = np.diag([8.0, 8.0, 9.5])
D = np.diag([0.2, 0.2, 1.4])  # ∂α/∂Q, a₀², Q the bond length
COMS = np.array([[1.0, 1.0, 1.0], [1.0, 4.0, 4.0], [4.0, 1.0, 4.0], [4.0, 4.0, 1.5]])


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


ROT0 = _rotation(np.random.default_rng(11))  # the one shared molecule orientation
AXIS = ROT0 @ np.array([0.0, 0.0, 1.0])  # the bond direction in the lab frame
REF = np.array([[0.0, 0.0, -R0_NM / 2], [0.0, 0.0, R0_NM / 2]])


def _write_model(path: Path) -> None:
    """The CO model with the same keys as tools/qm polarizability.write_model (NPZ + JSON)."""
    deriv = np.zeros((6, 3, 3))
    deriv[2], deriv[5] = -D, D  # k = 3*atom + axis; bond along z: ∂α/∂Q = D with Q the bond
    metadata = {
        "units": {"alpha": "a0^3", "dalpha_dx": "a0^2", "xyz": "nm"},
        "qm_method": "synthetic",
        "qm_basis": "synthetic",
        "qm_code": "synthetic",
        "qm_frozen_core": True,
        "fd_step_angstrom": 0.005,
        "fd_scheme": "central",
        "sha256_inputs": "0" * 64,
    }
    np.savez(
        path,
        format="ucmd-raman-model",
        format_version=1,
        molecule_type="CO",
        elements=np.array(["C", "O"]),
        xyz_ref_nm=REF,
        masses_amu=np.array([12.0, 12.0]),
        alpha0_au=ALPHA0,
        dalpha_dx_au=deriv,
        metadata=json.dumps(metadata),
    )


def _doc() -> dict:
    co = {
        "formal_charge_e": 0,
        "atoms": [
            {"name": "C", "element": "C", "mass_amu": 12.0, "charge_e": 0.0},
            {"name": "O", "element": "O", "mass_amu": 12.0, "charge_e": 0.0},
        ],
        "bonds": [{"atoms": [0, 1]}],
    }
    li = {
        "formal_charge_e": 1,
        "atoms": [{"name": "Li", "element": "Li", "mass_amu": 7.0, "charge_e": 0.8}],
        "bonds": [],
    }
    return {
        "molecule_types": {"CO": co, "Li": li},
        "components": [{"molecule_type": "CO", "count": N_CO}, {"molecule_type": "Li", "count": 2}],
    }


def _write_h5md(path: Path) -> np.ndarray:
    """Same layout as test_io_chunks._write_h5md. Returns Δr(t) per molecule (frames, N_CO)."""
    import h5py

    rng = np.random.default_rng(5)
    t = np.arange(N_FRAMES) * DT_PS
    omega = 2 * np.pi * NU0 * c.SPEED_OF_LIGHT_CM_PER_PS
    dr = AMP_NM * np.cos(omega * t[:, None] + rng.uniform(0, 2 * np.pi, N_CO))
    pos = np.empty((N_FRAMES, 2 * N_CO + 2, 3))
    for m in range(N_CO):
        local = np.zeros((N_FRAMES, 2, 3))
        local[:, 0, 2] = -(R0_NM + dr[:, m]) / 2
        local[:, 1, 2] = (R0_NM + dr[:, m]) / 2
        pos[:, 2 * m : 2 * m + 2] = local @ ROT0.T + COMS[m]
    o0 = pos[:, 1].mean(axis=0)  # molecule 0's carbonyl O, mean position
    pos[:, 2 * N_CO] = o0 + np.array([0.2, 0.0, 0.0])  # Li bound to molecule 0 (< 0.3 nm)
    pos[:, 2 * N_CO + 1] = [5.5, 5.5, 5.5]
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = np.arange(N_FRAMES), t, pos
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"] = np.arange(N_FRAMES), t
        e["value"] = np.tile(np.eye(3) * BOX_NM, (N_FRAMES, 1, 1))
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(_doc())
        u.attrs["engine_version"] = "synthetic"
    return dr


def test_kabsch_recovers_a_known_rotation():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(8, 3))
    masses = rng.uniform(1.0, 16.0, size=8)
    r_true = _rotation(rng)
    for noise in (0.0, 1e-4):
        x = ref @ r_true.T + rng.normal(size=3) + noise * rng.normal(size=ref.shape)
        rot = kabsch(ref, x, masses)
        assert np.linalg.det(rot) == pytest.approx(1.0)
        assert rot == pytest.approx(r_true, abs=5e-4)


def test_kabsch_is_vectorised():
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(6, 3))
    masses = rng.uniform(1.0, 16.0, size=6)
    r_true = _rotation(rng)
    x = (ref @ r_true.T)[None, None] + rng.normal(size=(3, 2, 1, 3))
    rot = kabsch(ref, x, masses)
    assert rot.shape == (3, 2, 3, 3)
    assert rot == pytest.approx(np.broadcast_to(r_true, (3, 2, 3, 3)), abs=1e-10)


def test_rigid_rotated_molecule_keeps_alpha0():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(5, 3))
    model = {
        "xyz_ref_nm": ref,
        "masses_amu": rng.uniform(1.0, 16.0, size=5),
        "alpha0_au": ALPHA0,
        "dalpha_dx_au": np.zeros((15, 3, 3)),
    }
    x = (ref @ ROT0.T)[None, None] + rng.normal(size=(4, 1, 1, 3))
    alpha = molecule_alpha(x, model)
    assert alpha.shape == (4, 1, 3, 3)
    assert alpha == pytest.approx(np.broadcast_to(ROT0 @ ALPHA0 @ ROT0.T, (4, 1, 3, 3)))


def test_displaced_molecule_alpha_is_analytic():
    """The Eckart/Kabsch frame projects overall rotation out of the displacement, so an exact
    analytic check needs a rotation-free displacement: a uniform expansion δ ∝ (ref − ref_com)
    keeps Σ m y δᵀ symmetric and the recovered rotation is exactly the applied one."""
    rng = np.random.default_rng(3)
    n = 6
    ref = rng.normal(size=(n, 3))
    masses = rng.uniform(1.0, 16.0, size=n)
    raw = rng.normal(size=(3 * n, 3, 3))
    deriv = 0.5 * (raw + raw.transpose(0, 2, 1))
    a = rng.normal(size=(3, 3))
    model = {
        "xyz_ref_nm": ref,
        "masses_amu": masses,
        "alpha0_au": a + a.T,
        "dalpha_dx_au": deriv,
    }
    disp = 0.01 * (ref - np.average(ref, axis=0, weights=masses))
    x = (ref + disp) @ ROT0.T + rng.normal(size=3)
    inner = model["alpha0_au"] + np.einsum("kij,k->ij", deriv, disp.reshape(-1) / BOHR)
    assert molecule_alpha(x, model) == pytest.approx(ROT0 @ inner @ ROT0.T, rel=1e-10)


def test_topology_mismatch_is_refused(tmp_path: Path):
    path = tmp_path / "CO.npz"
    _write_model(path)
    model = load_model(path)
    assert model["molecule_type"] == "CO"
    assert model["metadata"]["units"]["alpha"] == "a0^3"
    with pytest.raises(ValueError, match="position 0"):
        check_topology(model, ["O", "C"])
    with pytest.raises(ValueError, match="atom count"):
        check_topology(model, ["C", "O", "H"])
    check_topology(model, ["C", "O"])  # the matching order passes


def _expected_alpha(dr: np.ndarray) -> np.ndarray:
    """Σ_m [α⊥(t)·1 + (α∥(t) − α⊥(t)) u uᵀ] with u the lab bond axis, (frames, 3, 3) in a₀³.

    Axisymmetric model: α(t) = α⊥·1 + (α∥ − α⊥) u uᵀ in any gauge about the bond.
    """
    a_perp = 8.0 + 0.2 * dr / BOHR  # (frames, N_CO)
    a_par = 9.5 + 1.4 * dr / BOHR
    outer = np.einsum("a,b->ab", AXIS, AXIS)
    return (a_perp[:, :, None, None] * np.eye(3)
            + (a_par - a_perp)[:, :, None, None] * outer).sum(axis=1)  # fmt: skip


def test_end_to_end_cli_band_and_depolarization(tmp_path: Path, capsys):
    traj_path, model_path = tmp_path / "t.h5", tmp_path / "CO.npz"
    dr = _write_h5md(traj_path)
    _write_model(model_path)
    rc = cli.main([
        "raman", str(traj_path), "--model", f"CO={model_path}", "--temperature-K", "298.15",
        "--max-lag-ps", "5.0", "--n-blocks", "5", "--r-cut-nm", "0.3", "--chunk-frames", "7",
        "--out-prefix", str(tmp_path / "run"),
    ])  # fmt: skip
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["series"] == ["CO", "CO:bound", "CO:free", "all"]
    assert out["skipped_species"] == ["Li"] and out["unused_models"] == []
    assert out["r_cut_nm"] == pytest.approx(0.3)
    assert out["bound_fraction"]["CO"] == pytest.approx(1 / N_CO)
    assert out["frames"] == N_FRAMES

    models = {"CO": load_model(model_path)}
    traj = read_h5md(traj_path)
    li = traj.system.atoms_where("Li", "Li")
    whole = system_alpha(traj, models, li_group=li, carbonyl_groups=["CO"], r_cut_nm=0.3)
    chunked_parts: dict[str, list[np.ndarray]] = {}
    for chunk in read_h5md_chunks(traj_path, chunk_frames=7):
        part = system_alpha(chunk, models, li_group=li, carbonyl_groups=["CO"], r_cut_nm=0.3)
        for key, value in part["series"].items():
            chunked_parts.setdefault(key, []).append(value)
    for key, value in whole["series"].items():
        got = np.concatenate(chunked_parts[key])
        assert got == pytest.approx(value, rel=1e-10, abs=1e-12), key
    series = whole["series"]
    assert series["CO"] == pytest.approx(_expected_alpha(dr), rel=1e-10)
    assert series["CO:bound"] + series["CO:free"] == pytest.approx(series["CO"])
    a_perp = 8.0 + 0.2 * dr[:, 0] / BOHR
    a_par = 9.5 + 1.4 * dr[:, 0] / BOHR
    outer = np.einsum("a,b->ab", AXIS, AXIS)
    expected_m0 = a_perp[:, None, None] * np.eye(3) + (a_par - a_perp)[:, None, None] * outer
    assert series["CO:bound"] == pytest.approx(expected_m0, rel=1e-10)

    res = raman_spectrum(series["all"], DT_PS, 298.15, max_lag_ps=5.0, n_blocks=5)
    b = band(res, 900.0, 1100.0)
    a_prime = np.trace(D) / 3
    gamma2 = 1.5 * np.sum((D - a_prime * np.eye(3)) ** 2)
    rho = 3 * gamma2 / (45 * a_prime**2 + 4 * gamma2)
    assert b["depolarization_ratio"]["mean"] == pytest.approx(rho, rel=0.03)
    nu, s = res["wavenumber_cm"], res["classical"]["I_VV"]["mean"]
    w = (nu > 900) & (nu < 1100)
    assert np.sum(nu[w] * s[w]) / np.sum(s[w]) == pytest.approx(NU0, abs=2.0)

    # (f) the TSV follows the ucmd-table rules
    lines = (tmp_path / "run-raman.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# ucmd-table 1"
    assert any(ln.startswith("# title:") for ln in lines)
    assert any(ln.startswith("# note:") for ln in lines)
    plot, at = {}, 1
    while lines[at].startswith("#"):
        key, _, value = lines[at].lstrip("# ").partition(":")
        if key == "plot":
            plot = dict(word.split("=") for word in value.split())
        at += 1
    columns = lines[at].split("\t")
    assert plot == {"x": "wavenumber_cm", "y": "i_vv_classical", "group": "series"}
    assert all(col in columns for col in plot.values())
    rows = [ln.split("\t") for ln in lines[at + 1 :] if ln.strip()]
    assert all(len(row) == len(columns) for row in rows)
    assert len(rows) == len(out["series"]) * len(res["wavenumber_cm"])
    names = {row[columns.index("series")] for row in rows}
    assert names == set(out["series"])
