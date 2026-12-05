"""D± (salt_diffusion.py): known answer, frame-change cross-check, algebra and CLI.

Test 1 is the Nernst–Hartley limit of uncorrelated ideal ions; test 2 checks the COM→SOL
transformation of the ion block against Eq. 2 of frames.py (`sol_from_com`) on random
positive-definite matrices — both are algebra, no trajectory needed. The trajectory and CLI
tests mirror test_frames.py.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ucmd_analysis import cli
from ucmd_analysis.constants import AVOGADRO_PER_MOL, BOLTZMANN_J_PER_K
from ucmd_analysis.frames import sol_from_com
from ucmd_analysis.io import Trajectory, system_from_json
from ucmd_analysis.salt_diffusion import (
    salt_diffusion,
    salt_diffusion_from_transport,
    solvent_frame_l,
)
from ucmd_analysis.transport import transport
from ucmd_analysis.uncertainty import mean_sem

T_K = 300.0
KT = BOLTZMANN_J_PER_K * T_K
C_N = 0.6e3 * AVOGADRO_PER_MOL  # 0.6 mol/L as a number concentration, 1/m³
MASS = {"Li": 6.94, "PF6": 144.964180970, "EC": 88.062, "EMC": 104.105}
N_IONS, N_EC, N_EMC, FRAMES, DT_PS, BOX_NM = 20, 40, 60, 2000, 0.5, 4.0


def test_nernst_hartley_limit() -> None:
    """Uncorrelated ideal ions, L⁰_ii = c D_i/(k_B T), L⁰₊₋ = 0, TDF = 1:
    D± = 2 D₊D₋/(D₊ + D₋) (Newman & Thomas-Alyea 2004 [eq. no. to be checked])."""
    d_p, d_m = 1.3e-9, 2.1e-10  # m²/s
    lpp, lmm = C_N * d_p / KT, C_N * d_m / KT
    got = salt_diffusion(lpp, lmm, 0.0, C_N, T_K, 1.0)
    assert got == pytest.approx(2.0 * d_p * d_m / (d_p + d_m), rel=1e-12)


def test_frame_change_matches_eq2() -> None:
    """t₊⁰ of the transformed L⁰ equals `sol_from_com` (Eq. 2) for random SPD L^M with
    realistic masses and concentrations, to 1e-12."""
    rng = np.random.default_rng(11)
    total_mass = N_IONS * (MASS["Li"] + MASS["PF6"]) + N_EC * MASS["EC"] + N_EMC * MASS["EMC"]
    omega_plus = N_IONS * MASS["Li"] / total_mass
    omega_minus = N_IONS * MASS["PF6"] / total_mass
    omega_0 = (N_EC * MASS["EC"] + N_EMC * MASS["EMC"]) / total_mass
    for _ in range(10):
        a = rng.normal(size=(2, 2)) * 1e-11
        lmat = a @ a.T + 1e-13 * np.eye(2)
        lpp, lmm, lpm = lmat[0, 0], lmat[1, 1], lmat[0, 1]
        t_plus_com = (lpp - lpm) / (lpp + lmm - 2 * lpm)
        l0 = solvent_frame_l(lpp, lmm, lpm, omega_plus, omega_minus, omega_0)
        t_plus_sol = (l0[0] - l0[2]) / (l0[0] + l0[1] - 2 * l0[2])
        assert t_plus_sol == pytest.approx(
            sol_from_com(t_plus_com, omega_minus, omega_0), abs=1e-12
        )


def test_d_pm_scales_linearly_with_tdf() -> None:
    lpp, lmm, lpm = 3e-11, 4e-12, 1e-12
    base = salt_diffusion(lpp, lmm, lpm, C_N, T_K, 1.4)
    assert salt_diffusion(lpp, lmm, lpm, C_N, T_K, 2.8) == pytest.approx(2.0 * base, rel=1e-12)


def test_refusals() -> None:
    """TDF ≤ 0 and non-binary systems (no SOL frame) are refused."""
    with pytest.raises(ValueError, match="positive"):
        salt_diffusion(1e-11, 1e-11, 0.0, C_N, T_K, 0.0)
    with pytest.raises(ValueError, match="positive"):
        salt_diffusion(1e-11, 1e-11, 0.0, C_N, T_K, -1.2)
    non_binary = {"_meta": {"temperature_K": T_K, "frames": {"not_reported":
                  "Na is charged (+1 e), so it is not a solvent"}}}  # fmt: skip
    with pytest.raises(ValueError, match="1:1"):
        salt_diffusion_from_transport(non_binary, 1.5)


def _result_dict(rng: np.random.Generator) -> dict:
    """A minimal `transport`-like result with per-block L and the frames meta."""
    omega_minus = (
        N_IONS
        * MASS["PF6"]
        / (N_IONS * (MASS["Li"] + MASS["PF6"]) + N_EC * MASS["EC"] + N_EMC * MASS["EMC"])
    )
    omega_0 = (N_EC * MASS["EC"] + N_EMC * MASS["EMC"]) / (
        N_IONS * (MASS["Li"] + MASS["PF6"]) + N_EC * MASS["EC"] + N_EMC * MASS["EMC"]
    )
    c_e = N_IONS / AVOGADRO_PER_MOL / (BOX_NM**3 * 1e-21) * 1e3  # mol/L
    blocks_l = []
    for _ in range(5):
        a = rng.normal(size=(2, 2)) * 1e-11
        lmat = a @ a.T + 2e-12 * np.eye(2)
        blocks_l.append((lmat[0, 0], lmat[1, 1], lmat[0, 1]))
    return {
        "L_pp": {"mean": float(np.mean([b[0] for b in blocks_l])), "sem": 0.0},
        "L_mm": {"mean": float(np.mean([b[1] for b in blocks_l])), "sem": 0.0},
        "L_pm": {"mean": float(np.mean([b[2] for b in blocks_l])), "sem": 0.0},
        "_blocks": {
            "L_pp": [b[0] for b in blocks_l],
            "L_mm": [b[1] for b in blocks_l],
            "L_pm": [b[2] for b in blocks_l],
        },
        "_meta": {
            "temperature_K": T_K,
            "frames": {"omega_minus": omega_minus, "omega_0": omega_0, "c_e_mol_per_L": c_e},
        },
    }


def test_block_wise_mean_sem() -> None:
    """With per-block L the result is mean ± sem (uncertainty.mean_sem) of the per-block D±."""
    rng = np.random.default_rng(3)
    result = _result_dict(rng)
    tdf = 1.7
    out = salt_diffusion_from_transport(result, tdf)
    f = result["_meta"]["frames"]
    omega_plus = 1.0 - f["omega_0"] - f["omega_minus"]
    c_n = f["c_e_mol_per_L"] * 1e3 * AVOGADRO_PER_MOL
    by_hand = [
        salt_diffusion(
            *solvent_frame_l(*v, omega_plus, f["omega_minus"], f["omega_0"]), c_n, T_K, tdf
        )
        for v in zip(
            result["_blocks"]["L_pp"],
            result["_blocks"]["L_mm"],
            result["_blocks"]["L_pm"],
            strict=True,
        )
    ]
    mean, sem = mean_sem(by_hand)
    assert out["D_pm_m2_per_s"]["mean"] == pytest.approx(mean, rel=1e-12)
    assert out["D_pm_m2_per_s"]["sem"] == pytest.approx(sem, rel=1e-12)
    assert out["D_pm_m2_per_s"]["blocks"] == pytest.approx(by_hand, rel=1e-12)
    assert out["frame"] == "solvent" and out["tdf"] == tdf
    # without _blocks the means are used and the sem is NaN
    bare = {k: v for k, v in result.items() if k != "_blocks"}
    single = salt_diffusion_from_transport(bare, tdf)
    assert single["D_pm_m2_per_s"]["mean"] > 0
    assert np.isnan(single["D_pm_m2_per_s"]["sem"])


def _trajectory(seed: int = 5) -> Trajectory:
    """Random walkers as in test_frames.py (ions share motion with EC, so the frames differ)."""
    doc = {
        "molecule_types": {
            name: {
                "formal_charge_e": q,
                "atoms": [
                    {"name": "X", "element": "X", "mass_amu": MASS[name], "charge_e": 0.75 * q}
                ],
                "bonds": [],
            }
            for name, q in (("Li", 1), ("PF6", -1), ("EC", 0), ("EMC", 0))
        },
        "components": [
            {"molecule_type": "Li", "count": N_IONS},
            {"molecule_type": "PF6", "count": N_IONS},
            {"molecule_type": "EC", "count": N_EC},
            {"molecule_type": "EMC", "count": N_EMC},
        ],
    }
    rng = np.random.default_rng(seed)
    sigma = [0.03] * N_IONS + [0.02] * N_IONS + [0.04] * N_EC + [0.05] * N_EMC
    steps = rng.normal(size=(FRAMES, len(sigma), 3)) * np.array(sigma)[None, :, None]
    shared = rng.normal(0.0, 0.02, (FRAMES, N_IONS, 3))
    steps[:, :N_IONS] += shared
    steps[:, 2 * N_IONS : 2 * N_IONS + N_IONS] += shared
    x = np.cumsum(steps, axis=0)
    return Trajectory(system_from_json(doc), np.arange(FRAMES), np.arange(FRAMES) * DT_PS, x,
                      np.tile(np.eye(3) * BOX_NM, (FRAMES, 1, 1)), {})  # fmt: skip


def test_from_transport_result_and_t_plus_sol_consistency() -> None:
    """End to end on a trajectory: D± positive with a sane size, and t₊ of the transformed
    per-block L⁰ reproduces the per-block t_plus_SOL of transport."""
    traj = _trajectory()
    out = transport(traj, T_K, "Li", "PF6", keep_blocks=True)
    f = out["_meta"]["frames"]
    omega_plus = 1.0 - f["omega_0"] - f["omega_minus"]
    for lpp, lmm, lpm, t_sol in zip(out["_blocks"]["L_pp"], out["_blocks"]["L_mm"],
                                    out["_blocks"]["L_pm"], out["_blocks"]["t_plus_SOL"],
                                    strict=True):  # fmt: skip
        l0 = solvent_frame_l(lpp, lmm, lpm, omega_plus, f["omega_minus"], f["omega_0"])
        t_plus = (l0[0] - l0[2]) / (l0[0] + l0[1] - 2 * l0[2])
        assert t_plus == pytest.approx(t_sol, abs=1e-9)
    sd = salt_diffusion_from_transport(out, 1.8)
    d = sd["D_pm_m2_per_s"]
    assert d["mean"] > 0 and d["sem"] > 0
    assert 1e-12 < d["mean"] < 1e-8  # between the ionic D's, m²/s


def test_cli_tdf_adds_salt_diffusion(tmp_path, capsys) -> None:
    import h5py

    traj = _trajectory()
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = traj.steps, traj.times_ps, traj.positions_nm
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"], e["value"] = traj.steps, traj.times_ps, traj.boxes_nm
        fh.create_group("parameters/ucmd")["system_json"] = json.dumps(traj.system.doc)
    args = ["transport", str(path), "--temperature-K", "300"]
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert "salt_diffusion" not in out
    assert cli.main([*args, "--tdf", "1.8"]) == 0
    out = json.loads(capsys.readouterr().out)
    sd = out["salt_diffusion"]
    assert sd["frame"] == "solvent" and sd["tdf"] == 1.8
    assert sd["D_pm_m2_per_s"]["mean"] > 0 and sd["D_pm_m2_per_s"]["sem"] > 0
    assert "_blocks" not in out
    expected = salt_diffusion_from_transport(
        transport(traj, 300.0, "Li", "PF6", keep_blocks=True), 1.8
    )
    assert sd["D_pm_m2_per_s"]["mean"] == pytest.approx(expected["D_pm_m2_per_s"]["mean"], rel=1e-9)
