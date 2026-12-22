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
    assert out["D_pm_SOL_m2_per_s"]["mean"] == pytest.approx(mean, rel=1e-12)
    assert out["D_pm_SOL_m2_per_s"]["sem"] == pytest.approx(sem, rel=1e-12)
    assert out["D_pm_SOL_m2_per_s"]["blocks"] == pytest.approx(by_hand, rel=1e-12)
    assert out["tdf"] == tdf
    # without ν_e in the transport result there is no VOL value, and the reason is given
    assert "D_pm_VOL_m2_per_s" not in out and "nu_e" in out["not_reported"]
    # without _blocks the means are used and the sem is NaN
    bare = {k: v for k, v in result.items() if k != "_blocks"}
    single = salt_diffusion_from_transport(bare, tdf)
    assert single["D_pm_SOL_m2_per_s"]["mean"] > 0
    assert np.isnan(single["D_pm_SOL_m2_per_s"]["sem"])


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
    d = sd["D_pm_SOL_m2_per_s"]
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
    assert sd["tdf"] == 1.8
    assert sd["D_pm_SOL_m2_per_s"]["mean"] > 0 and sd["D_pm_SOL_m2_per_s"]["sem"] > 0
    assert "_blocks" not in out
    expected = salt_diffusion_from_transport(
        transport(traj, 300.0, "Li", "PF6", keep_blocks=True), 1.8
    )
    assert sd["D_pm_SOL_m2_per_s"]["mean"] == pytest.approx(
        expected["D_pm_SOL_m2_per_s"]["mean"], rel=1e-9
    )
    assert "D_pm_VOL_m2_per_s" not in sd
    assert cli.main([*args, "--tdf", "1.8", "--nu-e-cm3-per-mol", "60"]) == 0  # synthetic ν_e
    sd = json.loads(capsys.readouterr().out)["salt_diffusion"]
    assert sd["D_pm_VOL_m2_per_s"]["mean"] == pytest.approx(
        sd["volume_factor"] * sd["D_pm_SOL_m2_per_s"]["mean"], rel=1e-12
    )


def _with_nu_e(result: dict, nu_e: float, nu_e_err: float | None) -> dict:
    """The frames meta that `transport(..., nu_e_cm3_per_mol=...)` adds (synthetic ν_e)."""
    frames = {**result["_meta"]["frames"], "nu_e_cm3_per_mol": nu_e,
              "nu_e_err_cm3_per_mol": nu_e_err}  # fmt: skip
    return {**result, "_meta": {**result["_meta"], "frames": frames}}


def test_volume_frame_is_one_minus_c_nu_e_times_the_solvent_frame() -> None:
    """UnitcellMD#82 (decided 2026-12-22): with ν_e, D±^VOL = (1 − c ν_e)·D±^SOL per block
    (A11 §2), and the ν_e error is a separate part c·D±^SOL·err(ν_e), as for t₊^VOL."""
    rng = np.random.default_rng(4)
    nu_e, nu_e_err = 60.0, 3.0  # cm³/mol, synthetic
    result = _with_nu_e(_result_dict(rng), nu_e, nu_e_err)
    out = salt_diffusion_from_transport(result, 1.7)
    c_cm3 = result["_meta"]["frames"]["c_e_mol_per_L"] * 1e-3  # mol/cm³
    sol, vol = out["D_pm_SOL_m2_per_s"], out["D_pm_VOL_m2_per_s"]
    assert vol["blocks"] == pytest.approx([(1 - c_cm3 * nu_e) * d for d in sol["blocks"]],
                                          rel=1e-12)  # fmt: skip
    assert (vol["mean"], vol["sem"]) == pytest.approx(mean_sem(vol["blocks"]), rel=1e-12)
    assert vol["err_nu_e"] == pytest.approx(c_cm3 * sol["mean"] * nu_e_err, rel=1e-12)
    assert out["volume_factor"] == pytest.approx(1 - c_cm3 * nu_e, rel=1e-12)
    assert "not_reported" not in out
    no_err = salt_diffusion_from_transport(_with_nu_e(_result_dict(rng), nu_e, None), 1.7)
    assert no_err["D_pm_VOL_m2_per_s"]["err_nu_e"] is None


def test_volume_frame_agrees_with_lehnert_eq9_from_the_com_frame() -> None:
    """Independent of `solvent_frame_l`: Lehnert 2025 Eq. 9, D^VOL/TDF^VOL =
    (c₀ν₀/ω₀)² D^COM/TDF^COM, with D^Ψ = (2k_BT·TDF^Ψ/c)·det L^Ψ/(L₊₊ + L₋₋ − 2L₊₋) and
    the frame rule of their SI Eq. S10, TDF^Ψ ∝ 1/Ψ₀ (TDF^SOL = our TDF, TDF^COM = TDF/ω₀,
    TDF^VOL = TDF/(c₀ν₀)). Evaluated on the COM-frame L directly, for random SPD L."""
    rng = np.random.default_rng(9)
    nu_e, tdf = 58.0, 1.6  # cm³/mol, synthetic
    for _ in range(5):
        result = _with_nu_e(_result_dict(rng), nu_e, None)
        out = salt_diffusion_from_transport(result, tdf)
        f = result["_meta"]["frames"]
        c_cm3 = f["c_e_mol_per_L"] * 1e-3
        c0nu0, omega_0 = 1.0 - c_cm3 * nu_e, f["omega_0"]
        c_n = f["c_e_mol_per_L"] * 1e3 * AVOGADRO_PER_MOL
        for d_vol, lpp, lmm, lpm in zip(out["D_pm_VOL_m2_per_s"]["blocks"],
                                        result["_blocks"]["L_pp"], result["_blocks"]["L_mm"],
                                        result["_blocks"]["L_pm"], strict=True):  # fmt: skip
            ratio = (lpp * lmm - lpm**2) / (lpp + lmm - 2 * lpm)
            d_com = 2 * KT * (tdf / omega_0) / c_n * ratio
            lehnert = (c0nu0 / omega_0) ** 2 * (tdf / c0nu0) / (tdf / omega_0) * d_com
            assert d_vol == pytest.approx(lehnert, rel=1e-10)


def test_per_block_tdf_is_paired_with_the_blocks_of_l() -> None:
    """GRU-1: a TDF per block (same trajectory, same blocks) is used block by block, so the
    TDF's own error enters the sem of D±; mismatched or missing blocks are refused."""
    rng = np.random.default_rng(6)
    result = _result_dict(rng)
    one_l = (result["_blocks"]["L_pp"][0], result["_blocks"]["L_mm"][0],
             result["_blocks"]["L_pm"][0])  # fmt: skip
    for key, value in zip(("L_pp", "L_mm", "L_pm"), one_l, strict=True):
        result["_blocks"][key] = [value] * 5  # no scatter of L: all of the sem is the TDF's
    tdfs = [1.5, 1.9, 1.7, 1.6, 1.8]
    out = salt_diffusion_from_transport(result, tdfs)
    base = salt_diffusion_from_transport(result, 1.0)["D_pm_SOL_m2_per_s"]["blocks"][0]
    d = out["D_pm_SOL_m2_per_s"]
    assert d["blocks"] == pytest.approx([base * t for t in tdfs], rel=1e-12)
    assert d["sem"] == pytest.approx(base * mean_sem(tdfs)[1], rel=1e-12)
    assert out["tdf"]["blocks"] == tdfs
    assert (out["tdf"]["mean"], out["tdf"]["sem"]) == pytest.approx(mean_sem(tdfs), rel=1e-12)
    with pytest.raises(ValueError, match="blocks"):
        salt_diffusion_from_transport(result, tdfs[:4])
    bare = {k: v for k, v in result.items() if k != "_blocks"}
    with pytest.raises(ValueError, match="blocks"):
        salt_diffusion_from_transport(bare, tdfs)
    with pytest.raises(ValueError, match="positive"):
        salt_diffusion_from_transport(result, [1.5, 1.9, -0.1, 1.6, 1.8])
