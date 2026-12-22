"""Bound/free membership fixed per block, mixed molecules dropped (A10 §5, review item 1).

The rule is G2's (UnitcellMD `docs/decisions/delegated-2026-12-08-gruber.md` G2;
`studies/2026-12-08_gruber-vc-spectra/README.md` §3 and `analyze.py`, `classify`): per window,
a molecule is bound if its carbonyl O is within r_cut of some Li⁺ in every frame of the window,
free if in none, and mixed otherwise; mixed molecules are dropped from both classes for that
window. The author's review of 2026-12-14 (UnitcellMD#82) asks for exactly this rule in place
of the per-frame mask. The windows are the blocks of `raman.raman_spectrum`
(`uncertainty.blocks`: equal consecutive blocks, the remainder frames at the end unused).

G2 has no total series (it averages a VDOS per molecule within the bound and the free class
only). The total and the species series therefore stay the full sum of A10 §2 eq. (1) over
every molecule and frame; a mixed molecule is in `<species>` and `all` but in neither
`<species>:bound` nor `<species>:free`, so `<species>` = bound + free + mixed in every block.

Known answer: three axisymmetric "CO" molecules (C and a carbonyl O with one bond), each with
its own orientation and bond oscillation, so each molecule's α(t) is known in closed form.
Molecule 0 has a Li at 0.2 nm all the time (bound), molecule 1 none (free). Molecule 2 has a
Li at 0.2 nm for frames < 300, at 0.6 nm for 300–599, at 0.2 nm for 600–999 and at 0.6 nm in
the unused tail 1000–1002. With 1003 frames and 5 blocks of 200 frames and r_cut = 0.3 nm,
molecule 2 is bound in blocks 0, 3, 4, mixed in block 1 (crossing at 300) and free in block 2.
Its return at frame 600 lies exactly on the block 2/3 boundary and its last crossing in the
unused tail, so a block cut that differs from `uncertainty.blocks` by one frame makes block 2,
3 or 4 mixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import cli
from ucmd_analysis import constants as c
from ucmd_analysis import raman_model as rm
from ucmd_analysis.io import read_h5md
from ucmd_analysis.raman import raman_spectrum
from ucmd_analysis.uncertainty import blocks

BOHR = c.BOHR_IN_NM
DT_PS, N_FRAMES, N_BLOCKS, SIZE = 0.002, 1003, 5, 200
R0_NM, AMP_NM, BOX_NM, R_CUT = 0.12, 0.003, 6.0, 0.3
ALPHA0 = np.diag([8.0, 8.0, 9.5])  # a₀³, axisymmetric about the bond (z)
D = np.diag([0.2, 0.2, 1.4])  # ∂α/∂Q in a₀², Q the bond length
COMS = np.array([[1.0, 1.0, 1.0], [1.0, 4.0, 4.0], [4.0, 1.0, 4.0]])
NU = np.array([900.0, 1000.0, 1100.0])  # cm⁻¹, only to make the three α(t) differ
EDGES = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000)]
EXPECTED = {"bound": [2, 1, 1, 2, 2], "free": [1, 1, 2, 1, 1], "mixed": [0, 1, 0, 0, 0]}
MOL2_BOUND = [True, None, False, True, True]  # per block: bound, mixed (None), free


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


ROTS = [_rotation(np.random.default_rng(seed)) for seed in (21, 22, 23)]


def _write_model(path: Path) -> None:
    deriv = np.zeros((6, 3, 3))
    deriv[2], deriv[5] = -D, D  # k = 3·atom + axis: stretching the bond along z
    np.savez(
        path,
        format="ucmd-raman-model",
        format_version=1,
        molecule_type="CO",
        elements=np.array(["C", "O"]),
        xyz_ref_nm=np.array([[0.0, 0.0, -R0_NM / 2], [0.0, 0.0, R0_NM / 2]]),
        masses_amu=np.array([12.0, 12.0]),
        alpha0_au=ALPHA0,
        dalpha_dx_au=deriv,
        metadata=json.dumps({"units": {"alpha": "a0^3", "dalpha_dx": "a0^2", "xyz": "nm"}}),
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
        "components": [{"molecule_type": "CO", "count": 3}, {"molecule_type": "Li", "count": 2}],
    }


def _write_h5md(path: Path) -> np.ndarray:
    """The trajectory of the module docstring; returns each molecule's α(t), (frames, 3, 3, 3)."""
    import h5py

    t = np.arange(N_FRAMES) * DT_PS
    omega = 2 * np.pi * NU * c.SPEED_OF_LIGHT_CM_PER_PS
    dr = AMP_NM * np.cos(omega * t[:, None] + np.array([0.3, 1.7, 2.9]))  # (frames, 3)
    pos = np.empty((N_FRAMES, 8, 3))
    alpha = np.empty((N_FRAMES, 3, 3, 3))
    for m in range(3):
        local = np.zeros((N_FRAMES, 2, 3))
        local[:, 0, 2] = -(R0_NM + dr[:, m]) / 2
        local[:, 1, 2] = (R0_NM + dr[:, m]) / 2
        pos[:, 2 * m : 2 * m + 2] = local @ ROTS[m].T + COMS[m]
        u = ROTS[m] @ np.array([0.0, 0.0, 1.0])
        a_perp = 8.0 + 0.2 * dr[:, m] / BOHR
        a_par = 9.5 + 1.4 * dr[:, m] / BOHR
        alpha[:, m] = (a_perp[:, None, None] * np.eye(3)
                       + (a_par - a_perp)[:, None, None] * np.outer(u, u))  # fmt: skip
    x = np.array([1.0, 0.0, 0.0])
    pos[:, 6] = pos[:, 1].mean(axis=0) + 0.2 * x  # Li 0: next to molecule 0's O all the time
    f = np.arange(N_FRAMES)
    near = (f < 300) | ((f >= 600) & (f < 1000))
    pos[:, 7] = pos[:, 5].mean(axis=0) + np.where(near, 0.2, 0.6)[:, None] * x  # Li 1, molecule 2
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = np.arange(N_FRAMES), t, pos
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"] = np.arange(N_FRAMES), t
        e["value"] = np.tile(np.eye(3) * BOX_NM, (N_FRAMES, 1, 1))
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(_doc())
        u.attrs["engine_version"] = "synthetic"
    return alpha


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    traj, model = tmp_path / "t.h5", tmp_path / "CO.npz"
    alpha = _write_h5md(traj)
    _write_model(model)
    return traj, model, alpha


def test_block_membership_is_g2s_classify():
    """1 bound in every frame, 0 free in every frame, −1 mixed (G2 analyze.py `classify`);
    one frame on the other side of r_cut is enough to make a molecule mixed."""
    mask = np.array([
        [True, False, True, True, False],
        [True, False, False, True, False],
        [True, False, True, True, True],
    ])  # fmt: skip
    assert rm.block_membership(mask).tolist() == [1, 0, -1, 1, -1]


def test_membership_fixed_per_block_and_mixed_dropped(files):
    traj_path, model_path, alpha = files
    models = {"CO": rm.load_model(model_path)}
    traj = read_h5md(traj_path)
    li = traj.system.atoms_where("Li", "Li")
    out = rm.system_alpha(traj, models, n_blocks=N_BLOCKS, li_group=li, carbonyl_groups=["CO"],
                          r_cut_nm=R_CUT)  # fmt: skip
    meta, series = out["meta"], out["series"]
    assert meta["n_blocks"] == N_BLOCKS and meta["block_frames"] == SIZE
    assert meta["frames"] == N_BLOCKS * SIZE
    assert meta["membership"]["CO"] == EXPECTED
    # the membership blocks are the blocks raman_spectrum cuts from the same series
    assert [(s.start, s.stop) for s in blocks(len(series["CO:bound"]), N_BLOCKS)] == EDGES
    res = raman_spectrum(series["CO:bound"], DT_PS, 298.15, max_lag_ps=0.1, n_blocks=N_BLOCKS)
    assert res["settings"]["block_ps"] == pytest.approx(SIZE * DT_PS)

    total = alpha[: N_BLOCKS * SIZE].sum(axis=1)
    assert series["all"] == pytest.approx(total, rel=1e-10)
    assert series["CO"] == pytest.approx(total, rel=1e-10)
    for k, (lo, hi) in enumerate(EDGES):
        a = alpha[lo:hi]
        bound, free = a[:, 0].copy(), a[:, 1].copy()
        if MOL2_BOUND[k] is True:
            bound += a[:, 2]
        elif MOL2_BOUND[k] is False:
            free += a[:, 2]
        assert series["CO:bound"][lo:hi] == pytest.approx(bound, rel=1e-10), k
        assert series["CO:free"][lo:hi] == pytest.approx(free, rel=1e-10), k
        rest = series["CO"][lo:hi] - series["CO:bound"][lo:hi] - series["CO:free"][lo:hi]
        mixed = a[:, 2] if MOL2_BOUND[k] is None else np.zeros_like(a[:, 2])
        assert rest == pytest.approx(mixed, abs=1e-9), k


def test_chunked_reading_gives_the_same_series(files):
    """Chunks of 7 frames do not divide the 200-frame blocks; the result must not change."""
    traj_path, model_path, _ = files
    models = {"CO": rm.load_model(model_path)}
    traj = read_h5md(traj_path)
    li = traj.system.atoms_where("Li", "Li")
    kw = {"n_blocks": N_BLOCKS, "li_group": li, "carbonyl_groups": ["CO"], "r_cut_nm": R_CUT}
    whole = rm.system_alpha(traj, models, **kw)
    chunked = rm.system_alpha_from_h5md(traj_path, models, chunk_frames=7, **kw)
    assert chunked["meta"]["membership"] == whole["meta"]["membership"]
    assert chunked["meta"]["dt_ps"] == pytest.approx(DT_PS)
    assert sorted(chunked["series"]) == sorted(whole["series"]) == ["CO", "CO:bound", "CO:free",
                                                                    "all"]  # fmt: skip
    for key, value in whole["series"].items():
        assert chunked["series"][key] == pytest.approx(value, rel=1e-12, abs=1e-12), key


def test_cli_reports_the_counts_per_block(files, tmp_path: Path, capsys):
    traj_path, model_path, _ = files
    rc = cli.main([
        "raman", str(traj_path), "--model", f"CO={model_path}", "--temperature-K", "298.15",
        "--max-lag-ps", "0.1", "--n-blocks", str(N_BLOCKS), "--r-cut-nm", str(R_CUT),
        "--chunk-frames", "7", "--out-prefix", str(tmp_path / "run"),
    ])  # fmt: skip
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"CO": EXPECTED}
    assert out["settings"]["block_frames"] == SIZE
    assert out["frames"] == N_BLOCKS * SIZE
    notes = [ln for ln in (tmp_path / "run-raman.tsv").read_text(encoding="utf-8").splitlines()
             if ln.startswith("# note:")]  # fmt: skip
    counts = [ln for ln in notes if "CO molecules per block" in ln]
    assert len(counts) == 1
    assert "bound 2,1,1,2,2" in counts[0]
    assert "free 1,1,2,1,1" in counts[0]
    assert "mixed (dropped) 0,1,0,0,0" in counts[0]
    assert any("fixed per block" in ln for ln in notes)
    assert not any("per-frame" in ln for ln in notes)
