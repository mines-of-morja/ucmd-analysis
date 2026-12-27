"""The bound/free split of the Raman assembly: open points of A10 §5 (UnitcellMD
docs/design/A10-raman.md, "Differences from G2"; ucmd-analysis#10).

Known answer: axisymmetric diatomic molecules ("CO"-like: C and a contact-site atom with one
bond), each with its own orientation and bond oscillation, so each molecule's α(t) is known in
closed form, as in `test_raman_membership.py`. Every molecule has its own Li⁺ on a line through
its site atom, at a distance per frame given by the test, and the molecules are ≥ 2.8 nm apart,
so a Li touches only its own molecule.

- Point 4: a molecule that is bound in blocks 0, 2, 3 and free in block 1 leaves
  `<species>:bound` without a member in block 1. The series are totals, so the block is a sum
  over no molecule (α ≡ 0); the header names it, the totals keep it, and the depolarization
  ratio of `raman.band` leaves it out.
- Point 2: two carbonyl species CA and CB, each Li at 0.33 nm all the time. One cutoff of
  0.30 nm for both (today's pooled rule) makes both free; per-species cutoffs CA 0.35 nm,
  CB 0.30 nm make CA bound and CB free. The values are test inputs, not physical parameters.
- Point 3: an anion-like species PX (F–P, no O) is split by the Li–P contact only when asked
  (`split_sites`, CLI `--split-site PX:P`), with its own explicit cutoff; its Li is at 0.40 nm
  in blocks 0–1 and 0.60 nm in blocks 2–3, so with r_cut 0.45 nm it is bound, then free.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import cli
from ucmd_analysis import constants as c
from ucmd_analysis import raman_model as rm
from ucmd_analysis.io import Trajectory, system_from_json
from ucmd_analysis.raman import band, raman_spectrum

BOHR = c.BOHR_IN_NM
DT_PS, N_BLOCKS, SIZE = 0.002, 4, 1000
N_FRAMES = N_BLOCKS * SIZE
R0_NM, AMP_NM, BOX_NM = 0.12, 0.003, 9.0
ALPHA0 = np.diag([8.0, 8.0, 9.5])  # a₀³, axisymmetric about the bond (z)
D = np.diag([0.2, 0.2, 1.4])  # ∂α/∂Q in a₀², Q the bond length
SITE = {"CA": ("C", "O"), "CB": ("C", "O"), "PX": ("F", "P")}  # (other atom, site atom)


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _model(name: str, elements: tuple[str, str]) -> dict:
    deriv = np.zeros((6, 3, 3))
    deriv[2], deriv[5] = -D, D  # k = 3·atom + axis: stretching the bond along z
    return {
        "molecule_type": name,
        "elements": list(elements),
        "xyz_ref_nm": np.array([[0.0, 0.0, -R0_NM / 2], [0.0, 0.0, R0_NM / 2]]),
        "masses_amu": np.array([12.0, 12.0]),
        "alpha0_au": ALPHA0,
        "dalpha_dx_au": deriv,
        "metadata": {},
    }


def _write_model(path: Path, model: dict) -> None:
    np.savez(
        path,
        format="ucmd-raman-model",
        format_version=1,
        molecule_type=model["molecule_type"],
        elements=np.array(model["elements"]),
        xyz_ref_nm=model["xyz_ref_nm"],
        masses_amu=model["masses_amu"],
        alpha0_au=model["alpha0_au"],
        dalpha_dx_au=model["dalpha_dx_au"],
        metadata=json.dumps({"units": {"alpha": "a0^3", "dalpha_dx": "a0^2", "xyz": "nm"}}),
    )


def _doc(species: list[str], sites: dict[str, tuple[str, str]]) -> dict:
    types = {
        name: {
            "formal_charge_e": 0,
            "atoms": [
                {"name": e, "element": e, "mass_amu": 12.0, "charge_e": 0.0} for e in sites[name]
            ],
            "bonds": [{"atoms": [0, 1]}],
        }
        for name in dict.fromkeys(species)
    }
    types["Li"] = {
        "formal_charge_e": 1,
        "atoms": [{"name": "Li", "element": "Li", "mass_amu": 7.0, "charge_e": 0.8}],
        "bonds": [],
    }
    comps = [
        {"molecule_type": name, "count": species.count(name)} for name in dict.fromkeys(species)
    ]
    return {
        "molecule_types": types,
        "components": [*comps, {"molecule_type": "Li", "count": len(species)}],
    }


def _system(species: list[str], li_nm: list[np.ndarray], sites=SITE):
    """Positions (frames, atoms, 3), boxes and each molecule's α(t) (frames, molecules, 3, 3).

    `species` lists the molecules in canonical order (grouped by species); `li_nm[m]` is the
    distance (frames,) of molecule m's Li from its site atom (the second atom)."""
    n = len(species)
    t = np.arange(N_FRAMES) * DT_PS
    nu = 900.0 + 50.0 * np.arange(n)  # cm⁻¹, only to make the α(t) differ
    dr = AMP_NM * np.cos(
        2 * np.pi * nu * c.SPEED_OF_LIGHT_CM_PER_PS * t[:, None] + 0.7 * np.arange(n)
    )
    pos = np.empty((N_FRAMES, 3 * n, 3))
    alpha = np.empty((N_FRAMES, n, 3, 3))
    for m in range(n):
        rot = _rotation(40 + m)
        com = np.array([1.5 + 3.0 * (m % 3), 1.5 + 3.0 * ((m // 3) % 3), 1.5 + 3.0 * (m // 9)])
        local = np.zeros((N_FRAMES, 2, 3))
        local[:, 0, 2] = -(R0_NM + dr[:, m]) / 2
        local[:, 1, 2] = (R0_NM + dr[:, m]) / 2
        pos[:, 2 * m : 2 * m + 2] = local @ rot.T + com
        u = rot @ np.array([0.0, 0.0, 1.0])
        a_perp = 8.0 + 0.2 * dr[:, m] / BOHR
        a_par = 9.5 + 1.4 * dr[:, m] / BOHR
        alpha[:, m] = (a_perp[:, None, None] * np.eye(3)
                       + (a_par - a_perp)[:, None, None] * np.outer(u, u))  # fmt: skip
        # the Li sits on the bond axis beyond the site atom: closest to the site atom only
        pos[:, 2 * n + m] = pos[:, 2 * m + 1] + np.asarray(li_nm[m])[:, None] * u
    boxes = np.tile(np.eye(3) * BOX_NM, (N_FRAMES, 1, 1))
    return pos, boxes, alpha, _doc(species, sites)


def _traj(pos, boxes, doc) -> Trajectory:
    return Trajectory(system=system_from_json(doc), steps=np.arange(N_FRAMES),
                      times_ps=np.arange(N_FRAMES) * DT_PS, positions_nm=pos, boxes_nm=boxes,
                      provenance={})  # fmt: skip


def _write_h5md(path: Path, pos, boxes, doc) -> None:
    import h5py

    t = np.arange(N_FRAMES) * DT_PS
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = np.arange(N_FRAMES), t, pos
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"], e["value"] = np.arange(N_FRAMES), t, boxes
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(doc)
        u.attrs["engine_version"] = "synthetic"


def _per_block(*flags: bool) -> np.ndarray:
    """Li distance per frame: 0.2 nm (touching) in blocks flagged True, else 0.6 nm."""
    return np.repeat(np.where(np.array(flags), 0.2, 0.6), SIZE)


# Point 4: CA molecule 0 bound in blocks 0, 2, 3 and free in block 1; molecule 1 always free.
EMPTY_LI = [_per_block(True, False, True, True), _per_block(False, False, False, False)]


def test_empty_class_block_is_named_kept_in_the_totals_and_left_out_of_the_ratio():
    pos, boxes, alpha, doc = _system(["CA", "CA"], EMPTY_LI)
    traj = _traj(pos, boxes, doc)
    li = traj.system.atoms_where("Li", "Li")
    out = rm.system_alpha(traj, {"CA": _model("CA", SITE["CA"])}, n_blocks=N_BLOCKS, li_group=li,
                          carbonyl_groups=["CA"], r_cut_nm=0.3)  # fmt: skip
    assert out["meta"]["membership"]["CA"] == {
        "bound": [1, 0, 1, 1], "free": [1, 2, 1, 1], "mixed": [0, 0, 0, 0]
    }  # fmt: skip
    bound = out["series"]["CA:bound"]
    assert not np.any(bound[SIZE : 2 * SIZE])  # a sum over no molecule
    assert bound[:SIZE] == pytest.approx(alpha[:SIZE, 0], rel=1e-10)
    notes = rm.membership_notes(out["meta"])
    empty = [n for n in notes if "no member" in n]
    assert len(empty) == 1 and "CA:bound" in empty[0] and "block(s) 1" in empty[0]
    assert "CA:free" not in empty[0]

    res = raman_spectrum(bound, DT_PS, 298.15, max_lag_ps=1.0, n_blocks=N_BLOCKS)
    assert res["empty_blocks"] == [1]
    one = raman_spectrum(alpha[:, 0], DT_PS, 298.15, max_lag_ps=1.0, n_blocks=N_BLOCKS)
    b, b1 = band(res, 800.0, 1000.0), band(one, 800.0, 1000.0)
    # the total keeps the empty block: the mean is 3/4 of the molecule's own band area
    assert b["I_VV"]["mean"] == pytest.approx(0.75 * b1["I_VV"]["mean"], rel=0.01)
    assert b["depolarization_ratio"]["n_blocks"] == 3
    assert b["depolarization_ratio"]["mean"] == pytest.approx(
        b1["depolarization_ratio"]["mean"], rel=0.01)  # fmt: skip


def test_cli_names_the_empty_block(tmp_path: Path, capsys):
    pos, boxes, _, doc = _system(["CA", "CA"], EMPTY_LI)
    _write_h5md(tmp_path / "t.h5", pos, boxes, doc)
    _write_model(tmp_path / "CA.npz", _model("CA", SITE["CA"]))
    rc = cli.main([
        "raman", str(tmp_path / "t.h5"), "--model", f"CA={tmp_path / 'CA.npz'}",
        "--temperature-K", "298.15", "--max-lag-ps", "0.5", "--n-blocks", str(N_BLOCKS),
        "--r-cut-nm", "0.3", "--out-prefix", str(tmp_path / "run"),
    ])  # fmt: skip
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"]["CA"]["bound"] == [1, 0, 1, 1]
    notes = [ln for ln in (tmp_path / "run-raman.tsv").read_text(encoding="utf-8").splitlines()
             if ln.startswith("# note:")]  # fmt: skip
    assert any("CA:bound" in ln and "no member" in ln and "block(s) 1" in ln for ln in notes)


# Point 2: per-species cutoffs. Both Li at 0.33 nm from their molecule's carbonyl O.
STEADY_LI = [np.full(N_FRAMES, 0.33), np.full(N_FRAMES, 0.33)]
ALL_FREE = {"bound": [0] * 4, "free": [1] * 4, "mixed": [0] * 4}
ALL_BOUND = {"bound": [1] * 4, "free": [0] * 4, "mixed": [0] * 4}


def _two_species():
    pos, boxes, alpha, doc = _system(["CA", "CB"], STEADY_LI)
    traj = _traj(pos, boxes, doc)
    models = {name: _model(name, SITE[name]) for name in ("CA", "CB")}
    kw = {"n_blocks": N_BLOCKS, "li_group": traj.system.atoms_where("Li", "Li"),
          "carbonyl_groups": ["CA", "CB"]}  # fmt: skip
    return traj, models, kw, alpha


def test_per_species_cutoffs_classify_each_species_by_its_own():
    traj, models, kw, alpha = _two_species()
    pooled = rm.system_alpha(traj, models, r_cut_nm=0.30, **kw)
    assert pooled["meta"]["membership"] == {"CA": ALL_FREE, "CB": ALL_FREE}
    assert pooled["meta"]["r_cut_nm_per_species"] == {"CA": 0.30, "CB": 0.30}
    own = rm.system_alpha(traj, models, r_cut_nm={"CA": 0.35, "CB": 0.30}, **kw)
    assert own["meta"]["membership"] == {"CA": ALL_BOUND, "CB": ALL_FREE}
    assert own["meta"]["r_cut_nm_per_species"] == {"CA": 0.35, "CB": 0.30}
    assert own["series"]["CA:bound"] == pytest.approx(alpha[:, 0], rel=1e-10)
    assert own["series"]["CB:free"] == pytest.approx(alpha[:, 1], rel=1e-10)
    assert not np.any(own["series"]["CA:free"]) and not np.any(own["series"]["CB:bound"])
    notes = rm.membership_notes(own["meta"])
    assert any("r_cut per species" in n and "CA 0.35" in n and "CB 0.3" in n for n in notes)
    # the same value for every species is today's single cutoff, to the bit
    same = rm.system_alpha(traj, models, r_cut_nm={"CA": 0.30, "CB": 0.30}, **kw)
    assert same["meta"]["membership"] == pooled["meta"]["membership"]
    for key, value in pooled["series"].items():
        assert np.array_equal(same["series"][key], value), key


def test_per_species_cutoffs_must_name_every_split_species_and_no_other():
    traj, models, kw, _ = _two_species()
    with pytest.raises(ValueError, match="no r_cut for split species: CB"):
        rm.system_alpha(traj, models, r_cut_nm={"CA": 0.35}, **kw)
    with pytest.raises(ValueError, match="not split: XX"):
        rm.system_alpha(traj, models, r_cut_nm={"CA": 0.35, "CB": 0.3, "XX": 0.3}, **kw)
    with pytest.raises(ValueError, match="finite and positive: CA"):
        rm.system_alpha(traj, models, r_cut_nm={"CA": -0.35, "CB": 0.3}, **kw)


@pytest.fixture
def two_species_files(tmp_path: Path) -> list[str]:
    pos, boxes, _, doc = _system(["CA", "CB"], STEADY_LI)
    _write_h5md(tmp_path / "t.h5", pos, boxes, doc)
    args = ["raman", str(tmp_path / "t.h5"), "--temperature-K", "298.15", "--max-lag-ps", "0.5",
            "--n-blocks", str(N_BLOCKS)]  # fmt: skip
    for name in ("CA", "CB"):
        _write_model(tmp_path / f"{name}.npz", _model(name, SITE[name]))
        args += ["--model", f"{name}={tmp_path / f'{name}.npz'}"]
    return args


def test_cli_per_species_cutoffs(two_species_files, tmp_path: Path, capsys):
    rc = cli.main([*two_species_files, "--r-cut-nm", "CA=0.35", "--r-cut-nm", "CB=0.30",
                   "--out-prefix", str(tmp_path / "run")])  # fmt: skip
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"CA": ALL_BOUND, "CB": ALL_FREE}
    assert out["r_cut_nm"] is None
    assert out["r_cut_nm_per_species"] == {"CA": 0.35, "CB": 0.30}
    assert out["r_cut_how"] == {"CA": "given", "CB": "given"}
    text = (tmp_path / "run-raman.tsv").read_text(encoding="utf-8")
    assert "# note: r_cut_nm per species: CA = 0.35 (given); CB = 0.3 (given)" in text


def test_cli_single_cutoff_is_unchanged(two_species_files, capsys):
    assert cli.main([*two_species_files, "--r-cut-nm", "0.30"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"CA": ALL_FREE, "CB": ALL_FREE}
    assert out["r_cut_nm"] == 0.30
    assert out["r_cut_nm_per_species"] == {"CA": 0.30, "CB": 0.30}


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["0.3", "CA=0.35"], "not both"),
        (["CA=0.35"], "no value for the carbonyl species CB"),
        (["0.3", "0.4"], "one value"),
        (["CA=0.35", "CA=0.3", "CB=0.3"], "twice: CA"),
        (["CA=0.35", "CB=0.3", "XX=0.3"], "XX"),
    ],
)
def test_cli_refuses_ambiguous_cutoffs(two_species_files, capsys, values, message):
    argv = list(two_species_files)
    for v in values:
        argv += ["--r-cut-nm", v]
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert message in capsys.readouterr().err


def test_cli_auto_pooled_and_per_species(two_species_files, capsys, monkeypatch):
    """`auto` alone pools the carbonyl O of all species (today); `SPECIES=auto` takes only that
    species' carbonyl O. Atoms: CA = C 0, O 1; CB = C 2, O 3; Li 4, 5."""
    calls = []

    def fake(traj, a, b, value):
        calls.append((a.tolist(), b.tolist(), value))
        return 0.35 if value == "auto" else float(value)

    monkeypatch.setattr(cli, "_r_cut", fake)
    assert cli.main([*two_species_files, "--r-cut-nm", "auto"]) == 0
    assert calls == [([4, 5], [1, 3], "auto")]
    assert json.loads(capsys.readouterr().out)["r_cut_how"] == {
        "CA": "auto: first minimum of the pooled g(Li–O(carbonyl))",
        "CB": "auto: first minimum of the pooled g(Li–O(carbonyl))",
    }
    calls.clear()
    assert cli.main([*two_species_files, "--r-cut-nm", "CA=auto", "--r-cut-nm", "CB=0.30"]) == 0
    assert calls == [([4, 5], [1], "auto"), ([4, 5], [3], "0.30")]
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"CA": ALL_BOUND, "CB": ALL_FREE}
    assert out["r_cut_how"]["CA"] == "auto: first minimum of g(Li–O(carbonyl)) of CA alone"


# Point 3: an anion-like PX split by its P only when asked. CA's Li at 0.2 nm all the time.
PAIR_LI = [np.full(N_FRAMES, 0.2), np.repeat([0.40, 0.40, 0.60, 0.60], SIZE)]
PX_SPLIT = {"bound": [1, 1, 0, 0], "free": [0, 0, 1, 1], "mixed": [0] * 4}


def _with_anion():
    pos, boxes, alpha, doc = _system(["CA", "PX"], PAIR_LI)
    traj = _traj(pos, boxes, doc)
    models = {name: _model(name, SITE[name]) for name in ("CA", "PX")}
    return traj, models, alpha


def test_anion_split_by_its_p_only_when_asked():
    traj, models, alpha = _with_anion()
    kw = {"n_blocks": N_BLOCKS, "li_group": traj.system.atoms_where("Li", "Li"),
          "carbonyl_groups": ["CA"]}  # fmt: skip
    default = rm.system_alpha(traj, models, r_cut_nm=0.3, **kw)
    assert sorted(default["series"]) == ["CA", "CA:bound", "CA:free", "PX", "all"]
    assert default["meta"]["membership"] == {"CA": ALL_BOUND}
    split = rm.system_alpha(traj, models, r_cut_nm={"CA": 0.3, "PX": 0.45},
                            split_sites={"PX": ("P", None)}, **kw)  # fmt: skip
    assert split["meta"]["membership"] == {"CA": ALL_BOUND, "PX": PX_SPLIT}
    assert split["meta"]["split_sites"] == {"CA": "O:1", "PX": "P"}
    assert split["meta"]["carbonyl_species"] == ["CA"]
    px_bound, px_free = split["series"]["PX:bound"], split["series"]["PX:free"]
    assert px_bound[: 2 * SIZE] == pytest.approx(alpha[: 2 * SIZE, 1], rel=1e-10)
    assert not np.any(px_bound[2 * SIZE :]) and not np.any(px_free[: 2 * SIZE])
    assert px_free[2 * SIZE :] == pytest.approx(alpha[2 * SIZE :, 1], rel=1e-10)
    for key in default["series"]:  # the rest does not change
        assert np.array_equal(split["series"][key], default["series"][key]), key
    notes = rm.membership_notes(split["meta"])
    assert any("contact site" in n and "PX: P" in n for n in notes)


def test_anion_split_refusals():
    traj, models, _ = _with_anion()
    kw = {"n_blocks": N_BLOCKS, "li_group": traj.system.atoms_where("Li", "Li")}
    with pytest.raises(ValueError, match="PX: no contact site S"):
        rm.system_alpha(traj, models, r_cut_nm={"PX": 0.45}, split_sites={"PX": ("S", None)},
                        **kw)  # fmt: skip
    with pytest.raises(ValueError, match="no r_cut for split species: PX"):
        rm.system_alpha(traj, models, r_cut_nm={"CA": 0.3}, carbonyl_groups=["CA"],
                        split_sites={"PX": ("P", None)}, **kw)  # fmt: skip
    with pytest.raises(ValueError, match="needs li_group and r_cut_nm"):
        rm.system_alpha(traj, models, n_blocks=N_BLOCKS, split_sites={"PX": ("P", None)})
    # one number would put the Li–O cutoff on the Li–P contact: refused, as in the CLI
    with pytest.raises(ValueError, match="one value per split species"):
        rm.system_alpha(traj, models, r_cut_nm=0.3, carbonyl_groups=["CA"],
                        split_sites={"PX": ("P", None)}, **kw)  # fmt: skip
    with pytest.raises(ValueError, match="one value per split species"):
        rm.system_alpha(traj, models, r_cut_nm=0.45, split_sites={"PX": ("P", None)}, **kw)
    # a carbonyl species named again as a split site would lose its carbonyl site silently
    with pytest.raises(ValueError, match="carbonyl_groups and split_sites: CA"):
        rm.system_alpha(traj, models, r_cut_nm={"CA": 0.3}, carbonyl_groups=["CA"],
                        split_sites={"CA": ("C", None)}, **kw)  # fmt: skip


@pytest.fixture
def anion_files(tmp_path: Path) -> list[str]:
    pos, boxes, _, doc = _system(["CA", "PX"], PAIR_LI)
    _write_h5md(tmp_path / "t.h5", pos, boxes, doc)
    args = ["raman", str(tmp_path / "t.h5"), "--temperature-K", "298.15", "--max-lag-ps", "0.5",
            "--n-blocks", str(N_BLOCKS)]  # fmt: skip
    for name in ("CA", "PX"):
        _write_model(tmp_path / f"{name}.npz", _model(name, SITE[name]))
        args += ["--model", f"{name}={tmp_path / f'{name}.npz'}"]
    return args


def test_cli_anion_split(anion_files, tmp_path: Path, capsys):
    rc = cli.main([*anion_files, "--r-cut-nm", "0.3", "--split-site", "PX:P",
                   "--r-cut-nm", "PX=0.45", "--out-prefix", str(tmp_path / "run")])  # fmt: skip
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"CA": ALL_BOUND, "PX": PX_SPLIT}
    assert out["split_sites"] == {"PX": "PX:P"}
    assert out["r_cut_nm"] == 0.3
    assert out["r_cut_nm_per_species"] == {"CA": 0.3, "PX": 0.45}
    assert "PX:bound" in out["series"] and "PX:free" in out["series"]
    text = (tmp_path / "run-raman.tsv").read_text(encoding="utf-8")
    assert "PX = 0.45 (given)" in text
    # the anion alone, no carbonyl split
    assert cli.main([*anion_files, "--split-site", "PX:P", "--r-cut-nm", "PX=0.45"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["membership"] == {"PX": PX_SPLIT}
    assert out["carbonyl_species"] == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--split-site", "PX:P"], "needs --r-cut-nm PX=NM"),
        (["--split-site", "PX:P", "--r-cut-nm", "0.3"], "needs --r-cut-nm PX=NM"),
        (["--split-site", "PX:P", "--r-cut-nm", "PX=auto"], "G4"),
        (["--split-site", "XX:P", "--r-cut-nm", "XX=0.45"], "not a modelled species"),
        (["--split-site", "CA:O:1", "--r-cut-nm", "CA=0.3"], "carbonyl"),
        (["--split-site", "PX", "--r-cut-nm", "PX=0.45"], "SPECIES:ELEMENT"),
        (["--split-site", "PX:P", "--split-site", "PX:F", "--r-cut-nm", "PX=0.45"], "twice: PX"),
    ],
)
def test_cli_anion_split_refusals(anion_files, capsys, extra, message):
    with pytest.raises(SystemExit):
        cli.main([*anion_files, *extra])
    assert message in capsys.readouterr().err
