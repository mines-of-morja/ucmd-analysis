"""Green–Kubo viscosity by the time-decomposition method (Zhang, Otani, Maginn 2015), as V-1.

Known answer: if the five independent shear components are Ornstein–Uhlenbeck processes with
variance σ² and correlation time τ (a Maxwell fluid), then η = V σ² τ/(k_B T) exactly.

Also tested: the estimator against its definition, the fits against exact curves and a plain
least-squares loop, the consistency of one run split into seeds, the lower-bound flag, and
ADR 0020's T_com rule (#119): a run that fails the check, or has none, is left out.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.cli import main
from ucmd_analysis.viscosity import (
    ShearRun,
    TimeDecomposition,
    TwoExponentialFit,
    fit_power_law,
    read_tensor,
    running_viscosity,
    segments,
    shear_components,
    time_decomposition,
    viscosity_time_decomposition,
)

T_K, V_NM3 = 293.15, 78.5
ETA, TAU, DT = 3.0, 1.0, 0.01  # mPa s, ps, ps
FAST = TimeDecomposition(n_boot=40)


def _sigma_bar(eta_mPa_s: float, tau_ps: float) -> float:
    kt = c.BOLTZMANN_J_PER_K * T_K
    return math.sqrt(eta_mPa_s * 1e-3 * kt / (V_NM3 * 1e-27 * tau_ps * 1e-12)) / c.BAR_IN_PA


def maxwell_shear(n: int, seed: int, eta_mPa_s: float = ETA, tau_ps: float = TAU) -> np.ndarray:
    """(5, n) shear components in bar: independent OU processes, η = V σ² τ/(k_B T)."""
    rng = np.random.default_rng(seed)
    sigma = _sigma_bar(eta_mPa_s, tau_ps)
    phi = math.exp(-DT / tau_ps)
    x = np.empty((5, n))
    x[:, 0] = rng.normal(size=5) * sigma
    kick = rng.normal(size=(5, n)) * sigma * math.sqrt(1 - phi * phi)
    for i in range(1, n):
        x[:, i] = phi * x[:, i - 1] + kick[:, i]
    return x


def run(name: str, shear: np.ndarray, t0_ps: float = 0.0) -> ShearRun:
    return ShearRun(name, t0_ps + np.arange(shear.shape[1]) * DT, shear, V_NM3)


def passed(*names: str) -> dict:
    return {n: {"T_com_K": T_K, "se_K": 0.1, "ok": True} for n in names}


def write_thermo(path: Path, shear: np.ndarray) -> None:
    """A thermo table whose traceless shear combinations are `shear` (the isotropic part is
    zero: (xx−yy)/2 and (yy−zz)/2 are the 4th and 5th rows)."""
    n = shear.shape[1]
    xy, xz, yz, d1, d2 = shear
    yy = np.zeros(n)
    cols = ["step", "time_ps", "volume_nm3", "pressure_xx_bar", "pressure_yy_bar",
            "pressure_zz_bar", "pressure_xy_bar", "pressure_xz_bar", "pressure_yz_bar"]  # fmt: skip
    data = np.column_stack([np.arange(n), np.arange(n) * DT, np.full(n, V_NM3),
                            yy + 2 * d1, yy, yy - 2 * d2, xy, xz, yz])  # fmt: skip
    np.savetxt(path, data, delimiter="\t", header="\t".join(cols), comments="# ")


# ---- the pieces


def test_the_estimator_is_the_uncentred_mean_of_lagged_products() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(3.0, 100.0, (5, 64))  # a mean of 3 bar is kept: no centring
    n_lag, dt = 10, 0.002
    got = running_viscosity(x, dt, V_NM3, T_K, n_lag)
    acf = np.array([np.mean([np.mean(r[: 64 - k] * r[k:]) for r in x]) for k in range(n_lag)])
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (acf[1:] + acf[:-1]))]) * dt
    pref = V_NM3 * 1e-27 / (c.BOLTZMANN_J_PER_K * T_K) * c.BAR_IN_PA**2 * c.PS_IN_S * 1e3
    assert got == pytest.approx(pref * integral, rel=1e-10)


def test_segments_start_after_the_skip_and_drop_the_rest() -> None:
    t = 100.0 + np.arange(1050) * DT  # 10.5 ps, starting at 100 ps
    x = np.arange(5 * 1050, dtype=float).reshape(5, 1050)
    segs = segments(t, x, skip_ps=2.0, segment_ps=3.0)
    assert len(segs) == 2 and all(s.shape == (5, 300) for s in segs)
    assert segs[0][0, 0] == 200 and segs[1][0, 0] == 500  # rows 200–499 and 500–799


def test_the_power_law_fit_is_exact() -> None:
    t = np.geomspace(0.5, 100.0, 50)
    a, b = fit_power_law(t, 0.3 * t**0.8)
    assert a == pytest.approx(0.3, rel=1e-12) and b == pytest.approx(0.8, rel=1e-12)


def test_two_exponentials_are_recovered() -> None:
    t = np.geomspace(0.5, 200.0, 300)
    y = 1.0 * (1 - np.exp(-t / 0.8)) + 2.0 * (1 - np.exp(-t / 40.0))
    fit = TwoExponentialFit(t, np.ones_like(t))(y)
    assert fit["eta"] == pytest.approx(3.0, rel=0.02)
    assert fit["tau1_ps"] <= fit["tau2_ps"] <= t[-1]


def _loop_fit(t: np.ndarray, y: np.ndarray, w: np.ndarray, n_tau: int = 70) -> dict:
    """The fit by its definition: every pair τ1 ≤ τ2 of the grid by least squares, c ≥ 0 by the
    better single term where a coefficient comes out negative; the first smallest residual."""
    taus = np.geomspace(max(t[0], 1e-3) / 3.0, t[-1], n_tau)
    sw = np.sqrt(w)
    best = None
    for i, t1 in enumerate(taus):
        e1 = 1.0 - np.exp(-t / t1)
        for t2 in taus[i:]:
            e2 = 1.0 - np.exp(-t / t2)
            coef = np.linalg.lstsq(np.stack([e1, e2], axis=1) * sw[:, None], y * sw)[0]
            if (coef < 0).any():
                single = [max(0.0, float((e * sw) @ (y * sw) / ((e * sw) @ (e * sw))))
                          for e in (e1, e2)]  # fmt: skip
                r = [np.sum(w * (y - s * e) ** 2) for s, e in zip(single, (e1, e2), strict=True)]
                coef = np.array([single[0], 0.0]) if r[0] <= r[1] else np.array([0.0, single[1]])
            res = float(np.sum(w * (y - coef[0] * e1 - coef[1] * e2) ** 2))
            if best is None or res < best[0]:
                best = (res, coef, t1, t2)
    return {"eta": float(best[1].sum()), "tau1_ps": best[2], "tau2_ps": best[3]}


def test_the_vectorized_fit_equals_the_fit_by_its_definition() -> None:
    rng = np.random.default_rng(9)
    t = np.geomspace(0.5, 80.0, 120)
    w = t**-0.7
    fit = TwoExponentialFit(t, w)
    for k in range(6):
        y = 0.4 * (1 - np.exp(-t / 0.3)) + 2.0 * (1 - np.exp(-t / 9.0))
        y = y + rng.normal(0.0, 0.02 * (k + 1), len(t)) * np.sqrt(t / 80.0)
        got, ref = fit(y), _loop_fit(t, y, w)
        assert got["eta"] == pytest.approx(ref["eta"], rel=1e-10)
        assert (got["tau1_ps"], got["tau2_ps"]) == (ref["tau1_ps"], ref["tau2_ps"])


# ---- the method on a Maxwell fluid


def test_a_maxwell_fluid_gives_its_known_viscosity() -> None:
    runs = [run(f"r{k}", maxwell_shear(52_000, seed=k)) for k in range(4)]
    out = viscosity_time_decomposition(runs, T_K, skip_ps=20.0, segment_ps=100.0,
                                       checks=passed("r0", "r1", "r2", "r3"))  # fmt: skip
    assert out["segments"] == 20 and out["runs_used"] == ["r0", "r1", "r2", "r3"]
    assert out["eta_mPa_s"] == pytest.approx(ETA, rel=0.15)
    assert abs(out["eta_mPa_s"] - ETA) < 3 * out["eta_sd_mPa_s"]
    assert 0 < out["eta_sd_mPa_s"] < 0.2 * ETA
    assert abs(out["model_free_mPa_s"] - ETA) < 3 * out["model_free_sem_mPa_s"]
    assert out["model_free_lag_ps"] == pytest.approx(out["t_cut_ps"] / 2, abs=DT)
    assert out["lower_bound"] is False and out["fit"]["tau2_ps"] < out["t_cut_ps"]
    combined = math.hypot(out["eta_sd_mPa_s"], out["model_free_sem_mPa_s"])
    assert out["fit_minus_model_free_in_combined_se"] == pytest.approx(
        (out["eta_mPa_s"] - out["model_free_mPa_s"]) / combined
    )
    assert out["analysed_ps"] == pytest.approx(2000.0)
    assert out["settings"]["seed"] == 20261128 and out["settings"]["n_boot"] == 300
    assert "Zhang" in out["method"]


def test_one_run_split_into_seeds_gives_the_same_segments_and_value() -> None:
    x = maxwell_shear(80_000, seed=11)  # 800 ps: eight segments of 100 ps
    whole = viscosity_time_decomposition([run("all", x)], T_K, skip_ps=0.0, segment_ps=100.0,
                                         checks=passed("all"), settings=FAST)  # fmt: skip
    halves = [run("a", x[:, :40_000]), run("b", x[:, 40_000:], t0_ps=400.0)]
    split = viscosity_time_decomposition(halves, T_K, skip_ps=0.0, segment_ps=100.0,
                                         checks=passed("a", "b"), settings=FAST)  # fmt: skip
    for key in ("eta_mPa_s", "eta_sd_mPa_s", "t_cut_ps", "b", "model_free_mPa_s"):
        assert split[key] == whole[key], key
    assert split["segments"] == whole["segments"] == 8
    # the order of the runs changes neither the mean curve nor the fit
    swapped = viscosity_time_decomposition(halves[::-1], T_K, skip_ps=0.0, segment_ps=100.0,
                                           checks=passed("a", "b"), settings=FAST)  # fmt: skip
    assert swapped["eta_mPa_s"] == pytest.approx(whole["eta_mPa_s"], rel=1e-12)
    assert swapped["t_cut_ps"] == whole["t_cut_ps"]


def test_independent_seeds_agree_with_their_pool() -> None:
    seeds = [run(f"s{k}", maxwell_shear(62_000, seed=20 + k)) for k in range(3)]
    checks = passed("s0", "s1", "s2")
    pooled = viscosity_time_decomposition(seeds, T_K, skip_ps=20.0, segment_ps=100.0,
                                          checks=checks)  # fmt: skip
    assert pooled["segments"] == 18
    assert abs(pooled["eta_mPa_s"] - ETA) < 3 * pooled["eta_sd_mPa_s"]
    singles = [viscosity_time_decomposition([s], T_K, skip_ps=20.0, segment_ps=100.0,
                                            checks=checks) for s in seeds]  # fmt: skip
    for one in singles:
        assert one["segments"] == 6
        assert abs(one["eta_mPa_s"] - pooled["eta_mPa_s"]) < 3 * one["eta_sd_mPa_s"]
    # the pool is more precise than a single seed, about as 1/√3
    assert pooled["eta_sd_mPa_s"] < np.mean([s["eta_sd_mPa_s"] for s in singles])


def test_a_window_shorter_than_the_relaxation_is_a_lower_bound() -> None:
    # τ = 20 ps against a window of 40 % of 50 ps: the running integral is still rising
    x = maxwell_shear(100_000, seed=31, tau_ps=20.0)
    out = viscosity_time_decomposition([run("slow", x)], T_K, skip_ps=0.0, segment_ps=50.0,
                                       checks=passed("slow"), settings=FAST)  # fmt: skip
    assert out["lower_bound"] is True
    assert out["fit"]["tau2_ps"] >= 0.999 * out["t_cut_ps"]


def test_too_few_segments_give_no_value_and_say_why() -> None:
    one = [run("r", maxwell_shear(25_000, seed=1))]
    out = viscosity_time_decomposition(one, T_K, skip_ps=0.0, segment_ps=100.0, checks=passed("r"))
    assert "eta_mPa_s" not in out and "fewer than three segments (2" in out["missing"]


def test_curves_and_lags_must_fit_the_window() -> None:
    lags = np.arange(400) * DT
    with pytest.raises(ValueError, match="segments"):
        time_decomposition(np.ones((1, 400)), lags)
    with pytest.raises(ValueError, match="fit_from_ps"):
        time_decomposition(np.ones((4, 400)), lags, TimeDecomposition(fit_from_ps=0.0))


# ---- ADR 0020's T_com rule (#119)


@pytest.fixture(scope="module")
def four_runs() -> list[ShearRun]:
    return [run(f"r{k}", maxwell_shear(12_000, seed=10 + k)) for k in range(4)]


def _td(runs, checks, **kw) -> dict:
    return viscosity_time_decomposition(runs, T_K, skip_ps=20.0, segment_ps=50.0, checks=checks,
                                        settings=FAST, **kw)  # fmt: skip


def test_a_run_that_fails_the_check_is_left_out(four_runs) -> None:
    checks = passed("r0", "r1", "r3")
    checks["r2"] = {"T_com_K": T_K + 0.6, "se_K": 0.0, "ok": False,
                    "reason": "T_com 293.750 ± 0.000 K is +0.600 K from T0"}  # fmt: skip
    out = _td(four_runs, checks)
    assert out["runs_used"] == ["r0", "r1", "r3"] and out["segments"] == 6
    assert [e["run"] for e in out["excluded_runs"]] == ["r2"]
    assert "T_com" in out["excluded_runs"][0]["reason"]
    assert [(r["run"], r["ok"]) for r in out["T_com"]] == [
        ("r0", True), ("r1", True), ("r2", False), ("r3", True)]  # fmt: skip
    assert "left out" in out["t_com_rule"]
    ref = _td([four_runs[k] for k in (0, 1, 3)], passed("r0", "r1", "r3"))
    assert out["eta_mPa_s"] == ref["eta_mPa_s"] and out["eta_sd_mPa_s"] == ref["eta_sd_mPa_s"]


def test_a_missing_check_does_not_count_as_passed(four_runs) -> None:
    checks = passed("r0", "r2")
    checks["r3"] = {"T_com_K": None, "se_K": None, "ok": False,
                    "reason": "T_com not checked (no velocities)"}  # fmt: skip
    out = _td(four_runs, checks)  # r1 has no entry at all
    assert out["runs_used"] == ["r0", "r2"]
    assert [e["run"] for e in out["excluded_runs"]] == ["r1", "r3"]
    assert all("not checked" in e["reason"] for e in out["excluded_runs"])


def test_report_only_is_an_explicit_opt_in(four_runs) -> None:
    out = _td(four_runs, {"r2": {"T_com_K": T_K + 0.6, "se_K": 0.0, "ok": False, "reason": "x"}},
              t_com_report_only=True)  # fmt: skip
    assert out["runs_used"] == ["r0", "r1", "r2", "r3"] and out["excluded_runs"] == []
    assert [r["ok"] for r in out["T_com"]] == [False, False, False, False]
    assert "report only" in out["t_com_rule"]
    with pytest.raises(ValueError, match="checks"):
        _td(four_runs, None)


# ---- CLI


def _velocity_file(path: Path, temperature_K: float) -> None:
    """40 two-atom molecules, 20 velocity frames at exactly `temperature_K` (molecule centres)."""
    import h5py

    rng = np.random.default_rng(4)
    doc = {"molecule_types": {"CO": {"formal_charge_e": 0, "bonds": [{"atoms": [0, 1]}],
                                     "atoms": [{"name": "C", "element": "C", "mass_amu": 12.0},
                                               {"name": "O", "element": "O", "mass_amu": 16.0}]}},
           "components": [{"molecule_type": "CO", "count": 40}]}  # fmt: skip
    frames = []
    for _ in range(20):
        v = rng.normal(size=(40, 3))
        v -= v.mean(axis=0)
        kin = 0.5 * 28.0 * float((v**2).sum())
        frames.append(np.repeat(v * math.sqrt(0.5 * 117 * c.BOLTZMANN_KJMOL_PER_K
                                              * temperature_K / kin), 2, axis=0))  # fmt: skip
    with h5py.File(path, "w") as fh:
        fh["parameters/ucmd/system_json"] = json.dumps(doc)
        g = fh.create_group("particles/all/velocity")
        g["step"], g["time"], g["value"] = np.arange(20), np.arange(20) * 10.0, np.array(frames)


def test_cli_time_decomposition_with_the_t_com_check(tmp_path: Path, capsys) -> None:
    tables, trajs = [], []
    for k in range(3):
        f, h = tmp_path / f"thermo{k}.tsv", tmp_path / f"traj{k}.h5"
        write_thermo(f, maxwell_shear(22_000, seed=40 + k))
        _velocity_file(h, T_K + (0.9 if k == 2 else 0.1))  # the third run fails T_com
        tables.append(str(f))
        trajs += ["--trajectory", str(h)]
    argv = ["viscosity", *tables, "--temperature-K", str(T_K), "--method",
            "time-decomposition", "--segment-ps", "100", "--skip-ps", "20", "--bootstrap", "40",
            *trajs]  # fmt: skip
    assert main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs_used"] == tables[:2] and out["segments"] == 4
    assert out["excluded_runs"][0]["run"] == tables[2]
    assert out["eta_mPa_s"] == pytest.approx(ETA, rel=0.4)  # 4 segments only
    assert out["settings"]["n_boot"] == 40 and out["temperature_K"] == T_K
    # the library on the same tables gives the same numbers
    runs = []
    for f in tables[:2]:
        t, p, vol = read_tensor(f)
        runs.append(ShearRun(f, t, shear_components(p), vol))
    lib = viscosity_time_decomposition(runs, T_K, skip_ps=20.0, segment_ps=100.0,
                                       checks=passed(*tables[:2]),
                                       settings=TimeDecomposition(n_boot=40))  # fmt: skip
    assert out["eta_mPa_s"] == lib["eta_mPa_s"] and out["eta_sd_mPa_s"] == lib["eta_sd_mPa_s"]


def test_cli_asks_for_one_trajectory_per_table_or_the_opt_in(tmp_path: Path, capsys) -> None:
    f = tmp_path / "thermo.tsv"
    write_thermo(f, maxwell_shear(32_000, seed=3))
    base = ["viscosity", str(f), str(f), "--temperature-K", str(T_K), "--method",
            "time-decomposition", "--segment-ps", "100", "--bootstrap", "10"]  # fmt: skip
    with pytest.raises(SystemExit):
        main(base)
    assert "--trajectory" in capsys.readouterr().err
    assert main([*base, "--t-com-report-only"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["segments"] == 6 and "report only" in out["t_com_rule"]
    with pytest.raises(SystemExit):  # the block method takes one table
        main(["viscosity", str(f), str(f), "--temperature-K", str(T_K)])
    with pytest.raises(SystemExit):  # and no option of the time decomposition
        main(["viscosity", str(f), "--temperature-K", str(T_K), "--segment-ps", "100"])
    with pytest.raises(SystemExit):  # the time decomposition needs its segment length
        main(["viscosity", str(f), "--temperature-K", str(T_K), "--method",
              "time-decomposition", "--t-com-report-only"])  # fmt: skip
