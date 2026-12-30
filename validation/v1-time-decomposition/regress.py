"""Regression: the library's time decomposition against a study's own published numbers.

    STUDY=2026-12-16_gruber-vc-viscosity-gk-T
    PYTHONPATH=src .venv/bin/python validation/v1-time-decomposition/regress.py \
        --runs "$UCMD_RUNS/$STUDY/runs" \
        --published "../studies/$STUDY/result/viscosity_t_com_gated.json" \
        --tag T45 --out OUT.json

The study (UnitcellMD studies/2026-12-16_gruber-vc-viscosity-gk-T, README §5) ran V-1's
`analyse_system` on three runs per temperature and published η, its bootstrap SD, the fit, t_cut,
the model-free check and every run's T_com check. This script reads the same thermo tables and
trajectories (read only) and computes:

- **A, the study's lag rule:** the curves with the study's interval (median of the row
  differences) and its window, int(0.4 · segment/dt) + 1 lags, then the library's
  `time_decomposition` and `t_com_check`. This isolates the port of the method: it should agree
  to rounding.
- **B, end to end:** `viscosity_time_decomposition` with the library's defaults: the mean
  interval of `interval_ps` (ucmd-analysis #26) and round(0.4 · segment/dt) + 1 lags.

It prints and writes one JSON with both and their differences from the published values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ucmd_analysis.temperature import t_com_check
from ucmd_analysis.viscosity import (
    ShearRun,
    read_tensor,
    running_viscosity,
    segments,
    shear_components,
    time_decomposition,
    viscosity_time_decomposition,
)

# The study's own table (its analyze.py): T0 in K, skip and segment in ps.
STUDY = {"T0": (273.15, 100.0, 450.0), "T25": (298.15, 100.0, 300.0),
         "T45": (318.15, 100.0, 300.0)}  # fmt: skip
KEYS = ("eta_mPa_s", "eta_sd_mPa_s", "t_cut_ps", "b", "segments")


def relative(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else abs(a - b)


def compare(ours: dict, pub: dict) -> dict:
    out = {k: {"ours": ours[k], "published": pub[k], "rel_diff": relative(ours[k], pub[k])}
           for k in KEYS}  # fmt: skip
    out["model_free_mPa_s"] = {"ours": ours["model_free_mPa_s"],
                               "published": pub["plateau_check_mPa_s"],
                               "rel_diff": relative(ours["model_free_mPa_s"],
                                                    pub["plateau_check_mPa_s"])}  # fmt: skip
    for k in ("c1", "c2", "tau1_ps", "tau2_ps"):
        out[f"fit_{k}"] = {"ours": ours["fit"][k], "published": pub["fit"][k],
                           "rel_diff": relative(ours["fit"][k], pub["fit"][k])}  # fmt: skip
    out["lower_bound"] = {"ours": ours["lower_bound"], "published": pub["lower_bound"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--published", type=Path, required=True)
    ap.add_argument("--tag", choices=sorted(STUDY), required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    pub = json.loads(a.published.read_text())[a.tag]
    t0, skip, seg = STUDY[a.tag]
    names = [f"{a.tag}_s{i}" for i in (1, 2, 3)]
    checks, tables = {}, {}
    for name in names:
        checks[name] = t_com_check(a.runs / name / "out" / "trajectory.h5", t0, skip)
        tables[name] = read_tensor(a.runs / name / "out" / "thermo.tsv")
    t_com = [{"run": n, "ours": {k: checks[n][k] for k in ("T_com_K", "se_K", "ok")},
              "published": {k: p[k] for k in ("T_com_K", "se_K", "ok")}}
             for n, p in zip(names, pub["T_com"], strict=True)]  # fmt: skip
    used = [n for n in names if checks[n]["ok"]]

    # A: the study's interval and lag rule, the library's method
    curves = []
    for name in used:
        t, p, vol = tables[name]
        dt_study = float(np.median(np.diff(t)))
        n_lag = int(0.4 * seg / dt_study) + 1
        lags = np.arange(n_lag) * dt_study
        for x in segments(t, shear_components(p), skip, seg):
            curves.append(running_viscosity(x, dt_study, vol, t0, n_lag))
    part_a = time_decomposition(np.array(curves), lags)

    # B: end to end with the library's defaults
    runs = [ShearRun(n, tables[n][0], shear_components(tables[n][1]), tables[n][2])
            for n in names]  # fmt: skip
    part_b = viscosity_time_decomposition(runs, t0, skip_ps=skip, segment_ps=seg, checks=checks)

    res = {
        "tag": a.tag,
        "T0_K": t0,
        "runs_used": {"ours": part_b["runs_used"], "published": pub["runs_used"]},
        "excluded": {
            "ours": [e["run"] for e in part_b["excluded_runs"]],
            "published": [e["run"] for e in pub["excluded_runs"]],
        },
        "T_com": t_com,
        "A_study_lag_rule": compare(part_a, pub),
        "B_library_defaults": compare(part_b, pub),
        "B_window": {
            "dt_ps": part_b["dt_ps"],
            "last_lag_ps": round(0.4 * seg / part_b["dt_ps"]) * part_b["dt_ps"],
        },
    }
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
