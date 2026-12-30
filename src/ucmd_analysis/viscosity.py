"""Shear viscosity by Green–Kubo from the pressure tensor (calculation plan A6, spec 0.1.1).

η = V/(k_B T) ∫₀^∞ ⟨P_ab(0) P_ab(t)⟩ dt, averaged over the five independent components of the
traceless symmetric tensor: P_xy, P_xz, P_yz, (P_xx − P_yy)/2 and (P_yy − P_zz)/2. In an
isotropic fluid each has the same correlation integral.

- **Input:** the thermo table written with `[output.thermo] pressure_tensor = true` (bar).
- **Sampling:** the table must resolve the fastest oscillation of the tensor. With flexible bonds
  that is about 10 fs, so every 1–2 steps of 1 fs.
  The rows must be evenly spaced and finite: the correlation function counts rows, not times.
  A table with a gap or a changed interval is refused with its first uneven row.
- **Integration:** the integral is evaluated up to `max_lag_ps`. The running integral η(t)
  should have a plateau there; it is returned (subsampled) so that this can be checked.
- **Errors:** η as mean ± sem over blocks, each with its own correlation function.

**Time decomposition** (`viscosity_time_decomposition`; `ucmd-analyze viscosity --method
time-decomposition`): V-1's method (docs/design/V-1-viscosity-gpu.md §7, study
2026-11-28_v1-viscosity-gk README §4), the one gruber-campaign.md §6.3 names for `viscosity`. The
behaviour is that of the study's `analyze.py`; the code is written here from its description.

1. Every run's table, after `skip_ps` counted from its first row, is cut into consecutive
   segments of `segment_ps` (a shorter rest is dropped). Per segment, the running integral
   η_s(t) of the five components up to `max_lag_fraction` of the segment, with the unbiased FFT
   estimator about the known zero mean, without centring: centring lowers every lag by about
   Var(mean) ≈ 2σ²τ/T_segment, which integrated to t_cut is several per cent of η (V-1's test).
2. The time-decomposition method of Zhang, Otani, Maginn, J. Chem. Theory Comput. 11, 3537
   (2015): η̄(t) the mean over segments, σ(t) their standard deviation; t_cut the first lag after
   `t_cut_from_ps` where σ(t) > `sigma_cut`·η̄(t), else the last lag; σ(t) ≈ A t^b fitted on
   [fit_from_ps, t_cut]; η̄(t) fitted on [fit_from_ps, t_cut] with weights t^(−b) by
   c₁(1 − e^(−t/τ₁)) + c₂(1 − e^(−t/τ₂)), c ≥ 0, τ₁ ≤ τ₂ on a log grid that ends at t_cut;
   η = c₁ + c₂. τ₂ at the window's edge means the plateau was not reached: `lower_bound`.
3. Error: the standard deviation of η over `n_boot` bootstrap resamples of the segments, with the
   same t_cut, b and weights.
4. Model-free estimate: η̄(t_cut/2) ± σ(t_cut/2)/√n_segments.
5. ADR 0020's T_com rule (#119): a run enters only if its T_com check passed
   (`temperature.t_com_check`). A run that fails it or has none is left out and listed in
   `excluded_runs`; `t_com_report_only=True` is the explicit opt-in for a study that only
   reports the check.

Fewer than `min_segments` segments give no value, only the reason. Results in mPa s. The
finite-size correction of D with this η is `ucmd-analyze diffusion --viscosity-mPa-s` (or
`transport`), Yeh & Hummer 2004.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import constants as c
from .uncertainty import blocks, mean_sem

COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")


# The thermo table gives times to 1e-6 ps, so the difference of two is off by up to 1e-6 ps.
TIME_ROUNDING_PS = 2e-6


def _check_spacing(path: Path | str, t: np.ndarray) -> None:
    """Refuse times (ps) that are not evenly spaced, and name the first gap that differs."""
    if len(t) < 2:
        raise ValueError(f"{path}: {len(t)} row(s) are no time series")
    gaps = np.diff(t)
    uneven = np.flatnonzero(~(np.abs(gaps - gaps[0]) <= TIME_ROUNDING_PS))
    if not gaps[0] > 0 or len(uneven):
        k = int(uneven[0]) if len(uneven) else 0
        raise ValueError(
            f"{path}: the rows are not evenly spaced: every {gaps[0]:g} ps at the start, but "
            f"{gaps[k]:g} ps from t = {t[k]:.6f} to {t[k + 1]:.6f} ps. Green-Kubo needs one "
            "interval: skip the rows before the change, or repeat the run"
        )


def interval_ps(t: np.ndarray) -> float:
    """Sampling interval in ps of the evenly spaced times of `read_tensor`."""
    return float((t[-1] - t[0]) / (len(t) - 1))


def read_tensor(path: Path | str, skip_ps: float = 0.0) -> tuple[np.ndarray, dict, float]:
    """(time_ps, {component: bar}, mean volume nm³) from a thermo table with evenly spaced, finite
    rows after `skip_ps`."""
    with Path(path).open() as fh:
        names = fh.readline().lstrip("# ").strip().split("\t")
    missing = [k for k in COMPONENTS if f"pressure_{k}_bar" not in names]
    if missing:
        raise ValueError(
            f"{path}: no pressure-tensor columns ({', '.join(missing)}); run with "
            "[output.thermo] pressure_tensor = true (spec 0.1.1)"
        )
    rows = np.loadtxt(path, ndmin=2)
    t = rows[:, names.index("time_ps")]
    w = t >= skip_ps
    p = {k: rows[w, names.index(f"pressure_{k}_bar")] for k in COMPONENTS}
    _check_spacing(path, t[w])
    bad = np.flatnonzero(~np.isfinite([*p.values(), rows[w, names.index("volume_nm3")]]).all(0))
    if len(bad):
        raise ValueError(
            f"{path}: the pressure tensor or the volume is not finite at t = {t[w][bad[0]]:.6f} ps"
        )
    return t[w], p, float(np.mean(rows[w, names.index("volume_nm3")]))


def shear_components(p: dict) -> np.ndarray:
    """(5, n) independent shear components of the traceless symmetric tensor, in bar."""
    return np.stack([p["xy"], p["xz"], p["yz"], 0.5 * (p["xx"] - p["yy"]),
                     0.5 * (p["yy"] - p["zz"])])  # fmt: skip


def _acf(x: np.ndarray, n_lag: int) -> np.ndarray:
    """Mean autocorrelation of the rows of x (FFT, unbiased), lags 0..n_lag−1."""
    n = x.shape[1]
    f = np.fft.rfft(x - x.mean(axis=1, keepdims=True), n=2 * n, axis=1)
    acf = np.fft.irfft(f * f.conj(), n=2 * n, axis=1)[:, :n_lag].real
    return acf.mean(axis=0) / (n - np.arange(n_lag))


def _eta(shear: np.ndarray, dt_ps: float, volume_nm3: float, temperature_K: float,
         n_lag: int) -> np.ndarray:  # fmt: skip
    """Running Green–Kubo integral η(t) in Pa·s."""
    acf = _acf(shear, n_lag) * c.BAR_IN_PA**2  # Pa²
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (acf[1:] + acf[:-1]))]) * dt_ps * c.PS_IN_S
    return volume_nm3 * c.NM_IN_M**3 / (c.BOLTZMANN_J_PER_K * temperature_K) * integral


def green_kubo(shear: np.ndarray, dt_ps: float, volume_nm3: float, temperature_K: float, *,
               n_blocks: int = 5, max_lag_ps: float = 5.0) -> dict:  # fmt: skip
    n_lag = round(max_lag_ps / dt_ps) + 1
    if shear.shape[1] // n_blocks < 4 * n_lag:
        raise ValueError(
            f"blocks of {shear.shape[1] // n_blocks} samples are too short for lags up to "
            f"{max_lag_ps} ps ({n_lag} samples); use fewer blocks or a shorter max lag"
        )
    running = _eta(shear, dt_ps, volume_nm3, temperature_K, n_lag)
    per = [_eta(shear[:, s], dt_ps, volume_nm3, temperature_K, n_lag)[-1]
           for s in blocks(shear.shape[1], n_blocks)]  # fmt: skip
    mean, sem = mean_sem(per)
    step = max(1, n_lag // 200)
    return {
        "viscosity_Pa_s": {"mean": mean, "sem": sem, "blocks": n_blocks, "values": per},
        "viscosity_whole_series_Pa_s": float(running[-1]),
        "running_lag_ps": (np.arange(n_lag)[::step] * dt_ps).round(6).tolist(),
        "running_viscosity_Pa_s": running[::step].tolist(),
        "max_lag_ps": max_lag_ps,
        "components": int(shear.shape[0]),
        "samples": int(shear.shape[1]),
        "dt_ps": dt_ps,
        "volume_nm3": volume_nm3,
        "temperature_K": temperature_K,
    }


# ---- time decomposition (V-1's method)

METHOD = ("time decomposition, Zhang, Otani, Maginn, J. Chem. Theory Comput. 11, 3537 (2015), "
          "as in V-1 (docs/design/V-1-viscosity-gpu.md §7)")  # fmt: skip


@dataclass(frozen=True)
class TimeDecomposition:
    """Settings of the time-decomposition method. The defaults are V-1's, fixed before its runs
    (study 2026-11-28_v1-viscosity-gk, README §4 and `analyze.py`)."""

    max_lag_fraction: float = 0.4  # running integral up to 40 % of a segment
    fit_from_ps: float = 0.5  # below it the running integral oscillates with the bond vibrations
    # t_cut is searched at lags > 1 ps: V-1's code (`tdm`). Its docstring says from fit_from_ps;
    # the published numbers come from the code.
    t_cut_from_ps: float = 1.0
    sigma_cut: float = 0.4  # Zhang 2015
    n_boot: int = 300
    seed: int = 20261128
    n_tau: int = 70  # log grid of τ from t_first/3 to t_cut
    n_fit_points: int = 300  # log-spaced lags that carry the fit
    min_segments: int = 3


@dataclass(frozen=True)
class ShearRun:
    """One run: its name, the times (ps) of its rows, the (5, n) shear components (bar) of
    `shear_components`, and its mean volume (nm³)."""

    name: str
    time_ps: np.ndarray
    shear_bar: np.ndarray
    volume_nm3: float


def running_viscosity(shear: np.ndarray, dt_ps: float, volume_nm3: float, temperature_K: float,
                      n_lag: int) -> np.ndarray:  # fmt: skip
    """Running Green–Kubo integral η(t) in mPa s at lags 0..n_lag−1: the mean of the rows'
    autocorrelations, unbiased (divided by n − lag), about zero (not centred), trapezoid rule."""
    n = shear.shape[1]
    f = np.fft.rfft(shear, n=2 * n, axis=1)
    acf = np.fft.irfft(f * f.conj(), n=2 * n, axis=1)[:, :n_lag].real.mean(axis=0)
    acf = acf / (n - np.arange(n_lag))
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (acf[1:] + acf[:-1]))])
    integral = integral * dt_ps * c.PS_IN_S * c.BAR_IN_PA**2
    return volume_nm3 * c.NM_IN_M**3 / (c.BOLTZMANN_J_PER_K * temperature_K) * integral * 1e3


def segments(time_ps: np.ndarray, shear: np.ndarray, skip_ps: float,
             segment_ps: float) -> list[np.ndarray]:  # fmt: skip
    """Consecutive (5, m) segments of `segment_ps` after `skip_ps` from the first row; a shorter
    rest is dropped."""
    dt = interval_ps(time_ps)
    start = int(np.searchsorted(time_ps, time_ps[0] + skip_ps))
    per = round(segment_ps / dt)
    if per < 2:
        raise ValueError(f"a segment of {segment_ps} ps holds fewer than two rows of {dt} ps")
    out = []
    while start + per <= shear.shape[1]:
        out.append(shear[:, start : start + per])
        start += per
    return out


def fit_power_law(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(A, b) of y ≈ A t^b, least squares in log–log over the positive points."""
    ok = (t > 0) & (y > 0)
    b, log_a = np.polyfit(np.log(t[ok]), np.log(y[ok]), 1)
    return float(np.exp(log_a)), float(b)


class TwoExponentialFit:
    """Weighted least squares of c₁(1 − e^(−t/τ₁)) + c₂(1 − e^(−t/τ₂)) with c ≥ 0 and τ₁ ≤ τ₂ on
    a log grid of `n_tau` times from max(t₀, 10⁻³)/3 to t_last (a longer time is not determined).

    For fixed τ the model is linear in c. Every pair of the grid is solved by least squares (the
    SVD pseudo-inverse with lstsq's cutoff; equal times give the single-term fit split in two);
    where a coefficient comes out negative, the better of the two single-term fits with c ≥ 0
    replaces it. The pair with the smallest weighted residual wins, the first one in grid order
    on a tie. The design matrices depend on t and w only, so they are inverted once and reused
    for every curve (the bootstrap)."""

    def __init__(self, t: np.ndarray, w: np.ndarray, n_tau: int = 70) -> None:
        self.w = np.asarray(w, dtype=float)
        self.sw = np.sqrt(self.w)
        self.taus = np.geomspace(max(float(t[0]), 1e-3) / 3.0, float(t[-1]), n_tau)
        self.e = 1.0 - np.exp(-np.asarray(t)[None, :] / self.taus[:, None])  # (n_tau, m)
        self.es = self.e * self.sw
        self.i, self.j = np.triu_indices(n_tau)  # τ₁ outer, τ₂ ≥ τ₁ inner
        a = np.stack([self.es[self.i], self.es[self.j]], axis=2)  # (pairs, m, 2)
        self.pinv = np.linalg.pinv(a, rcond=np.finfo(float).eps * max(len(t), 2))
        self.norm2 = np.einsum("km,km->k", self.es, self.es)

    def __call__(self, y: np.ndarray) -> dict:
        ys = y * self.sw
        coef = np.einsum("pkm,m->pk", self.pinv, ys)
        single = np.maximum(0.0, (self.es @ ys) / self.norm2)
        r_single = np.sum(self.w * (y - single[:, None] * self.e) ** 2, axis=1)
        neg = (coef < 0).any(axis=1)
        first = r_single[self.i] <= r_single[self.j]
        c1 = np.where(neg, np.where(first, single[self.i], 0.0), coef[:, 0])
        c2 = np.where(neg, np.where(first, 0.0, single[self.j]), coef[:, 1])
        model = c1[:, None] * self.e[self.i] + c2[:, None] * self.e[self.j]
        k = int(np.argmin(np.sum(self.w * (y - model) ** 2, axis=1)))
        return {"c1": float(c1[k]), "c2": float(c2[k]), "tau1_ps": float(self.taus[self.i[k]]),
                "tau2_ps": float(self.taus[self.j[k]]), "eta": float(c1[k] + c2[k])}  # fmt: skip


def time_decomposition(curves: np.ndarray, lags_ps: np.ndarray,
                       settings: TimeDecomposition | None = None) -> dict:  # fmt: skip
    """The time-decomposition method on running integrals `curves` (n_segments, n_lag), mPa s."""
    s = settings or TimeDecomposition()
    n = curves.shape[0]
    if n < 2:
        raise ValueError(f"the time decomposition needs at least two segments, got {n}")
    if not 0 < s.fit_from_ps < lags_ps[-1]:
        raise ValueError(f"fit_from_ps = {s.fit_from_ps} must lie inside (0, {lags_ps[-1]}) ps")
    mean = curves.mean(axis=0)
    sd = curves.std(axis=0, ddof=1)
    after = np.flatnonzero((lags_ps > s.t_cut_from_ps) & (sd > s.sigma_cut * np.abs(mean)))
    i_cut = int(after[0]) if after.size else len(lags_ps) - 1
    t_cut = float(lags_ps[i_cut])
    i_fit = int(np.argmax(lags_ps >= s.fit_from_ps))
    if i_cut <= i_fit + 1:
        raise ValueError(f"t_cut = {t_cut} ps leaves no fit window after {s.fit_from_ps} ps")
    idx = np.unique(np.geomspace(i_fit, i_cut, s.n_fit_points).astype(int))
    t = lags_ps[idx]
    _, b = fit_power_law(t, sd[idx])
    fit = TwoExponentialFit(t, t ** (-b), s.n_tau)
    best = fit(mean[idx])
    sub = curves[:, idx]
    rng = np.random.default_rng(s.seed)
    boot = [fit(sub[rng.integers(0, n, n)].mean(axis=0))["eta"] for _ in range(s.n_boot)]
    eta_sd = float(np.std(boot, ddof=1))
    half = int(np.searchsorted(lags_ps, t_cut / 2))
    mf, mf_sem = float(mean[half]), float(sd[half] / math.sqrt(n))
    combined = math.hypot(eta_sd, mf_sem)
    step = max(1, len(lags_ps) // 200)
    return {
        "eta_mPa_s": best["eta"],
        "eta_sd_mPa_s": eta_sd,
        "fit": best,
        "t_cut_ps": t_cut,
        "b": b,
        "segments": n,
        "lower_bound": bool(best["tau2_ps"] >= 0.999 * t_cut),
        "model_free_mPa_s": mf,
        "model_free_sem_mPa_s": mf_sem,
        "model_free_lag_ps": float(lags_ps[half]),
        "fit_minus_model_free_mPa_s": best["eta"] - mf,
        "fit_minus_model_free_in_combined_se": (best["eta"] - mf) / combined if combined else None,
        "running": {
            "lag_ps": lags_ps[::step].round(6).tolist(),
            "mean_mPa_s": mean[::step].tolist(),
            "sd_mPa_s": sd[::step].tolist(),
        },
    }


def viscosity_time_decomposition(runs: Sequence[ShearRun], temperature_K: float, *,
                                 skip_ps: float, segment_ps: float,
                                 checks: Mapping[str, dict] | None,
                                 t_com_report_only: bool = False,
                                 settings: TimeDecomposition | None = None) -> dict:  # fmt: skip
    """η of several runs (seeds) by the time decomposition, with ADR 0020's T_com rule.

    `checks` maps a run's name to its `temperature.t_com_check` result. A run whose check failed,
    or that has none, is left out (`excluded_runs`, also named on stderr) unless
    `t_com_report_only`. `temperature_K` is T₀, never the thermostat target."""
    import sys

    settings = settings or TimeDecomposition()
    if checks is None and not t_com_report_only:
        raise ValueError("give the T_com checks of the runs (ADR 0020), or t_com_report_only=True")
    checks = checks or {}
    curves, volumes, used, excluded, t_com = [], [], [], [], []
    dt = lags = None
    for r in runs:
        check = checks.get(r.name) or {"T_com_K": None, "se_K": None, "ok": False,
                                       "reason": "T_com not checked (no check given)"}  # fmt: skip
        t_com.append({"run": r.name, **check})
        if not check["ok"] and not t_com_report_only:
            excluded.append({"run": r.name, "reason": check.get("reason", "T_com check failed")})
            continue
        dt_run = interval_ps(r.time_ps)
        if dt is not None and abs(dt_run - dt) > TIME_ROUNDING_PS:
            raise ValueError(f"run {r.name}: rows every {dt_run:g} ps, the others every {dt:g} ps")
        dt = dt_run if dt is None else dt
        n_lag = round(settings.max_lag_fraction * segment_ps / dt) + 1
        lags = np.arange(n_lag) * dt
        segs = segments(r.time_ps, r.shear_bar, skip_ps, segment_ps)
        curves += [running_viscosity(x, dt, r.volume_nm3, temperature_K, n_lag) for x in segs]
        volumes.append(r.volume_nm3)
        used.append(r.name)
    if t_com_report_only:
        rule = "report only (opt-in): every run enters; T_com lists ADR 0020's check"
    else:
        rule = "a run that fails ADR 0020's T_com check, or has none, is left out (excluded_runs)"
    for e in excluded:
        print(f"viscosity: run {e['run']} left out: {e['reason']}", file=sys.stderr)
    head = {"method": METHOD, "temperature_K": temperature_K, "skip_ps": skip_ps,
            "segment_ps": segment_ps, "settings": asdict(settings), "T_com": t_com,
            "excluded_runs": excluded, "t_com_rule": rule, "runs_used": used}  # fmt: skip
    if len(curves) < settings.min_segments:
        words = {3: "three"}.get(settings.min_segments, str(settings.min_segments))
        return {**head, "missing": f"fewer than {words} segments ({len(curves)} from runs {used})"}
    out = time_decomposition(np.array(curves), lags, settings)
    extra = {"runs": len(used), "dt_ps": dt, "analysed_ps": len(curves) * segment_ps,
             "volume_nm3": float(np.mean(volumes))}  # fmt: skip
    return {**head, **out, **extra}
