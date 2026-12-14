"""Cross-point step of the Gruber campaign (GRU-1, design §6.9): fits over the set of points.

Input: the per-point dicts of `point.analyze_point` with their nominal c, all at one T. Replicas
of one c are averaged (independent runs: SE = √ΣSE²/n). Output: DCW (γ fixed and free) and
mass-action fits with bootstrap bands, the Walden test, K_a^MD from the free-Li fraction
(Eq. 4) and, with a salt molar mass, ν_e from ρ(c). Points lacking an input are listed, not used.
"""

from __future__ import annotations

import numpy as np

from .gruber import (
    bootstrap,
    fit_dcw,
    fit_mass_action,
    ka_from_alpha_diss,
    nu_e_from_density,
    walden_consistency,
)

_S_PER_M_IN_MS_PER_CM = 10.0


def _value(point: dict, *path: str) -> tuple[float, float]:
    node = point
    for key in path:
        node = node[key]
    return float(node["mean"]), float(node["sem"])


def _extract(point: dict) -> dict[str, tuple[float, float]]:
    """(mean, sem) of η mPa s, ρ g/cm³, σ mS/cm and α_MD; KeyError if a step is missing."""
    sigma, sigma_sem = _value(point, "transport", "kappa_S_per_m")
    return {
        "eta": _value(point, "viscosity", "viscosity_mPa_s"),
        "rho": _value(point, "density", "density_g_cm3"),
        "sigma": (sigma * _S_PER_M_IN_MS_PER_CM, sigma_sem * _S_PER_M_IN_MS_PER_CM),
        "alpha_md": _value(point, "clusters", "free_cation_fraction"),
    }


def _combine(values: list[tuple[float, float]]) -> tuple[float, float]:
    n = len(values)
    mean = float(np.mean([v[0] for v in values]))
    sem = float(np.sqrt(np.sum([v[1] ** 2 for v in values])) / n)
    return mean, sem


def collect(points: list[tuple[float, dict]]) -> tuple[dict, list[dict]]:
    """Per nominal c the replica-averaged inputs, and the points that were skipped."""
    by_c: dict[float, list[dict]] = {}
    skipped = []
    for c, point in points:
        try:
            by_c.setdefault(float(c), []).append(_extract(point))
        except (KeyError, TypeError):
            skipped.append({"c": c, "trajectory": point.get("trajectory")})
    table = {
        c: {key: _combine([r[key] for r in reps]) for key in reps[0]} | {"replicas": len(reps)}
        for c, reps in sorted(by_c.items())
    }
    return table, skipped


def aggregate(
    points: list[tuple[float, dict]],
    *,
    salt_molar_mass_g_mol: float | None = None,
    n_boot: int = 500,
) -> dict:
    """All cross-point results as a JSON-serialisable dict; a failing fit is `{"error": ...}`."""
    table, skipped = collect(points)
    cs = np.array(list(table))
    column = {k: np.array([table[c][k][0] for c in table]) for k in ("eta", "rho", "sigma")}
    sem = {k: np.array([table[c][k][1] for c in table]) for k in ("eta", "rho", "sigma")}
    alpha = np.array([table[c]["alpha_md"][0] for c in table])
    out: dict = {
        "concentrations_mol_per_L": cs.tolist(),
        "points": {f"{c:g}": v for c, v in table.items()},
        "skipped": skipped,
    }

    def run(name: str, fn) -> None:
        try:
            out[name] = fn()
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    def fit_block(fit, bands) -> dict:
        return {"params": fit.params, "stderr": fit.stderr, "rmse_log10": fit.rmse_log10,
                "rmse_mS_cm": fit.rmse_mS_cm, "n": fit.n, "at_bound": fit.at_bound,
                "bootstrap": bands}  # fmt: skip

    eta, rho, sigma = column["eta"], column["rho"], column["sigma"]
    sems = [None, sem["eta"], sem["rho"], sem["sigma"]]

    def dcw(gamma) -> dict:
        def fn(c, e, r, s):
            return fit_dcw(c, e, r, s, gamma=gamma)

        return fit_block(fn(cs, eta, rho, sigma),
                         bootstrap(fn, [cs, eta, rho, sigma], sems, n_boot=n_boot))  # fmt: skip

    run("dcw_gamma2", lambda: dcw(2.0))
    run("dcw_gamma_free", lambda: dcw(None))

    def mass_action() -> dict:
        def fn(c, e, s):
            return fit_mass_action(c, e, s)

        return fit_block(fn(cs, eta, sigma),
                         bootstrap(fn, [cs, eta, sigma], [None, sem["eta"], sem["sigma"]],
                                   n_boot=n_boot))  # fmt: skip

    run("mass_action", mass_action)
    run("walden", lambda: walden_consistency(cs, eta, rho, sigma))
    run("ka_md_L_per_mol", lambda: dict(zip(
        (f"{c:g}" for c in cs), ka_from_alpha_diss(alpha, cs).tolist(), strict=True)))  # fmt: skip
    if salt_molar_mass_g_mol is not None:
        run("nu_e", lambda: nu_e_from_density(cs, rho, salt_molar_mass_g_mol))
    return out
