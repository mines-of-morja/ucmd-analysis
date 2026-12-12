"""Conductivity models of Gruber et al. 2026 (JES 173, 120518) fitted to (c, η, ρ, σ).

GRU-1 of the Gruber campaign (docs/design/gruber-campaign.md §6.8-6.9 of UnitcellMD). MD predicts
c, η, ρ and σ at every state point, so the parameters of the paper's two models follow from the
simulated numbers. Units, as the paper's Table I is reproduced with them: σ in mS/cm, c in mol/L
(nominal), η in mPa s, ρ in g/cm³.

- DCW (Eq. 2): log10 σ = A + α log10(c/η) + γ log10 ρ, ordinary least squares in log10.
- Mass action (Eqs. 4, 5, 7): K_a = (1 − α_d)/(α_d² c), σ = Λ∞ c α_d η^(−α_W).

Only NumPy: the mass-action fit is linear in (log10 Λ∞, α_W) at a given K_a, so K_a is found by a
one-dimensional search (variable projection) and the covariance from a numerical Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Table I of the paper as printed (ledger gruber2026_table1_dcw_mass_action), full data set
GRUBER_TABLE_I = {
    "dcw": {"A": 1.285, "alpha": 0.922, "gamma": 2.0},
    "mass_action": {"alpha_W": 0.834, "Ka_L_mol": 0.040, "Lambda_inf": 27.64},
}

_LOG10_KA_BOUNDS = (-6.0, 3.0)


@dataclass(frozen=True)
class Fit:
    """Fitted parameters with standard errors from the covariance matrix, and the misfit."""

    params: dict[str, float]
    stderr: dict[str, float]
    rmse_log10: float
    rmse_mS_cm: float
    n: int
    at_bound: bool = False


def _as_arrays(*arrays) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=float).ravel() for a in arrays]
    if len({a.size for a in out}) != 1:
        raise ValueError("c, eta, rho and sigma must have the same length")
    return out


def alpha_diss(c, ka) -> np.ndarray:
    """Degree of dissociation of Eq. 5, α = (−1 + √(1 + 4 K_a c))/(2 K_a c), in a stable form."""
    kc = np.asarray(ka, dtype=float) * np.asarray(c, dtype=float)
    return 2.0 / (1.0 + np.sqrt(1.0 + 4.0 * kc))


def ka_from_alpha_diss(alpha, c) -> np.ndarray:
    """Eq. 4: K_a = (1 − α)/(α² c) in L/mol, c in mol/L. With the free-Li⁺ fraction of the
    simulation as α this is K_a^MD (design §6.8)."""
    a = np.asarray(alpha, dtype=float)
    return (1.0 - a) / (a**2 * np.asarray(c, dtype=float))


def dcw_predict(c, eta, rho, a: float, alpha: float, gamma: float = 2.0) -> np.ndarray:
    """σ (mS/cm) of Eq. 2."""
    c, eta, rho = (np.asarray(x, dtype=float) for x in (c, eta, rho))
    return 10.0 ** (a + alpha * np.log10(c / eta) + gamma * np.log10(rho))


def mass_action_predict(c, eta, ka: float, lambda_inf: float, alpha_w: float) -> np.ndarray:
    """σ (mS/cm) of Eq. 7."""
    c, eta = np.asarray(c, dtype=float), np.asarray(eta, dtype=float)
    return lambda_inf * c * alpha_diss(c, ka) * eta ** (-alpha_w)


def _misfit(sigma: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    rmse_log = float(np.sqrt(np.mean((np.log10(predicted) - np.log10(sigma)) ** 2)))
    return rmse_log, float(np.sqrt(np.mean((predicted - sigma) ** 2)))


def misfit(sigma, predicted) -> tuple[float, float]:
    """(RMSE in log10 units, RMSE in mS/cm) of a model against measured or simulated σ."""
    return _misfit(*_as_arrays(sigma, predicted))


def fit_dcw(c, eta, rho, sigma, *, gamma: float | None = 2.0) -> Fit:
    """OLS of log10 σ on log10(c/η) (and log10 ρ if `gamma` is None) with the SEs of the
    covariance matrix s²(XᵀX)⁻¹. A fixed γ moves γ log10 ρ to the left-hand side."""
    c, eta, rho, sigma = _as_arrays(c, eta, rho, sigma)
    y = np.log10(sigma)
    columns = [np.ones_like(c), np.log10(c / eta)]
    if gamma is not None:
        y = y - gamma * np.log10(rho)
    else:
        columns.append(np.log10(rho))
    x = np.stack(columns, axis=1)
    if len(y) <= x.shape[1]:
        raise ValueError(f"{len(y)} points cannot fit {x.shape[1]} parameters")
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = len(y) - x.shape[1]
    cov = resid @ resid / dof * np.linalg.inv(x.T @ x)
    names = ["A", "alpha", *([] if gamma is not None else ["gamma"])]
    params = dict(zip(names, beta.tolist(), strict=True))
    errors = dict(zip(names, np.sqrt(np.diag(cov)).tolist(), strict=True))
    g = gamma if gamma is not None else params["gamma"]
    predicted = dcw_predict(c, eta, rho, params["A"], params["alpha"], g)
    if gamma is not None:
        params["gamma"], errors["gamma"] = float(gamma), 0.0
    rmse_log, rmse_lin = _misfit(sigma, predicted)
    return Fit(params, errors, rmse_log, rmse_lin, len(y))


def _project(c, eta, log_sigma, log10_ka: float) -> tuple[np.ndarray, float]:
    """Best (log10 Λ∞, α_W) at a given K_a and the sum of squared residuals."""
    base = np.log10(c) + np.log10(alpha_diss(c, 10.0**log10_ka))
    x = np.stack([np.ones_like(c), -np.log10(eta)], axis=1)
    beta, *_ = np.linalg.lstsq(x, log_sigma - base, rcond=None)
    resid = log_sigma - base - x @ beta
    return beta, float(resid @ resid)


def fit_mass_action(c, eta, sigma, *, space: str = "linear") -> Fit:
    """Least squares for Eq. 7 over (K_a, Λ∞, α_W), one global K_a.

    `space = "linear"` minimises Σ(σ_model − σ)² in mS/cm: the paper's objective (its printed
    parameters are the minimum of this cost on SI1: K_a 0.0401, Λ∞ 27.64, α_W 0.8343, checked).
    `"log10"` minimises the log10 residuals, which weights the low-σ points as much as the high.
    K_a is searched on [1e-6, 1e3] L/mol; `at_bound` flags a minimum on that edge, where K_a is not
    determined (the data show no association)."""
    if space not in ("linear", "log10"):
        raise ValueError(f"space must be 'linear' or 'log10', not {space!r}")
    c, eta, sigma = _as_arrays(c, eta, sigma)
    if len(c) <= 3:
        raise ValueError(f"{len(c)} points cannot fit 3 parameters")
    log_sigma = np.log10(sigma)
    grid = np.linspace(*_LOG10_KA_BOUNDS, 181)
    cost = [_project(c, eta, log_sigma, g)[1] for g in grid]
    k = int(np.argmin(cost))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    for _ in range(60):  # golden section inside the best cell
        m1, m2 = lo + 0.381966 * (hi - lo), hi - 0.381966 * (hi - lo)
        if _project(c, eta, log_sigma, m1)[1] < _project(c, eta, log_sigma, m2)[1]:
            hi = m2
        else:
            lo = m1
    log10_ka = 0.5 * (lo + hi)
    (log10_lambda, alpha_w), _ = _project(c, eta, log_sigma, log10_ka)
    theta = np.array([log10_ka, log10_lambda, alpha_w])

    def residuals(t: np.ndarray) -> np.ndarray:
        predicted = mass_action_predict(c, eta, 10.0 ** t[0], 10.0 ** t[1], t[2])
        return np.log10(predicted) - log_sigma if space == "log10" else predicted - sigma

    def jacobian(t: np.ndarray) -> np.ndarray:
        jac = np.empty((len(c), 3))
        for i in range(3):
            h = 1e-6 * max(1.0, abs(t[i]))
            step = np.zeros(3)
            step[i] = h
            jac[:, i] = (residuals(t + step) - residuals(t - step)) / (2.0 * h)
        return jac

    if space == "linear":  # Levenberg–Marquardt from the log10 solution, with log10 K_a, log10 Λ∞
        lam_lm = 1e-3
        cost = float(residuals(theta) @ residuals(theta))
        for _ in range(200):
            jac, r = jacobian(theta), residuals(theta)
            normal = jac.T @ jac
            step = np.linalg.solve(normal + lam_lm * np.diag(np.diag(normal)), -jac.T @ r)
            trial = theta + step
            trial[0] = float(np.clip(trial[0], *_LOG10_KA_BOUNDS))
            new_cost = float(residuals(trial) @ residuals(trial))
            if new_cost < cost:
                done = cost - new_cost < 1e-14 * cost
                theta, cost, lam_lm = trial, new_cost, lam_lm / 3.0
                if done:
                    break
            else:
                lam_lm *= 5.0
                if lam_lm > 1e12:
                    break
        log10_ka, log10_lambda, alpha_w = theta
    jac, r = jacobian(theta), residuals(theta)
    cov = r @ r / (len(c) - 3) * np.linalg.pinv(jac.T @ jac)
    se = np.sqrt(np.diag(cov))
    ka, lam = 10.0**log10_ka, 10.0**log10_lambda
    params = {"Ka_L_mol": ka, "Lambda_inf": lam, "alpha_W": alpha_w}
    errors = {"Ka_L_mol": ka * np.log(10.0) * se[0], "Lambda_inf": lam * np.log(10.0) * se[1],
              "alpha_W": se[2]}  # fmt: skip
    rmse_log, rmse_lin = _misfit(sigma, mass_action_predict(c, eta, ka, lam, alpha_w))
    at_bound = bool(
        log10_ka <= _LOG10_KA_BOUNDS[0] + 1e-3 or log10_ka >= _LOG10_KA_BOUNDS[1] - 1e-3
    )
    return Fit(params, {k_: float(v) for k_, v in errors.items()}, rmse_log, rmse_lin, len(c),
               at_bound)  # fmt: skip


def bootstrap(fit_function, arrays, sems, *, n_boot: int = 500, seed: int = 0) -> dict:
    """Parametric bootstrap over the per-point SEs: every array is redrawn from a normal with its
    own SE (independent runs, design §6.9), `fit_function(*arrays)` refitted, and the median and
    the 16/84 % points of every parameter reported. Entries of `sems` may be None (kept fixed)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        redrawn = [a if s is None else a + rng.normal(size=a.shape) * np.asarray(s, dtype=float)
                   for a, s in zip(arrays, sems, strict=True)]  # fmt: skip
        if any(np.any(r <= 0.0) for r in redrawn):
            continue
        for name, value in fit_function(*redrawn).params.items():
            draws.setdefault(name, []).append(value)
    return {
        name: {"median": float(np.median(v)), "p16": float(np.percentile(v, 16)),
               "p84": float(np.percentile(v, 84)), "n": len(v)}
        for name, v in draws.items()
    }  # fmt: skip


def nu_e_from_density(c_mol_per_l, rho_g_cm3, molar_mass_g_mol: float) -> dict:
    """Partial molar volume of the salt from ρ(c) at fixed T, ν_e = (M_e − ρ̃)/(ρ − c ρ̃) with
    ρ̃ = dρ/dc (g/mol). For a linear ρ(c) = ρ_s + r c this is (M_e − 1000 r)/ρ_s in cm³/mol and
    does not depend on c (design A1.5 §4). The SE is propagated from the OLS covariance."""
    c, rho = _as_arrays(c_mol_per_l, rho_g_cm3)
    if len(c) < 3:
        raise ValueError("a line through ρ(c) needs at least three concentrations")
    x = np.stack([np.ones_like(c), c], axis=1)
    (rho_s, slope), *_ = np.linalg.lstsq(x, rho, rcond=None)
    resid = rho - x @ np.array([rho_s, slope])
    cov = resid @ resid / (len(c) - 2) * np.linalg.inv(x.T @ x)
    nu = (molar_mass_g_mol - 1000.0 * slope) / rho_s
    grad = np.array([-nu / rho_s, -1000.0 / rho_s])  # ∂ν/∂ρ_s, ∂ν/∂slope
    return {
        "nu_e_cm3_per_mol": float(nu),
        "nu_e_sem_cm3_per_mol": float(np.sqrt(grad @ cov @ grad)),
        "rho_solvent_g_cm3": float(rho_s),
        "rho_tilde_g_per_mol": float(1000.0 * slope),
    }


def walden_consistency(c, eta, rho, sigma, table: dict | None = None) -> dict:
    """The design's Walden test (§6.9 item 3): σ of the paper's full-data DCW at the model's own
    η and ρ against the model's σ. A pass with a wrong σ means the η–σ link is the measured one."""
    c, eta, rho, sigma = _as_arrays(c, eta, rho, sigma)
    p = table or GRUBER_TABLE_I["dcw"]
    predicted = dcw_predict(c, eta, rho, p["A"], p["alpha"], p["gamma"])
    ratio = sigma / predicted
    rmse_log, rmse_lin = _misfit(sigma, predicted)
    return {
        "ratio_sigma_md_over_dcw": ratio.tolist(),
        "mean_log10_ratio": float(np.mean(np.log10(ratio))),
        "rmse_log10": rmse_log,
        "rmse_mS_cm": rmse_lin,
    }
