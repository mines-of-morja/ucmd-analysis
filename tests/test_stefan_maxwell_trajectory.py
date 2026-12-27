"""Stefan–Maxwell validation on synthetic trajectories: A8.2 and A8.3 of UnitcellMD
`docs/design/A8-spectra-and-stefan-maxwell.md` §7 (issue ucmd-analysis#8).

The trajectory is built from a *prescribed* Đ_ij. Its Onsager matrix L is computed here by a route
independent of `stefan_maxwell.py`: the friction balance c_i f_i = Σ_j K_ij (u_i − u_j) is solved
for the velocities under the barycentric constraint Σ M_i c_i u_i = 0, for a basis of driving
forces f with Σ c_i f_i = 0 (Gibbs–Duhem), and L is read from the response J = c u (with L M = 0).
The species' collective velocities are then Ornstein–Uhlenbeck processes whose covariance is
k_B T V L/τ per Cartesian component (fluctuation–dissipation: d/dt⟨ΔR_i ΔR_j⟩ = 2 k_B T V L_ij per
component, `transport` normalisation), and every molecule moves with its species' share plus
independent noise that sums to zero within the species. Positions are the exact integral of the
velocities, so the Einstein and Green–Kubo forms see the same process.

Criteria, fixed before the first run:
- A8.2: Đ_ij and 1/Đ_ij of every pair within 3 block errors (SEM over 5 blocks) of the prescribed
  value.
- A8.3: the A1.5 criterion of `test_green_kubo_onsager.py`, for every L_ij: each form within
  3 SEM + 2 % of the exact value, and Green–Kubo − Einstein (same lags, paired by block) within
  1 % of it. For i ≠ j the 2 % and 1 % refer to the scale √(L_ii L_jj) of the exact matrix.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_green_kubo_onsager import ou_path

from ucmd_analysis import constants as c
from ucmd_analysis.fit import FitWindow
from ucmd_analysis.io import Trajectory, system_from_json
from ucmd_analysis.stefan_maxwell import stefan_maxwell, stefan_maxwell_green_kubo

T_K, BOX_NM = 300.0, 3.0
FRAMES, DT_PS, TAU_PS = 300_000, 0.02, 0.2  # 6 ns; dt/τ = 0.1 as in the A1.5 test
SELF_VAR = 0.02  # nm²/ps² per component: the molecules' own noise, zero sum per species
# Einstein window: lags 3–15 ps of a 1.2 ns block (15–75 τ: diffusive, short against the block)
WINDOW = FitWindow(0.0025, 0.0125)
PLATEAU, MAX_LAG = (1.0, 1.6), 2.0  # ps, 5–8 τ, as in the A1.5 test
KT = c.BOLTZMANN_J_PER_K * T_K

# name, mass (amu), formal charge, molecules
SPECIES_3 = [("Li", 7.0, 1, 4), ("A", 145.0, -1, 4), ("S", 90.0, 0, 8)]
D_3 = {("Li", "A"): 1.0e-10, ("Li", "S"): 2.0e-10, ("A", "S"): 3.0e-10}  # m²/s
SPECIES_4 = [("Li", 7.0, 1, 4), ("A", 145.0, -1, 4), ("S1", 88.0, 0, 6), ("S2", 104.0, 0, 6)]
D_4 = {("Li", "A"): 1.0e-10, ("Li", "S1"): 2.0e-10, ("Li", "S2"): 2.5e-10,
       ("A", "S1"): 3.0e-10, ("A", "S2"): 3.5e-10, ("S1", "S2"): 4.0e-10}  # fmt: skip


def onsager_by_friction_balance(dmat: np.ndarray, conc: np.ndarray, masses: np.ndarray,
                                kT: float) -> np.ndarray:  # fmt: skip
    """L (1/(J m s)) from Đ by solving the friction balance for each driving force (see top)."""
    n = len(conc)
    off = ~np.eye(n, dtype=bool)
    k = np.zeros((n, n))
    k[off] = kT * np.outer(conc, conc)[off] / (conc.sum() * dmat[off])
    a = np.diag(k.sum(axis=1)) - k  # (A u)_i = Σ_j K_ij (u_i − u_j)
    # plus Σ M_i c_i u_i = 0; both blocks scaled to unit norm (the rows differ by 1e12 otherwise)
    s_a = np.linalg.norm(a)
    s_m = np.linalg.norm(masses * conc)
    system = np.vstack([a / s_a, masses * conc / s_m])
    # basis of the Gibbs–Duhem plane c·f = 0, completed by M (L M = 0 by definition)
    basis = [np.eye(n)[k_] - conc[k_] / conc[-1] * np.eye(n)[-1] for k_ in range(n - 1)]
    responses = []
    for f in basis:
        rhs = np.append(conc * f / s_a, 0.0)
        u, *_ = np.linalg.lstsq(system, rhs, rcond=None)
        assert np.allclose(system @ u, rhs, rtol=0, atol=1e-10 * np.abs(rhs).max())
        responses.append(conc * u)
    b = np.column_stack([*basis, masses])
    r = np.column_stack([*responses, np.zeros(n)])
    return r @ np.linalg.inv(b)


def _dmat(species, pairs) -> np.ndarray:
    names = [s[0] for s in species]
    d = np.full((len(names), len(names)), np.nan)
    for (a, b), value in pairs.items():
        i, j = names.index(a), names.index(b)
        d[i, j] = d[j, i] = value
    return d


def _exact(species, pairs):
    counts = np.array([s[3] for s in species], dtype=float)
    masses = np.array([s[1] for s in species])
    conc = counts / (BOX_NM * c.NM_IN_M) ** 3
    return onsager_by_friction_balance(_dmat(species, pairs), conc, masses, KT), masses, counts


def synthetic(species, pairs, seed: int) -> Trajectory:
    """Single-atom molecules whose species move collectively with the Onsager matrix of `pairs`."""
    rng = np.random.default_rng(seed)
    lmat, _, counts = _exact(species, pairs)
    volume_m3 = (BOX_NM * c.NM_IN_M) ** 3
    # OU velocity covariance per component, nm²/ps²: S τ = k_B T V L (as a diffusion matrix)
    cov = KT * volume_m3 * lmat / c.NM2_PER_PS_IN_M2_PER_S / TAU_PS
    w, vec = np.linalg.eigh(0.5 * (cov + cov.T))
    amp = vec * np.sqrt(np.clip(w, 0.0, None))  # amp @ amp.T = cov (rank n − 1)
    y_v, y_x = ou_path(rng, len(species), 1.0, TAU_PS, FRAMES, DT_PS)  # unit-variance modes
    big_v = np.einsum("ij,fjd->fid", amp, y_v)  # collective velocity of each species
    big_x = np.einsum("ij,fjd->fid", amp, y_x)
    n_mol = int(counts.sum())
    e_v, e_x = ou_path(rng, n_mol, SELF_VAR, TAU_PS, FRAMES, DT_PS)
    v, x, start = np.empty_like(e_v), np.empty_like(e_x), 0
    for i, (_, _, _, n) in enumerate(species):
        sl = slice(start, start + n)
        v[:, sl] = big_v[:, i, None] / n + e_v[:, sl] - e_v[:, sl].mean(axis=1, keepdims=True)
        x[:, sl] = big_x[:, i, None] / n + e_x[:, sl] - e_x[:, sl].mean(axis=1, keepdims=True)
        start += n
    doc = {
        "molecule_types": {
            name: {"formal_charge_e": q, "bonds": [],
                   "atoms": [{"name": "X", "element": "Xe", "mass_amu": m, "charge_e": 0.75 * q}]}
            for name, m, q, _ in species
        },
        "components": [{"molecule_type": name, "count": n} for name, _, _, n in species],
    }  # fmt: skip
    t = np.arange(FRAMES) * DT_PS
    return Trajectory(system_from_json(doc), np.arange(FRAMES), t, x,
                      np.tile(np.eye(3) * BOX_NM, (FRAMES, 1, 1)), {},
                      velocities_nm_per_ps=v)  # fmt: skip


CASES = {3: (SPECIES_3, D_3, 11), 4: (SPECIES_4, D_4, 12)}


@pytest.fixture(scope="module", params=[3, 4], ids=["n3", "n4"])
def case(request):
    species, pairs, seed = CASES[request.param]
    return species, pairs, synthetic(species, pairs, seed)


def test_generator_matrix_is_an_onsager_matrix() -> None:
    """The independent route gives a symmetric L with Σ_i M_i L_ij = 0 and a positive spectrum
    on the flux plane (checks of the test's own construction)."""
    for species, pairs, _ in CASES.values():
        lmat, masses, _ = _exact(species, pairs)
        assert np.allclose(lmat, lmat.T, rtol=1e-9, atol=1e-12 * np.abs(lmat).max())
        assert np.allclose(lmat @ masses, 0.0, atol=1e-10 * np.abs(lmat).max() * masses.max())
        assert np.sort(np.linalg.eigvalsh(lmat))[1] > 0


def test_a8_2_einstein_recovers_the_prescribed_diffusivities(case) -> None:
    species, pairs, traj = case
    out = stefan_maxwell(traj, T_K, n_blocks=5, window=WINDOW)
    assert out["_meta"]["species"] == [s[0] for s in species]
    for (a, b), d in pairs.items():
        got = out[f"D_SM_{a}_{b}_m2_per_s"]
        assert abs(got["mean"] - d) < 3 * got["sem"], (a, b, got, d)
        inv = out[f"inv_D_SM_{a}_{b}_s_per_m2"]
        assert abs(inv["mean"] - 1 / d) < 3 * inv["sem"], (a, b, inv, 1 / d)


def test_a8_3_green_kubo_and_einstein_agree_for_all_species(case) -> None:
    species, pairs, traj = case
    exact, _, _ = _exact(species, pairs)
    names = [s[0] for s in species]
    out = stefan_maxwell_green_kubo(traj, T_K, plateau_ps=PLATEAU, max_lag_ps=MAX_LAG)
    assert out["_meta"]["species"] == names
    for i, a in enumerate(names):
        for j in range(i, len(names)):
            key = f"L_{a}_{names[j]}"
            scale = exact[i, j] if i == j else np.sqrt(exact[i, i] * exact[j, j])
            for form in ("green_kubo", "einstein_same_window"):
                got = out[form][key]
                assert abs(got["mean"] - exact[i, j]) < 3 * got["sem"] + 0.02 * scale, (form, key)
            assert abs(out["difference"][key]["mean"]) < 0.01 * scale, key
    # Đ from the Green–Kubo L is reported in the same convention
    for a, b in pairs:
        assert out["green_kubo"][f"D_SM_{a}_{b}_m2_per_s"]["mean"] > 0
        assert f"inv_D_SM_{a}_{b}_s_per_m2" in out["green_kubo"]


def test_the_einstein_form_uses_exactly_the_lags_of_the_green_kubo_window(case) -> None:
    """Both callers of the Green–Kubo form fit over `plateau_ps` inclusive, also when the frame
    times carry rounding as an engine stores them (ucmd-analysis#2). A window given as the exact
    lag indices, 50 … 80 of a block of 1200 frames, is the known answer."""
    _, _, long = case
    n, nb = 6000, 5
    traj = Trajectory(long.system, long.steps[:n], np.arange(n) * DT_PS * (1 + 1.2e-12),
                      long.positions_nm[:n], long.boxes_nm[:n], {},
                      velocities_nm_per_ps=long.velocities_nm_per_ps[:n])  # fmt: skip
    size = n // nb
    lags = np.arange(size) * DT_PS
    inside = np.flatnonzero((lags >= PLATEAU[0] - 1e-9) & (lags <= PLATEAU[1] + 1e-9))
    assert (inside[0], inside[-1]) == (50, 80)
    exact = FitWindow(50.5 / size, 81.5 / size)
    want = stefan_maxwell(traj, T_K, n_blocks=nb, window=exact)
    out = stefan_maxwell_green_kubo(traj, T_K, plateau_ps=PLATEAU, max_lag_ps=MAX_LAG, n_blocks=nb)
    got = out["einstein_same_window"]["L_Li_Li"]["mean"]
    assert got == pytest.approx(want["L_Li_Li"]["mean"], rel=1e-9)


def test_green_kubo_refuses_what_it_cannot_do(case) -> None:
    _, _, traj = case
    bare = Trajectory(traj.system, traj.steps, traj.times_ps, traj.positions_nm, traj.boxes_nm, {})
    with pytest.raises(ValueError, match="velocities"):
        stefan_maxwell_green_kubo(bare, T_K, plateau_ps=PLATEAU, max_lag_ps=MAX_LAG)
    with pytest.raises(ValueError, match="plateau"):
        stefan_maxwell_green_kubo(traj, T_K, plateau_ps=(1.0, 3.0), max_lag_ps=MAX_LAG)
