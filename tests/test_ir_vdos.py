"""VDOS and IR from velocities (A9 core; tests A9.1–A9.3 and the units test of the design).

Known answers: independent harmonic oscillators with analytic thermal velocities give one line
at their frequency; the VDOS area is the degrees-of-freedom count 3·n_atoms, and the IR/σ area
follows from the core's sum rule 2c∫S_J dν̃ = C_J(0) = q²⟨v²⟩. The κ check of §5 item 1: independent
Ornstein–Uhlenbeck ions give the Nernst–Einstein κ.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.cli import main as cli_main
from ucmd_analysis.ir_vdos import (
    ensemble_from_run_config,
    ir_from_velocities,
    spectra_from_h5md,
    vdos_from_velocities,
    write_tables,
)
from ucmd_analysis.spectra import autocorrelation, cosine_spectrum, harmonic_correction

DT, T, V_NM3 = 0.002, 298.15, 42.0  # ps, K, nm³
KT = c.BOLTZMANN_J_PER_K * T / c.KJMOL_IN_J  # amu·nm²/ps²


def _thermal_oscillators(nu0_cm: float, masses: np.ndarray, n: int,
                         seed: int) -> np.ndarray:  # fmt: skip
    """(n, atoms, 3) velocities: v = A cos(ω₀t + φ) per component, A²/2 = k_B T / m."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    omega = 2 * np.pi * nu0_cm * c.SPEED_OF_LIGHT_CM_PER_PS  # rad/ps
    amp = np.sqrt(2 * KT / masses)[:, None]  # (atoms, 1), same for all 3 components
    phase = rng.uniform(0, 2 * np.pi, (len(masses), 3))
    return amp[None] * np.cos(omega * t[:, None, None] + phase[None, :, :])


def _centroid(nu: np.ndarray, s: np.ndarray, lo: float, hi: float) -> float:
    w = (nu > lo) & (nu < hi)
    return float(np.sum(nu[w] * s[w]) / np.sum(s[w]))


def test_vdos_line_position_and_degrees_of_freedom():
    """A9.1: oscillators at 1000 cm⁻¹; line ±1 cm⁻¹ and ∫g dν̃ = 3·n_atoms within 2 %."""
    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0, 16.0, 35.0])
    v = _thermal_oscillators(1000.0, masses, 25000, seed=1)
    res = vdos_from_velocities(v, masses, DT, T, max_lag_ps=5.0, n_blocks=5)
    nu, g = res["wavenumber_cm"], res["vdos_per_cm"]["mean"]
    assert _centroid(nu, g, 900.0, 1100.0) == pytest.approx(1000.0, abs=1.0)
    assert np.trapezoid(g, nu) == pytest.approx(3 * len(masses), rel=0.02)
    assert res["blocks"].shape == (5, len(nu))


def test_ir_line_position_and_sigma_area():
    """A9.1 (IR part): one charged 1-D oscillator at 1700 cm⁻¹; line ±1 cm⁻¹ and the σ area
    follows 2c∫S_J dν̃ = C_J(0) = q²A²/2 within 2 %."""
    q, amp, nu0 = 0.8, 0.4, 1700.0  # e, nm/ps, cm⁻¹
    t = np.arange(25000) * DT
    omega = 2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS
    v = np.zeros((len(t), 1, 3))
    v[:, 0, 0] = amp * np.cos(omega * t + 0.7)
    res = ir_from_velocities(v, [q], DT, T, V_NM3, max_lag_ps=5.0, n_blocks=5)
    nu = res["wavenumber_cm"]
    sigma = res["classical"]["full"]["sigma_S_per_m"]["mean"]
    assert _centroid(nu, sigma, 1600.0, 1800.0) == pytest.approx(nu0, abs=1.0)
    # ∫σ dν̃ = β_SI/(6V_SI)·∫S_J^SI dν̃, with ∫S_J^SI dν̃ = C_J(0)_SI/(2c) and C_J(0) = q²A²/2
    j_si = c.ELEMENTARY_CHARGE_C * c.NM_IN_M / c.PS_IN_S
    c_j0_si = (q * amp * j_si) ** 2 / 2  # C(0) of J in (C·m/s)²
    expected = (c_j0_si / (2 * c.SPEED_OF_LIGHT_CM_PER_PS) * c.PS_IN_S
                / (6 * V_NM3 * c.NM_IN_M**3 * c.BOLTZMANN_J_PER_K * T))  # fmt: skip
    assert np.trapezoid(sigma, nu) == pytest.approx(expected, rel=0.02)


def test_ir_three_normal_modes_of_a_bent_triatomic():
    """A9.2: bent harmonic triatomic (water-like masses 16/1/1 amu, charges −0.8/+0.4/+0.4 e,
    harmonic bonds and angle); the IR lines land on the mass-weighted-Hessian normal modes
    (centroid in a ±60 cm⁻¹ window within ±2 cm⁻¹) and the relative band areas match the
    harmonic fixed-charge expectation within 10 %: for mode k the current amplitude is
    J_k = Σ_a q_a (A_k ω_k e_{k,a}/√m_a), so the area of band k is
    ∝ ⟨J_k²⟩ = |Σ_a q_a e_{k,a}/√m_a|² A_k² ω_k²/2.

    The velocities are the analytic superposition x(t) = x₀ + Σ_k A_k (e_k/√m)·cos(ω_k t + φ_k),
    v analytic, so no integrator shifts the lines (design A9 §9). The lower-frequency set
    ~600/1000/1400 cm⁻¹ is chosen so the three ±60 cm⁻¹ windows are disjoint — two inequivalent
    bond constants split the otherwise near-degenerate stretch pair. Amplitudes A_k equal in
    mass-weighted units (nm·√amu), random seeded phases.
    """
    masses = np.array([16.0, 1.0, 1.0])
    charges = np.array([-0.8, 0.4, 0.4])
    r0, theta0 = 0.1, np.radians(104.5)  # nm, rad
    half = theta0 / 2
    x0 = np.array(
        [
            [0.0, 0.0, 0.0],
            [r0 * np.cos(half), r0 * np.sin(half), 0.0],
            [r0 * np.cos(half), -r0 * np.sin(half), 0.0],
        ]
    )
    k_b1, k_b2, k_ang = 33400.0, 65400.0, 60.0  # kJ/mol/nm², kJ/mol/rad²

    def potential(x: np.ndarray) -> float:
        b1, b2 = x[1] - x[0], x[2] - x[0]
        d1, d2 = np.linalg.norm(b1), np.linalg.norm(b2)
        theta = np.arccos(np.dot(b1, b2) / (d1 * d2))
        return (0.5 * k_b1 * (d1 - r0)**2 + 0.5 * k_b2 * (d2 - r0)**2
                + 0.5 * k_ang * (theta - theta0)**2)  # fmt: skip

    def hessian_at(x_flat: np.ndarray, h: float = 1e-6) -> np.ndarray:
        """Mass-unweighted Hessian by central second differences of the analytic potential."""
        hes = np.zeros((9, 9))
        for i in range(9):
            for j in range(9):
                ei, ej = np.eye(9)[i], np.eye(9)[j]
                hes[i, j] = (potential((x_flat + h * ei + h * ej).reshape(3, 3))
                             - potential((x_flat + h * ei - h * ej).reshape(3, 3))
                             - potential((x_flat - h * ei + h * ej).reshape(3, 3))
                             + potential((x_flat - h * ei - h * ej).reshape(3, 3))
                             ) / (4 * h**2)  # fmt: skip
        return hes

    sqrt_mw = np.sqrt(np.repeat(masses, 3))
    eigenvalues, modes = np.linalg.eigh(hessian_at(x0.ravel()) / np.outer(sqrt_mw, sqrt_mw))
    eigenvalues, modes = eigenvalues[6:], modes[:, 6:]  # drop the 6 zero modes
    # eigenvalues (kJ/mol)/(nm²·amu) -> omega in rad/ps -> wavenumber in cm⁻¹
    amu_kg = c.AMU_IN_G * 1e-3
    omega = np.sqrt(eigenvalues * c.KJMOL_IN_J / (c.NM_IN_M**2 * amu_kg)) * c.PS_IN_S
    nu_hess = omega / (2 * np.pi * c.SPEED_OF_LIGHT_CM_PER_PS)
    assert np.all(np.diff(nu_hess) > 120.0)  # the ±60 cm⁻¹ windows are disjoint

    rng = np.random.default_rng(3)
    amps = np.full(3, 0.002)  # nm·√amu, equal in mass-weighted units
    phases = rng.uniform(0, 2 * np.pi, 3)
    t = np.arange(25000) * DT
    disp = modes.T.reshape(3, 3, 3) / np.sqrt(masses)[None, :, None]  # (mode, atom, xyz)
    v = np.zeros((len(t), 3, 3))
    for k in range(3):
        v += (-amps[k] * omega[k]
              * np.sin(omega[k] * t[:, None, None] + phases[k]) * disp[k][None])  # fmt: skip

    res = ir_from_velocities(v, charges, DT, T, V_NM3, max_lag_ps=5.0, n_blocks=5)
    nu = res["wavenumber_cm"]
    sigma = res["classical"]["full"]["sigma_S_per_m"]["mean"]
    dip = np.array([np.sum(charges[:, None] * modes[:, k].reshape(3, 3)
                           / np.sqrt(masses)[:, None], axis=0) for k in range(3)])  # fmt: skip
    expected = np.linalg.norm(dip, axis=1) ** 2 * amps**2 * omega**2 / 2  # ∝ ⟨J_k²⟩
    areas = np.zeros(3)
    for k in range(3):
        lo, hi = nu_hess[k] - 60.0, nu_hess[k] + 60.0
        assert _centroid(nu, sigma, lo, hi) == pytest.approx(nu_hess[k], abs=2.0)
        w = (nu > lo) & (nu < hi)
        areas[k] = np.trapezoid(sigma[w], nu[w])
    assert areas / areas.max() == pytest.approx(expected / expected.max(), rel=0.10)


def test_self_plus_cross_equals_full_per_block():
    """A9.3: the species self spectra and the cross term sum to the full spectrum, exactly."""
    rng = np.random.default_rng(7)
    v = rng.normal(0, 0.3, (6000, 6, 3))
    q = np.array([1.0, -0.5, -0.5, 0.2, 0.3, -0.5])
    species = {"cat": np.array([0]), "sol": np.array([1, 2, 3, 4]), "an": np.array([5])}
    res = ir_from_velocities(v, q, DT, T, V_NM3, species_atoms=species,
                             max_lag_ps=2.0, n_blocks=3)  # fmt: skip
    sigma = res["blocks"]["sigma_S_per_m"]
    rebuilt = sigma["cross"] + sum(sigma[name] for name in species)
    assert rebuilt == pytest.approx(sigma["full"], rel=1e-12, abs=1e-30)


def test_sigma_units_by_hand():
    """Units: σ for a known S_J, converted with constants only (no module factor reused)."""
    q, amp, nu0 = 1.0, 0.25, 500.0
    t = np.arange(12000) * DT
    omega = 2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS
    v = np.zeros((len(t), 1, 3))
    v[:, 0, 0] = amp * np.cos(omega * t)
    res = ir_from_velocities(v, [q], DT, T, V_NM3, max_lag_ps=4.0, n_blocks=2,
                             window="none", pad=1)  # fmt: skip
    # independent path: J's spectrum straight from the core
    j = (v * q).sum(axis=1)
    n_lag = round(4.0 / DT) + 1
    _, s_j = cosine_spectrum(autocorrelation(j[:6000], n_lag), DT, window="none", pad=1)
    j_si = c.ELEMENTARY_CHARGE_C * c.NM_IN_M / c.PS_IN_S  # 1 e·nm/ps in C·m/s
    expected = (s_j * j_si**2 * c.PS_IN_S
                / (6 * V_NM3 * c.NM_IN_M**3 * c.BOLTZMANN_J_PER_K * T))  # fmt: skip
    sigma = res["blocks"]["sigma_S_per_m"]["full"][0]
    assert sigma == pytest.approx(expected, rel=1e-12)
    alpha = res["blocks"]["alpha_n_per_cm"]["full"][0]
    assert alpha == pytest.approx(
        expected / (c.SPEED_OF_LIGHT_M_PER_S * c.VACUUM_PERMITTIVITY_F_PER_M) * c.CM_IN_M,
        rel=1e-12)  # fmt: skip


def test_the_zero_frequency_weight_of_the_current_is_kept():
    """UnitcellMD#82: no block mean is subtracted from J, so σ(0) keeps the weight of a slowly
    varying current. A constant J = (J0, 0, 0) has acf(k) = J0² for every lag, hence
    S_J(0) = dt·J0²·(2 n_lag − 1) (window none)."""
    j0, n_lag = 0.3, 101
    v = np.zeros((4000, 1, 3))
    v[:, 0, 0] = j0
    res = ir_from_velocities(v, [1.0], DT, T, V_NM3, max_lag_ps=(n_lag - 1) * DT, n_blocks=2,
                             window="none", pad=1)  # fmt: skip
    j_si = c.ELEMENTARY_CHARGE_C * c.NM_IN_M / c.PS_IN_S
    expected = (DT * j0**2 * (2 * n_lag - 1) * j_si**2 * c.PS_IN_S
                / (6 * V_NM3 * c.NM_IN_M**3 * c.BOLTZMANN_J_PER_K * T))  # fmt: skip
    assert res["blocks"]["sigma_S_per_m"]["full"][:, 0] == pytest.approx(expected, rel=1e-12)


def test_ir_has_one_intensity_column():
    """UnitcellMD#82, decided 2026-12-19: no separate harmonic α·n. The classical one already is the
    harmonic-corrected one (next test), and a second, identical column invites reading two."""
    rng = np.random.default_rng(11)
    v = rng.normal(0, 0.3, (6000, 4, 3))
    res = ir_from_velocities(v, [0.5, 0.5, -0.6, -0.4], DT, T, V_NM3,
                             max_lag_ps=2.0, n_blocks=2)  # fmt: skip
    assert "harmonic" not in res
    assert set(res["classical"]["full"]) == {"sigma_S_per_m", "alpha_n_per_cm"}
    assert any("harmonic-corrected" in note for note in res["notes"])


def test_ir_classical_column_is_the_harmonic_quantum_line_shape():
    """UnitcellMD#82 (author's review of A9): the quantum α·n is ω(1 − e^{−x})/(6ħcε₀V)·G_qm(ω),
    x = βħω. With the harmonic correction G_qm = x/(1 − e^{−x})·G_cl it is the classical column
    itself, so the factor (4.86 at 1000 cm⁻¹ and 298 K) must not be applied to it again."""
    assert harmonic_correction(np.array([1000.0]), T)[0] == pytest.approx(4.8647, abs=1e-3)
    rng = np.random.default_rng(12)
    v = rng.normal(0, 0.3, (6000, 3, 3))
    res = ir_from_velocities(v, [0.5, -0.2, -0.3], DT, T, V_NM3, max_lag_ps=2.0,
                             n_blocks=2)  # fmt: skip
    nu = res["wavenumber_cm"][1:]
    omega = 2 * np.pi * nu * c.SPEED_OF_LIGHT_CM_PER_PS / c.PS_IN_S  # rad/s
    hbar = c.PLANCK_CONSTANT_J_S / (2 * np.pi)
    beta = 1.0 / (c.BOLTZMANN_J_PER_K * T)
    x = beta * hbar * omega
    # α·n_cl = β ω² G_cl/(6cε₀V) → G_cl/(6cε₀V) = α·n_cl/(β ω²)
    g_cl = res["classical"]["full"]["alpha_n_per_cm"]["mean"][1:] / (beta * omega**2)
    quantum = omega * -np.expm1(-x) / hbar * harmonic_correction(nu, T) * g_cl
    classical = res["classical"]["full"]["alpha_n_per_cm"]["mean"][1:]
    assert classical == pytest.approx(quantum, rel=1e-9, abs=1e-15)


def test_refusals():
    with pytest.raises(ValueError, match="shape"):
        vdos_from_velocities(np.zeros((10, 3)), np.ones(1), DT, T, max_lag_ps=0.01)
    with pytest.raises(ValueError, match="one entry per atom"):
        ir_from_velocities(np.zeros((10, 2, 3)), np.ones(3), DT, T, V_NM3, max_lag_ps=0.01)
    with pytest.raises(ValueError, match="max lag"):
        vdos_from_velocities(np.zeros((100, 1, 3)), np.ones(1), DT, T,
                             max_lag_ps=1.0, n_blocks=5)  # fmt: skip
    with pytest.raises(ValueError, match="atom indices"):
        ir_from_velocities(np.zeros((100, 2, 3)), np.ones(2), DT, T, V_NM3,
                           species_atoms={"bad": np.array([2])}, max_lag_ps=0.01)  # fmt: skip


H5_DT, H5_BOX_NM = 0.002, 4.0  # ps, nm (volume 64 nm³)
H5_MASSES = np.array([7.0, 7.0, 35.0, 35.0, 12.0, 16.0, 12.0, 16.0])
H5_CHARGES = np.array([0.8, 0.8, -0.8, -0.8, 0.3, -0.3, 0.3, -0.3])
H5_SPECIES = {"cat": np.array([0, 1]), "an": np.array([2, 3]), "sol": np.array([4, 5, 6, 7])}


def _h5_doc() -> dict:
    li = {"name": "Li", "element": "Li", "mass_amu": 7.0, "charge_e": 0.8}
    cl = {"name": "Cl", "element": "Cl", "mass_amu": 35.0, "charge_e": -0.8}
    co = {"name": "C", "element": "C", "mass_amu": 12.0, "charge_e": 0.3}
    ox = {"name": "O", "element": "O", "mass_amu": 16.0, "charge_e": -0.3}
    return {
        "molecule_types": {
            "cat": {"formal_charge_e": 1, "atoms": [li], "bonds": []},
            "an": {"formal_charge_e": -1, "atoms": [cl], "bonds": []},
            "sol": {"formal_charge_e": 0, "atoms": [co, ox], "bonds": [{"atoms": [0, 1]}]},
        },
        "components": [
            {"molecule_type": "cat", "count": 2},
            {"molecule_type": "an", "count": 2},
            {"molecule_type": "sol", "count": 2},
        ],
    }


def _write_h5md(path: Path, velocities: np.ndarray | None, n_frames: int = 10,
                run_config: str | None = None, doc: dict | None = None,
                dt_ps: float = H5_DT) -> None:  # fmt: skip
    """Same layout as test_io_chunks._write_h5md, with the charged/neutral species above (or
    `doc`), and optionally the run configuration the engine stores (spec trajectory-h5md.md §1)."""
    import h5py

    n = velocities.shape[0] if velocities is not None else n_frames
    n_atoms = velocities.shape[1] if velocities is not None else len(H5_MASSES)
    steps = np.arange(n)
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"] = steps, steps * dt_ps
        p["value"] = np.zeros((n, n_atoms, 3))
        if velocities is not None:
            vg = fh.create_group("particles/all/velocity")
            vg["step"], vg["time"], vg["value"] = steps, steps * dt_ps, velocities
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"] = steps, steps * dt_ps
        e["value"] = np.tile(np.eye(3) * H5_BOX_NM, (n, 1, 1))
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(doc or _h5_doc())
        u.attrs["engine_version"] = "synthetic"
        if run_config is not None:
            u["run_config_toml"] = run_config


@pytest.fixture
def h5md_velocities(tmp_path: Path):
    """H5MD of harmonically oscillating ions (cat/an) and neutral diatomics (sol)."""
    v = _thermal_oscillators(1000.0, H5_MASSES, 2000, seed=5)
    path = tmp_path / "traj.h5"
    _write_h5md(path, v)
    return path, v


def test_spectra_from_h5md_matches_the_array_cores(h5md_velocities):
    """spectra_from_h5md's IR and VDOS equal ir_from_velocities/vdos_from_velocities run on
    the same arrays."""
    path, v = h5md_velocities
    kw = {"max_lag_ps": 1.0, "n_blocks": 2, "window": "none", "pad": 1}
    res = spectra_from_h5md(path, T, **kw)
    ref = ir_from_velocities(v, H5_CHARGES, H5_DT, T, H5_BOX_NM**3,
                             species_atoms=H5_SPECIES, **kw)  # fmt: skip
    for key in ("full", "cat", "an", "sol", "cross"):
        got = res["ir"]["classical"][key]["sigma_S_per_m"]["mean"]
        want = ref["classical"][key]["sigma_S_per_m"]["mean"]
        assert got == pytest.approx(want, rel=1e-12)
    vd = vdos_from_velocities(v, H5_MASSES, H5_DT, T, **kw)
    got = res["vdos"]["all"]["vdos_per_cm"]["mean"]
    assert got == pytest.approx(vd["vdos_per_cm"]["mean"], rel=1e-12)
    assert set(res["vdos"]) == {"all", "cat", "an", "sol"}


def test_chunk_size_does_not_change_results(h5md_velocities):
    path, _ = h5md_velocities
    kw = {"max_lag_ps": 1.0, "n_blocks": 2, "window": "none", "pad": 1}
    whole = spectra_from_h5md(path, T, chunk_frames=10000, **kw)
    seven = spectra_from_h5md(path, T, chunk_frames=7, **kw)
    for key in ("full", "cross"):
        a = whole["ir"]["classical"][key]["sigma_S_per_m"]["mean"]
        b = seven["ir"]["classical"][key]["sigma_S_per_m"]["mean"]
        assert a == pytest.approx(b, rel=1e-12)
    a = whole["vdos"]["all"]["vdos_per_cm"]["mean"]
    b = seven["vdos"]["all"]["vdos_per_cm"]["mean"]
    assert a == pytest.approx(b, rel=1e-12)


def test_neutral_only_drops_the_ion_current(h5md_velocities):
    path, v = h5md_velocities
    kw = {"max_lag_ps": 1.0, "n_blocks": 2, "window": "none", "pad": 1}
    res = spectra_from_h5md(path, T, neutral_only=True, **kw)
    sol = H5_SPECIES["sol"]
    ref = ir_from_velocities(v[:, sol, :], H5_CHARGES[sol], H5_DT, T, H5_BOX_NM**3,
                             species_atoms={"sol": np.arange(len(sol))}, **kw)  # fmt: skip
    got = res["ir"]["classical"]["full"]["sigma_S_per_m"]["mean"]
    assert got == pytest.approx(ref["classical"]["full"]["sigma_S_per_m"]["mean"], rel=1e-12)
    assert list(res["ir"]["classical"]) == ["full", "sol", "cross"]
    full = spectra_from_h5md(path, T, **kw)["ir"]["classical"]["full"]["sigma_S_per_m"]["mean"]
    assert not np.allclose(got, full)  # the ions do carry current


DESIGN_COLUMNS = {  # UnitcellMD docs/design/A9-vdos-ir.md §6
    "spec-ir.tsv": ["wavenumber_cm", "series", "alpha_n_classical_per_cm",
                    "alpha_n_classical_per_cm_sem", "sigma_S_per_m", "sigma_S_per_m_sem"],
    "spec-vdos.tsv": ["wavenumber_cm", "group", "vdos_per_cm", "vdos_per_cm_sem"],
}  # fmt: skip


def test_cli_spectra_writes_both_tables(h5md_velocities, tmp_path, capsys):
    path, _ = h5md_velocities
    prefix = tmp_path / "spec"
    rc = cli_main(["spectra", str(path), "--temperature-K", str(T), "--max-lag-ps", "1.0",
                   "--n-blocks", "2", "--window", "none", "--chunk-frames", "7",
                   "--out-prefix", str(prefix)])  # fmt: skip
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ir_series"] == ["full", "self:cat", "self:an", "self:sol", "cross"]
    assert summary["vdos_groups"] == ["all", "cat", "an", "sol"]
    assert len(summary["tables"]) == 2
    for stem, ycol, gcol in (("spec-ir.tsv", "alpha_n_classical_per_cm", "series"),
                             ("spec-vdos.tsv", "vdos_per_cm", "group")):  # fmt: skip
        lines = (tmp_path / stem).read_text(encoding="utf-8").splitlines()
        assert lines[0] == "# ucmd-table 1"
        plot = next(line for line in lines if line.startswith("# plot:"))
        assert f"x=wavenumber_cm y={ycol} group={gcol}" in plot
        header = next(line for line in lines if not line.startswith("#")).split("\t")
        assert {"wavenumber_cm", ycol, gcol} <= set(header)
        assert header == DESIGN_COLUMNS[stem]  # A9 §6, in this order
        assert not any("harmonic" in name for name in header)  # one IR column (UnitcellMD#82)
        body = [line for line in lines if not line.startswith("#")][1:]
        assert body and all(len(line.split("\t")) == len(header) for line in body)
    # the κ consistency check of A9 §5 is in the JSON and in the IR header (ucmd-analysis#9)
    check = summary["meta"]["kappa_check"]
    assert set(check["ratio"]) == {"mean", "sem"} and check["charges"] == "scaled"
    ir_lines = (tmp_path / "spec-ir.tsv").read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("# note: kappa check:") for line in ir_lines) == 1


def test_missing_velocities_raise_the_io_error(tmp_path: Path):
    path = tmp_path / "no_vel.h5"
    _write_h5md(path, None)
    with pytest.raises(ValueError, match="no velocities"):
        spectra_from_h5md(path, T)


def test_the_streaming_block_acf_equals_the_in_memory_one():
    """UnitcellMD#82: the chunk-wise ACF is the one of autocorrelation(x - mean) per block, for
    chunk sizes that split blocks, for one lag and for lags up to the block length."""
    from ucmd_analysis.ir_vdos import _block_pieces, _StreamingAcf

    rng = np.random.default_rng(5)
    n_blocks, size = 3, 400
    x = rng.normal(size=(n_blocks * size + 17, 7)) + 0.4  # frames past the last block are ignored
    for n_lag in (1, 2, 60, 400):
        means = np.stack([x[b * size : (b + 1) * size].mean(axis=0) for b in range(n_blocks)])
        for chunk in (1, 37, 400, 1217):
            stream = _StreamingAcf(size, n_lag, means)
            for lo in range(0, len(x), chunk):
                part = x[lo : lo + chunk]
                for b, sel in _block_pieces(lo, len(part), size, n_blocks):
                    stream.add(b, part[sel])
            for b in range(n_blocks):
                block = x[b * size : (b + 1) * size]
                want = autocorrelation(block - block.mean(axis=0), n_lag)
                assert stream.acfs()[b] == pytest.approx(want, rel=1e-9, abs=1e-9)


def test_the_streaming_acf_holds_one_tail_and_no_full_width_copy():
    """UnitcellMD#82 (VDOS memory, A9 §8 < 4 GB): the stream keeps one (n_lag − 1)-frame tail,
    reused across blocks, and adding a chunk allocates far less than a copy of the chunk."""
    import tracemalloc

    from ucmd_analysis.ir_vdos import _StreamingAcf

    rng = np.random.default_rng(6)
    n_lag, size, cols = 200, 2000, 6000  # a 96 MB chunk; the FFT batches need ~35 MB
    x = rng.normal(size=(size, cols))
    stream = _StreamingAcf(size, n_lag, np.zeros((3, cols)))
    tracemalloc.start()
    for b in range(3):
        stream.add(b, x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert stream.tail.shape == (n_lag - 1, cols)
    assert peak < 0.5 * x.nbytes, f"peak {peak / 1e6:.0f} MB for a {x.nbytes / 1e6:.0f} MB chunk"
    with pytest.raises(ValueError, match="in order"):
        stream.add(0, x[:10])


def test_vdos_keeps_the_zero_frequency_weight():
    """UnitcellMD#82 (decided 2026-12-22): no mean is subtracted from the velocities. For
    Ornstein–Uhlenbeck velocities, C(t) = 3·n·k_BT·e^{−|t|/τ}, g(ν̃ = 0) equals the core's
    spectrum of that exact ACF within 5 % (the scatter is about 1.5 %), and the area is 3·n
    within 2 %. The per-atom block mean subtracted before removed about half of g(0), the part
    that carries the self-diffusion (A9 §2)."""
    n_atoms, mass, tau, dt, n_blocks, size = 200, 12.0, 0.05, 0.01, 5, 1000  # τ, dt in ps
    rng = np.random.default_rng(21)
    a, s = np.exp(-dt / tau), np.sqrt(KT / mass)
    v = np.empty((n_blocks * size, n_atoms, 3))
    v[0] = rng.normal(0.0, s, (n_atoms, 3))
    kick = rng.normal(0.0, s * np.sqrt(1.0 - a * a), v.shape)
    for k in range(1, len(v)):
        v[k] = a * v[k - 1] + kick[k]
    res = vdos_from_velocities(v, np.full(n_atoms, mass), dt, T, max_lag_ps=5.0,
                               n_blocks=n_blocks)  # fmt: skip
    n_lag = round(5.0 / dt) + 1
    _, s_exact = cosine_spectrum(3 * n_atoms * KT * a ** np.arange(n_lag), dt)
    g_exact = 2 * c.SPEED_OF_LIGHT_CM_PER_PS * s_exact / KT
    g = res["vdos_per_cm"]["mean"]
    assert g[0] == pytest.approx(g_exact[0], rel=0.05)
    assert np.trapezoid(g, res["wavenumber_cm"]) == pytest.approx(3 * n_atoms, rel=0.02)


def test_diatomic_ir_and_vdos():
    """A9.1(b): a harmonic diatomic, m = 12/16 amu, q = ±0.3 e, ω₀ = 1000 cm⁻¹, vibrating along x
    with its centre of mass at rest: v₁ = (μ/m₁)·v_r, v₂ = −(μ/m₂)·v_r, v_r = A cos(ω₀t + φ),
    A²/2 = k_BT/μ. J = q·v_r, so one IR line at ω₀ ± 1 cm⁻¹ whose σ area follows from
    C_J(0) = q²k_BT/μ within 2 %; one VDOS line with area 1 within 2 %: the diatomic has one
    vibrational degree of freedom, not n_atoms (A9 §9, corrected 2026-12-22)."""
    m1, m2, q, nu0 = 12.0, 16.0, 0.3, 1000.0
    mu = m1 * m2 / (m1 + m2)
    t = np.arange(25000) * DT
    omega = 2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS
    v_r = np.sqrt(2 * KT / mu) * np.cos(omega * t + 1.1)
    v = np.zeros((len(t), 2, 3))
    v[:, 0, 0], v[:, 1, 0] = mu / m1 * v_r, -mu / m2 * v_r
    ir = ir_from_velocities(v, [q, -q], DT, T, V_NM3, max_lag_ps=5.0, n_blocks=5)
    nu = ir["wavenumber_cm"]
    sigma = ir["classical"]["full"]["sigma_S_per_m"]["mean"]
    assert _centroid(nu, sigma, 900.0, 1100.0) == pytest.approx(nu0, abs=1.0)
    j_si = c.ELEMENTARY_CHARGE_C * c.NM_IN_M / c.PS_IN_S
    c_j0_si = q**2 * KT / mu * j_si**2  # (C·m/s)²
    expected = (c_j0_si / (2 * c.SPEED_OF_LIGHT_CM_PER_PS) * c.PS_IN_S
                / (6 * V_NM3 * c.NM_IN_M**3 * c.BOLTZMANN_J_PER_K * T))  # fmt: skip
    assert np.trapezoid(sigma, nu) == pytest.approx(expected, rel=0.02)
    vd = vdos_from_velocities(v, np.array([m1, m2]), DT, T, max_lag_ps=5.0, n_blocks=5)
    g = vd["vdos_per_cm"]["mean"]
    assert _centroid(vd["wavenumber_cm"], g, 900.0, 1100.0) == pytest.approx(nu0, abs=1.0)
    assert np.trapezoid(g, vd["wavenumber_cm"]) == pytest.approx(1.0, rel=0.02)


def test_barycentre_kinetic_fraction_is_reported_not_subtracted(tmp_path: Path):
    """UnitcellMD#82: a drift of the whole system is not removed from the VDOS; its share of the
    kinetic energy, Σ_t |P_t|²/M over Σ_t Σ_a m_a v_a², is in `meta`, so a run where it matters
    can be seen (a share of 3/(3N) is thermal; momentum-conserving runs give 0)."""
    w = _thermal_oscillators(1000.0, H5_MASSES, 2000, seed=5) + np.array([0.05, -0.02, 0.01])
    path = tmp_path / "drift.h5"
    _write_h5md(path, w)
    kw = {"max_lag_ps": 1.0, "n_blocks": 2, "window": "none", "pad": 1}
    res = spectra_from_h5md(path, T, chunk_frames=7, **kw)
    p = (w * H5_MASSES[None, :, None]).sum(axis=1)
    want = (p**2).sum() / H5_MASSES.sum() / (H5_MASSES[None, :, None] * w**2).sum()
    assert res["meta"]["barycentre_kinetic_fraction"] == pytest.approx(want, rel=1e-10)
    ref = vdos_from_velocities(w, H5_MASSES, H5_DT, T, **kw)["vdos_per_cm"]["mean"]
    assert res["vdos"]["all"]["vdos_per_cm"]["mean"] == pytest.approx(ref, rel=1e-12)


NVT_CONFIG = '[thermostat]\nkind = "nose-hoover-chain"\ntemperature_K = 298.15\ntau_ps = 0.2\n'


def test_ensemble_from_the_run_config():
    """A9 §10 risk 4: the ensemble and the thermostat coupling go into meta and the header."""
    assert ensemble_from_run_config(None) == "not recorded in the trajectory"
    assert ensemble_from_run_config("[integrator]\ntimestep_fs = 1.0\n") == "NVE"
    assert ensemble_from_run_config(NVT_CONFIG) == "NVT (nose-hoover-chain, tau_ps = 0.2)"
    langevin = '[thermostat]\nkind = "langevin"\ntemperature_K = 300\nfriction_per_ps = 1.0\n'
    assert ensemble_from_run_config(langevin) == "NVT (langevin, friction_per_ps = 1)"
    npt = NVT_CONFIG + '[barostat]\nkind = "c-rescale"\npressure_bar = 1.0\ntau_ps = 2.0\n'
    assert ensemble_from_run_config(npt) == (
        "NPT (nose-hoover-chain, tau_ps = 0.2; barostat c-rescale, tau_ps = 2)"
    )


def test_header_states_ensemble_and_resolution(tmp_path: Path):
    """A9 §10 risks 4 and 8: meta and both table headers name the ensemble and the resolution,
    the full width of the lag window's main lobe from zero to zero: 2/(c·max_lag) for Hann,
    1/(c·max_lag) without a window. The padded point spacing is named as interpolation (risk 8)."""
    v = _thermal_oscillators(1000.0, H5_MASSES, 2000, seed=5)
    path = tmp_path / "nvt.h5"
    _write_h5md(path, v, run_config=NVT_CONFIG)
    res = spectra_from_h5md(path, T, max_lag_ps=1.0, n_blocks=2)
    assert res["meta"]["ensemble"] == "NVT (nose-hoover-chain, tau_ps = 0.2)"
    hann = 2 / (c.SPEED_OF_LIGHT_CM_PER_PS * 1.0)
    assert res["meta"]["resolution_cm"] == pytest.approx(hann, rel=1e-12)
    assert res["ir"]["settings"]["resolution_cm"] == pytest.approx(hann, rel=1e-12)
    for table in write_tables(tmp_path / "s", res):
        lines = table.read_text(encoding="utf-8").splitlines()
        assert "# note: ensemble: NVT (nose-hoover-chain, tau_ps = 0.2)" in lines
        note = next(line for line in lines if line.startswith("# note: resolution"))
        assert f"{hann:.3g} cm-1" in note and "padding interpolates" in note
    plain = spectra_from_h5md(path, T, max_lag_ps=1.0, n_blocks=2, window="none")
    assert plain["meta"]["resolution_cm"] == pytest.approx(hann / 2, rel=1e-12)
    bare = tmp_path / "bare.h5"
    _write_h5md(bare, v)
    assert spectra_from_h5md(bare, T, max_lag_ps=1.0, n_blocks=2)["meta"]["ensemble"] == (
        "not recorded in the trajectory"
    )


def test_neutral_only_and_full_agree_at_high_frequency():
    """A9.3 (A8 §7: "neutral-only and full IR agree at high ω for a neutral solvent; max deviation
    stated"). Synthetic liquid: 100 neutral diatomics (12/16 amu, ±0.3 e, internal mode at
    1000 cm⁻¹, analytic thermal velocities) and 4 + 4 monatomic ions (7/35 amu, ±0.8 e) with
    Ornstein–Uhlenbeck velocities, τ = 0.05 ps. Monatomic ions have no internal mode, so above
    500 cm⁻¹ full − neutral-only is the tail of the ionic Drude spectrum plus cross noise:
    stated as max |full − neutral-only| / (neutral-only peak), 0.19 % for this seed (0.12–0.19 %
    on three seeds). Pass (delegated choice, UnitcellMD#82, 2026-12-22): ≤ 1 % and band areas
    (900–1100 cm⁻¹) within 2 % (A9.1's area tolerance). The draft's "within 2 combined SE at every
    point" is not used: the Drude tail is a real, systematic difference, larger than the SE at
    97 % of the points. At ν̃ → 0 the ions dominate: that is the point of the test."""
    dt, n_blocks, block, n_mol, n_ion = 0.004, 5, 2500, 100, 4
    m1, m2, q, nu0, tau = 12.0, 16.0, 0.3, 1000.0, 0.05
    mu = m1 * m2 / (m1 + m2)
    rng = np.random.default_rng(0)
    t = np.arange(n_blocks * block) * dt
    omega = 2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS
    phases = rng.uniform(0, 2 * np.pi, (n_mol, 3))
    v_r = np.sqrt(2 * KT / mu) * np.cos(omega * t[:, None, None] + phases[None])
    v = np.zeros((len(t), 2 * n_mol + 2 * n_ion, 3))
    v[:, 0 : 2 * n_mol : 2], v[:, 1 : 2 * n_mol : 2] = mu / m1 * v_r, -mu / m2 * v_r
    ion_mass = np.array([7.0] * n_ion + [35.0] * n_ion)
    a, s = np.exp(-dt / tau), np.sqrt(KT / ion_mass)[:, None]
    w = np.empty((len(t), 2 * n_ion, 3))
    w[0] = rng.normal(size=(2 * n_ion, 3)) * s
    kick = rng.normal(size=w.shape) * s[None] * np.sqrt(1 - a * a)
    for k in range(1, len(t)):
        w[k] = a * w[k - 1] + kick[k]
    v[:, 2 * n_mol :] = w
    charges = np.array([q, -q] * n_mol + [0.8] * n_ion + [-0.8] * n_ion)
    mol = np.arange(2 * n_mol)
    kw = {"max_lag_ps": 5.0, "n_blocks": n_blocks}
    full = ir_from_velocities(v, charges, dt, T, V_NM3, **kw)
    neutral = ir_from_velocities(v[:, mol], charges[mol], dt, T, V_NM3, **kw)
    nu = full["wavenumber_cm"]
    f = full["classical"]["full"]["alpha_n_per_cm"]["mean"]
    g = neutral["classical"]["full"]["alpha_n_per_cm"]["mean"]
    high = nu >= 500.0
    max_dev = float(np.max(np.abs(f - g)[high]) / np.max(g[high]))
    assert max_dev <= 0.01, f"max |full − neutral-only| above 500 cm⁻¹: {max_dev:.2%} of the peak"
    band = (nu > 900.0) & (nu < 1100.0)
    assert np.trapezoid(f[band], nu[band]) == pytest.approx(np.trapezoid(g[band], nu[band]),
                                                            rel=0.02)  # fmt: skip
    assert f[0] > 100 * abs(g[0])  # the ionic Drude part separates the two at low frequency


def _salt_solution(n_mol: int, n_ion: int, frames: int, dt: float,
                   seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:  # fmt: skip
    """Velocities (frames, atoms, 3), charges, masses and the system document of n_mol neutral
    diatomics (12/16 amu, ±0.3 e, mode at 1000 cm⁻¹, analytic thermal velocities, centre of mass
    at rest; as in A9.3), then n_ion cations and n_ion anions (7/35 amu, ±0.8 e: formal ±1 scaled
    by 0.8) with independent Ornstein–Uhlenbeck velocities, τ = SALT_TAU_PS, ⟨v_x²⟩ = k_BT/m."""
    m1, m2, q, nu0 = 12.0, 16.0, 0.3, 1000.0
    mu = m1 * m2 / (m1 + m2)
    rng = np.random.default_rng(seed)
    t = np.arange(frames) * dt
    omega = 2 * np.pi * nu0 * c.SPEED_OF_LIGHT_CM_PER_PS
    phases = rng.uniform(0, 2 * np.pi, (n_mol, 3))
    v_r = np.sqrt(2 * KT / mu) * np.cos(omega * t[:, None, None] + phases[None])
    v = np.zeros((frames, 2 * n_mol + 2 * n_ion, 3))
    v[:, 0 : 2 * n_mol : 2], v[:, 1 : 2 * n_mol : 2] = mu / m1 * v_r, -mu / m2 * v_r
    ion_mass = np.array([7.0] * n_ion + [35.0] * n_ion)
    a, s = np.exp(-dt / SALT_TAU_PS), np.sqrt(KT / ion_mass)[:, None]
    w = np.empty((frames, 2 * n_ion, 3))
    w[0] = rng.normal(size=(2 * n_ion, 3)) * s
    kick = rng.normal(size=w.shape) * s[None] * np.sqrt(1 - a * a)
    for k in range(1, frames):
        w[k] = a * w[k - 1] + kick[k]
    v[:, 2 * n_mol :] = w
    charges = np.array([q, -q] * n_mol + [0.8] * n_ion + [-0.8] * n_ion)
    masses = np.array([m1, m2] * n_mol + list(ion_mass))
    atom = {"Li": ("Li", 7.0, 0.8), "F": ("F", 35.0, -0.8), "C": ("C", m1, q), "O": ("O", m2, -q)}

    def atoms(*names: str) -> list[dict]:
        return [{"name": n, "element": atom[n][0], "mass_amu": atom[n][1],
                 "charge_e": atom[n][2]} for n in names]  # fmt: skip

    doc = {
        "molecule_types": {
            "sol": {"formal_charge_e": 0, "atoms": atoms("C", "O"), "bonds": [{"atoms": [0, 1]}]},
            "cat": {"formal_charge_e": 1, "atoms": atoms("Li"), "bonds": []},
            "an": {"formal_charge_e": -1, "atoms": atoms("F"), "bonds": []},
        },
        "components": [{"molecule_type": "sol", "count": n_mol}] * (n_mol > 0)
        + [{"molecule_type": "cat", "count": n_ion}, {"molecule_type": "an", "count": n_ion}],
    }
    return v, charges, masses, doc


SALT_TAU_PS = 0.05


def test_kappa_check_of_monatomic_ions_is_one_to_rounding(tmp_path: Path):
    """A9 §5 item 1 (ucmd-analysis#9): for monatomic ions the charge current Σ q_a v_a is the
    ionic current Σ_s z_s J_s of green_kubo with the scaled charges z_s, so σ(ν̃ = 0) of 'full' and
    the Green–Kubo κ over the same blocks and the same lag window agree to rounding. Both unit
    chains are the modules' own: β·S_J/(6V) of the IR, e²·L of green_kubo."""
    dt = 0.004
    v, _, _, doc = _salt_solution(0, 4, 2500, dt, seed=1)
    path = tmp_path / "ions.h5"
    _write_h5md(path, v, doc=doc, dt_ps=dt)
    res = spectra_from_h5md(path, T, max_lag_ps=1.0, n_blocks=5)
    check = res["meta"]["kappa_check"]
    sigma0 = res["ir"]["blocks"]["sigma_S_per_m"]["full"][:, 0]
    assert check["sigma0_S_per_m"]["mean"] == pytest.approx(sigma0.mean(), rel=1e-12)
    assert check["kappa_gk_S_per_m"]["mean"] == pytest.approx(sigma0.mean(), rel=1e-10)
    assert check["ratio"]["mean"] == pytest.approx(1.0, abs=1e-10)
    assert abs(check["difference_S_per_m"]["mean"]) < 1e-10 * sigma0.mean()
    assert check["z"] == pytest.approx({"cat": 0.8, "an": -0.8})  # scaled, not formal ±1


def test_kappa_check_against_nernst_einstein(tmp_path: Path):
    """A9 §5 item 1 (ucmd-analysis#9), known answer: independent OU ions have
    C_q(t) = Σ_i q_i²·3k_BT/m_i·e^{−|t|/τ}, so the Green–Kubo κ is the Nernst–Einstein
    e²Σ_i q_i² D_i/(k_B T V), D_i = k_BT τ/m_i (A1.5 §1; test_green_kubo_onsager). The estimator
    weights the ACF with the spectrum's lag window w; its exact expectation is
    e²/(3k_B T V)·dt·C_q(0)·[½ + Σ_k w_k a^k], a = e^{−dt/τ} (Hann at 1 ps: 1.2 % below the
    Nernst–Einstein value). κ is checked against it within 3 block SEM (5.87 ± 0.55 S/m against
    5.24 S/m for this seed). With the vibrating neutral diatomics the ratio σ(0)/κ stays at 1,
    0.9994 ± 0.0007 for this seed (0.9994–1.0006 on five seeds): a molecular dipole carries no
    zero-frequency weight once the lag window is long against its correlation time (33 fs here)."""
    dt, frames, n_blocks, max_lag, n_ion = 0.004, 12500, 5, 1.0, 4
    v, charges, masses, doc = _salt_solution(20, n_ion, frames, dt, seed=2)
    path = tmp_path / "salt.h5"
    _write_h5md(path, v, doc=doc, dt_ps=dt)
    res = spectra_from_h5md(path, T, max_lag_ps=max_lag, n_blocks=n_blocks)
    check = res["meta"]["kappa_check"]

    ions = charges.size - 2 * n_ion + np.arange(2 * n_ion)
    c_q0 = 3 * KT * np.sum(charges[ions] ** 2 / masses[ions])  # e²·nm²/ps²
    n_lag = round(max_lag / dt) + 1
    k = np.arange(1, n_lag)
    hann = 0.5 * (1 + np.cos(np.pi * k / (n_lag - 1)))
    integral = dt * c_q0 * (0.5 + np.sum(hann * np.exp(-k * dt / SALT_TAU_PS)))  # e²·nm²/ps
    volume_m3 = H5_BOX_NM**3 * c.NM_IN_M**3
    pre = c.ELEMENTARY_CHARGE_C**2 / (3 * c.BOLTZMANN_J_PER_K * T * volume_m3)
    expected = pre * integral * c.NM2_PER_PS_IN_M2_PER_S
    d_m2_per_s = KT * SALT_TAU_PS / masses[ions] * c.NM2_PER_PS_IN_M2_PER_S  # D_i = k_BT τ/m_i
    nernst_einstein = (c.ELEMENTARY_CHARGE_C**2 * np.sum(charges[ions] ** 2 * d_m2_per_s)
                       / (c.BOLTZMANN_J_PER_K * T * volume_m3))  # fmt: skip
    assert expected == pytest.approx(nernst_einstein * (1 - 0.0115), rel=1e-3)

    kappa = check["kappa_gk_S_per_m"]
    assert abs(kappa["mean"] - expected) < 3 * kappa["sem"], (kappa, expected)
    assert kappa["sem"] < 0.15 * expected
    ratio = check["ratio"]
    assert ratio["mean"] == pytest.approx(1.0, abs=0.005), ratio
    assert ratio["sem"] < 0.005
    lines = write_tables(tmp_path / "s", res)[0].read_text(encoding="utf-8").splitlines()
    note = next(line for line in lines if line.startswith("# note: kappa check:"))
    assert f"{ratio['mean']:.3g}" in note


def test_kappa_check_not_applicable_without_ions_in_the_current(h5md_velocities, tmp_path):
    """With --neutral-only, 'full' holds no ions; with no charged species there is no κ. The check
    then says so in meta and in the header and gives no numbers."""
    path, _ = h5md_velocities
    kw = {"max_lag_ps": 1.0, "n_blocks": 2}
    res = spectra_from_h5md(path, T, neutral_only=True, **kw)
    check = res["meta"]["kappa_check"]
    assert "ratio" not in check and check["note"].startswith("not applicable")
    lines = write_tables(tmp_path / "n", res)[0].read_text(encoding="utf-8").splitlines()
    assert "# note: kappa check: " + check["note"] in lines

    v, _, _, doc = _salt_solution(4, 0, 1000, H5_DT, seed=3)
    doc["components"] = doc["components"][:1]
    neutral = tmp_path / "neutral.h5"
    _write_h5md(neutral, v, doc=doc)
    check = spectra_from_h5md(neutral, T, max_lag_ps=0.5, n_blocks=2)["meta"]["kappa_check"]
    assert "ratio" not in check and check["note"].startswith("not applicable")
