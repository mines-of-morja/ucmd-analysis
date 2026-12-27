"""Normal-mode Raman tensors of a model file: the reference of test A10.2 (A10 §8, §4 item 5).

Known answers:
- a diatomic with a harmonic bond has one mode, ω = √(k/μ);
- the modes of a non-linear molecule span the 3N − 6 vibrational directions: mass-weighted
  orthonormal, free of translation and of (Eckart) rotation, and they rebuild the projected
  mass-weighted Hessian;
- at the model's reference geometry, ∂α/∂Q_k = Σ_i (∂α/∂x_i) ℓ_ik (the chain rule), and the
  invariants ᾱ′, γ′², S = 45ᾱ′² + 7γ′² and ρ do not depend on the lab orientation;
- end to end (the logic of A10.2 on a synthetic trajectory): one molecule, slowly rotating,
  with mode k excited at ⟨Q_k²⟩ = k_B T/ω_k², gives band areas ᾱ′² k_B T/ω² (isotropic) and
  γ′² k_B T/(15 ω²) (VH) in `raman.band`, within the 2 % of A10.1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis import constants as c
from ucmd_analysis.raman import band, raman_spectrum
from ucmd_analysis.raman_model import load_model, mode_raman, molecule_alpha, normal_modes

BOHR = c.BOHR_IN_NM
# A non-planar four-atom "molecule" held by springs on all six pair distances (3N − 6 = 6
# independent distances, so the internal Hessian is positive definite). Synthetic numbers.
X4 = np.array([[0.0, 0.0, 0.0], [0.14, 0.0, 0.0], [-0.03, 0.13, 0.0], [0.02, 0.04, 0.12]])
M4 = np.array([12.0, 16.0, 14.0, 19.0])
K4 = np.array([3.1e5, 2.4e5, 1.9e5, 2.8e5, 1.2e5, 1.6e5])  # kJ mol⁻¹ nm⁻², pairs in PAIRS
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _spring_hessian(x: np.ndarray, pairs, k) -> np.ndarray:
    """Hessian (3N, 3N) of Σ ½ k (r_ij − r_ij⁰)² at r = r⁰: Σ k b bᵀ with b = ∂r_ij/∂x."""
    n = len(x)
    h = np.zeros((3 * n, 3 * n))
    for (i, j), kij in zip(pairs, k, strict=True):
        u = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
        b = np.zeros(3 * n)
        b[3 * i : 3 * i + 3], b[3 * j : 3 * j + 3] = -u, u
        h += kij * np.outer(b, b)
    return h


def _model(path: Path, x_nm: np.ndarray, masses: np.ndarray, rng: np.random.Generator) -> dict:
    """A model file of the tools/qm format with a random symmetric ∂α/∂x (synthetic)."""
    n = len(x_nm)
    deriv = rng.normal(size=(3 * n, 3, 3))
    deriv = 0.5 * (deriv + deriv.transpose(0, 2, 1))
    a0 = rng.normal(size=(3, 3))
    a0 = 8.0 * np.eye(3) + 0.5 * (a0 + a0.T)
    np.savez(
        path,
        format="ucmd-raman-model",
        format_version=1,
        molecule_type="X4",
        elements=np.array(["C", "O", "N", "F"][:n]),
        xyz_ref_nm=x_nm,
        masses_amu=masses,
        alpha0_au=a0,
        dalpha_dx_au=deriv,
        metadata=json.dumps({"qm_method": "synthetic"}),
    )
    return load_model(path)


def _invariants(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iso = np.trace(t, axis1=-2, axis2=-1) / 3.0
    aniso = t - iso[..., None, None] * np.eye(3)
    return iso, 1.5 * np.einsum("...ij,...ij->...", aniso, aniso)


def test_normal_modes_of_a_diatomic_are_analytic():
    x = np.array([[0.0, 0.0, 0.0], [0.03, -0.05, 0.1]])
    m = np.array([12.0, 15.999])
    k = 1.0e5  # kJ mol⁻¹ nm⁻²
    res = normal_modes(x, m, _spring_hessian(x, [(0, 1)], [k]))
    mu = m[0] * m[1] / m.sum()
    omega = np.sqrt(k / mu)  # rad/ps
    assert res["wavenumber_cm"].shape == (1,)
    assert res["wavenumber_cm"][0] == pytest.approx(
        omega / (2 * np.pi * c.SPEED_OF_LIGHT_CM_PER_PS), rel=1e-12
    )
    assert res["omega2_per_ps2"][0] == pytest.approx(k / mu, rel=1e-12)
    ell = res["modes"][0]  # (N, 3), nm per (amu^½ nm)
    assert np.sum(m[:, None] * ell**2) == pytest.approx(1.0, rel=1e-12)
    u = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0])
    assert abs(np.dot(ell[1] - ell[0], u)) == pytest.approx(1 / np.sqrt(mu), rel=1e-12)


def test_normal_modes_span_the_vibrations_and_rebuild_the_hessian():
    h = _spring_hessian(X4, PAIRS, K4)
    res = normal_modes(X4, M4, h)
    lam, ell = res["omega2_per_ps2"], res["modes"]
    assert lam.shape == (6,) and ell.shape == (6, 4, 3)
    assert np.all(np.diff(lam) >= 0) and np.all(lam > 0)
    sq = np.sqrt(np.repeat(M4, 3))
    e = ell.reshape(6, 12) * sq  # mass-weighted unit vectors
    assert e @ e.T == pytest.approx(np.eye(6), abs=1e-12)
    com = X4 - (M4 @ X4) / M4.sum()
    for mode in ell:
        assert M4 @ mode == pytest.approx(np.zeros(3), abs=1e-12)  # no translation
        assert np.sum(M4[:, None] * np.cross(com, mode), axis=0) == pytest.approx(
            np.zeros(3), abs=1e-12
        )  # Eckart: no rotation
    hmw = h / np.outer(sq, sq)
    assert np.einsum("k,ki,kj->ij", lam, e, e) == pytest.approx(hmw, rel=1e-9, abs=1e-6)


def test_normal_modes_are_covariant_under_a_rigid_motion():
    rng = np.random.default_rng(3)
    rot, shift = _rotation(rng), np.array([1.0, -2.0, 0.5])
    h = _spring_hessian(X4, PAIRS, K4)
    big = np.kron(np.eye(4), rot)
    a = normal_modes(X4, M4, h)
    b = normal_modes(X4 @ rot.T + shift, M4, big @ h @ big.T)
    assert b["wavenumber_cm"] == pytest.approx(a["wavenumber_cm"], rel=1e-10)


def test_normal_modes_refuse_bad_input():
    h = _spring_hessian(X4, PAIRS, K4)
    with pytest.raises(ValueError, match="shape"):
        normal_modes(X4, M4, h[:-1, :-1])
    with pytest.raises(ValueError, match="masses"):
        normal_modes(X4, M4[:3], h)
    bad = h.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        normal_modes(X4, M4, bad)
    with pytest.raises(ValueError, match="symmetric"):
        normal_modes(X4, M4, h + np.triu(np.full_like(h, 1.0), 1))
    saddle = _spring_hessian(X4, PAIRS, K4 * np.array([1, 1, 1, 1, 1, -1]))
    with pytest.raises(ValueError, match="not a minimum"):
        normal_modes(X4, M4, saddle)


def test_mode_raman_at_the_reference_is_the_chain_rule(tmp_path: Path):
    rng = np.random.default_rng(7)
    model = _model(tmp_path / "x4.npz", X4, M4, rng)
    h = _spring_hessian(X4, PAIRS, K4)
    res = mode_raman(model, X4, M4, h, temperature_K=300.0)
    ell = normal_modes(X4, M4, h)["modes"]
    expect = np.einsum("kab,nk->nab", model["dalpha_dx_au"], ell.reshape(6, 12)) / BOHR
    assert res["dalpha_dq_au"] == pytest.approx(expect, rel=1e-7, abs=1e-9)
    iso, g2 = _invariants(expect)
    assert res["iso_prime_au"] == pytest.approx(iso, rel=1e-7, abs=1e-9)
    assert res["gamma2_prime_au"] == pytest.approx(g2, rel=1e-7)
    assert res["depolarization_ratio"] == pytest.approx(3 * g2 / (45 * iso**2 + 4 * g2), rel=1e-7)
    a3 = (BOHR * 10.0) ** 3 / 10.0  # a₀³ nm⁻¹ → Å² (per amu^½)
    assert res["activity_A4_per_amu"] == pytest.approx((45 * iso**2 + 7 * g2) * a3**2, rel=1e-7)
    kt_over_w2 = c.BOLTZMANN_KJMOL_PER_K * 300.0 / res["omega2_per_ps2"]
    assert res["area_iso_au"] == pytest.approx(iso**2 * kt_over_w2, rel=1e-7)
    assert res["area_vh_au"] == pytest.approx(g2 * kt_over_w2 / 15, rel=1e-7)
    assert res["area_vv_au"] == pytest.approx(res["area_iso_au"] + 4 / 3 * res["area_vh_au"])


def test_mode_raman_invariants_do_not_depend_on_the_lab_orientation(tmp_path: Path):
    rng = np.random.default_rng(8)
    model = _model(tmp_path / "x4.npz", X4, M4, rng)
    h = _spring_hessian(X4, PAIRS, K4)
    rot = _rotation(rng)
    big = np.kron(np.eye(4), rot)
    a = mode_raman(model, X4, M4, h, temperature_K=300.0)
    b = mode_raman(model, X4 @ rot.T + 0.7, M4, big @ h @ big.T, temperature_K=300.0)
    for key in ("iso_prime_au", "gamma2_prime_au", "activity_A4_per_amu", "area_vh_au"):
        assert np.abs(b[key]) == pytest.approx(np.abs(a[key]), rel=1e-6), key


def test_mode_raman_without_temperature_has_no_areas(tmp_path: Path):
    model = _model(tmp_path / "x4.npz", X4, M4, np.random.default_rng(9))
    res = mode_raman(model, X4, M4, _spring_hessian(X4, PAIRS, K4))
    assert "area_iso_au" not in res and res["temperature_K"] is None
    with pytest.raises(ValueError, match="atoms"):
        mode_raman(model, X4[:3], M4[:3], _spring_hessian(X4[:3], PAIRS[:1], K4[:1]))


def test_expected_band_areas_match_the_spectrum_of_one_excited_mode(tmp_path: Path):
    """The logic of A10.2 on a synthetic trajectory: the pipeline (Kabsch → model → spectrum →
    band) reproduces the mode reference, while the molecule rotates slowly."""
    rng = np.random.default_rng(10)
    model = _model(tmp_path / "x4.npz", X4, M4, rng)
    h = _spring_hessian(X4, PAIRS, K4)
    ref = mode_raman(model, X4, M4, h, temperature_K=300.0)
    ell = normal_modes(X4, M4, h)["modes"]
    dt, n_frames, n_blocks = 0.002, 25000, 5
    t = np.arange(n_frames) * dt
    axis = np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81])
    spin = 1.0  # rad/ps: sidebands at ± 5.3 cm⁻¹, inside the band window
    kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    s, co = np.sin(spin * t)[:, None, None], np.cos(spin * t)[:, None, None]
    rot_t = np.eye(3) + s * kx + (1 - co) * (kx @ kx)  # Rodrigues, (frames, 3, 3)
    rot0 = _rotation(rng)
    com = X4 - (M4 @ X4) / M4.sum()
    kt = c.BOLTZMANN_KJMOL_PER_K * 300.0
    nu = ref["wavenumber_cm"]
    for k in range(len(nu)):
        omega = np.sqrt(ref["omega2_per_ps2"][k])
        q = np.sqrt(2 * kt) / omega * np.cos(omega * t + rng.uniform(0, 2 * np.pi))  # ⟨Q²⟩ = kT/ω²
        body = com[None] + q[:, None, None] * ell[k][None]
        x = np.einsum("tij,jk,tak->tai", rot_t, rot0, body) + np.array([2.0, 2.0, 2.0])
        alpha = molecule_alpha(x, model)
        res = raman_spectrum(alpha, dt, 300.0, max_lag_ps=5.0, n_blocks=n_blocks)
        b = band(res, nu[k] - 40.0, nu[k] + 40.0)  # only mode k moves in this run
        assert b["I_iso"]["mean"] == pytest.approx(ref["area_iso_au"][k], rel=0.02), k
        assert b["I_VH"]["mean"] == pytest.approx(ref["area_vh_au"][k], rel=0.02), k
