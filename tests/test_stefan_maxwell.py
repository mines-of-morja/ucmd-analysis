"""Stefan–Maxwell mapping (stefan_maxwell.py): known answers, no trajectory needed.

The forward map (SM diffusivities -> Onsager matrix) is written independently of the inverse,
so recovering random symmetric Đ_ij is a real check of the algebra; the binary case has the
closed form L_12 = −... checked by hand below.
"""

from __future__ import annotations

import numpy as np
import pytest

from ucmd_analysis.stefan_maxwell import (
    onsager_from_stefan_maxwell,
    project_onsager,
    stefan_maxwell_from_onsager,
)

KT = 4.1e-21


@pytest.mark.parametrize("n", [2, 3, 6])
def test_roundtrip_random(n):
    rng = np.random.default_rng(n)
    d = rng.uniform(0.5e-10, 3e-10, (n, n))
    d = 0.5 * (d + d.T)
    conc = rng.uniform(0.5e27, 5e27, n)
    m = rng.uniform(7.0, 150.0, n)
    lmat = onsager_from_stefan_maxwell(d, conc, m, KT)
    assert np.allclose(lmat, lmat.T, rtol=1e-10)
    assert np.allclose(lmat @ m, 0, atol=1e-12 * np.abs(lmat).max() * m.max())
    back = stefan_maxwell_from_onsager(lmat, conc, m, KT)
    off = ~np.eye(n, dtype=bool)
    assert np.allclose(back[off], d[off], rtol=1e-8)


def test_binary_closed_form():
    """Two species: J_1 = L_11 f_1 + L_12 f_2, with f_1 c_1 + f_2 c_2 = 0 and M_1 J_1 + M_2 J_2 = 0.
    From c_1 f_1 = K_12 (u_1 − u_2) and u_1 = (M_2/(M_1 c_1)... ) one gets
    L_11 = c_1 c_2 ... ; here the check is the invariant: Đ_12 recovered equals the input."""
    d = np.array([[0.0, 1.7e-10], [1.7e-10, 0.0]])
    conc = np.array([2.0e27, 5.0e27])
    m = np.array([50.0, 90.0])
    lmat = onsager_from_stefan_maxwell(d, conc, m, KT)
    back = stefan_maxwell_from_onsager(lmat, conc, m, KT)
    assert back[0, 1] == pytest.approx(1.7e-10, rel=1e-10)
    # self-consistency of the physical meaning: with f = (c_2, −c_1)·g (Gibbs–Duhem), the
    # relative velocity u_1 − u_2 equals c_T Đ_12 g/(kT) ... c_1 f_1 = K_12 (u_1 − u_2)
    g = 1.0e10
    f = np.array([conc[1], -conc[0]]) * g
    j = lmat @ f
    u = j / conc
    k12 = KT * conc[0] * conc[1] / (conc.sum() * d[0, 1])
    assert conc[0] * f[0] == pytest.approx(k12 * (u[0] - u[1]), rel=1e-9)


def test_project_enforces_constraint_and_reports_violation():
    rng = np.random.default_rng(1)
    m = np.array([7.0, 145.0, 88.0])
    a = rng.normal(size=(3, 3))
    lmat = a @ a.T
    lp, viol = project_onsager(lmat, m)
    assert viol > 0
    assert np.allclose(lp @ m, 0, atol=1e-12 * np.abs(lp).max() * m.max())
    assert np.allclose(lp, lp.T)
    lp2, viol2 = project_onsager(lp, m)
    assert viol2 < 1e-12 and np.allclose(lp2, lp)


def test_unprojected_input_is_refused():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(3, 3))
    with pytest.raises(ValueError):
        stefan_maxwell_from_onsager(a @ a.T, np.ones(3) * 1e27, np.array([1.0, 2.0, 3.0]), KT)


def test_merged_species_keeps_the_constraint():
    """Merging solvents by the mass-weighted rule keeps Σ M L = 0 exactly (algebra only)."""
    rng = np.random.default_rng(5)
    n_s = np.array([3.0, 5.0])
    mass = np.array([88.0, 104.0])
    m_bar = float(n_s @ mass / n_s.sum())
    m = np.array([7.0, 145.0, 88.0, 104.0])
    a = rng.normal(size=(4, 4))
    lp, _ = project_onsager(a @ a.T, m)
    # merged flux J_0 = (M_3 J_3 + M_4 J_4)/M̄: rows/columns combined with weights M_i/M̄
    t = np.zeros((3, 4))
    t[0, 0] = t[1, 1] = 1.0
    t[2, 2], t[2, 3] = mass[0] / m_bar, mass[1] / m_bar
    lm = t @ lp @ t.T
    mm = np.array([7.0, 145.0, m_bar])
    assert np.allclose(lm @ mm, 0, atol=1e-12 * np.abs(lm).max() * mm.max())
