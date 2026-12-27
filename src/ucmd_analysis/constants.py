"""Physical constants for the analysis (CODATA 2018, exact SI values; ADR 0001).

The only module with numeric constants. Trajectories are in spec units (nm, ps, amu, e, K).
Transport results are reported in SI only: D in m²/s, κ in S/m, L_ij in 1/(J m s)
(`transport`, `diffusion`, `onsager_green_kubo`, `stefan_maxwell`). The Green–Kubo viscosity is
in Pa s; the `viscosity` command and `analyze_point` add it in mPa s. No result uses the cm²/s
and mS/cm factors below.
"""

from typing import Final

AVOGADRO_PER_MOL: Final = 6.02214076e23
BOLTZMANN_J_PER_K: Final = 1.380649e-23
ELEMENTARY_CHARGE_C: Final = 1.602176634e-19
VACUUM_PERMITTIVITY_F_PER_M: Final = 8.8541878128e-12  # CODATA 2018 (measured, not exact)
SPEED_OF_LIGHT_M_PER_S: Final = 299792458.0
PLANCK_CONSTANT_J_S: Final = 6.62607015e-34

NM_IN_M: Final = 1e-9
PS_IN_S: Final = 1e-12
NM2_PER_PS_IN_M2_PER_S: Final = NM_IN_M**2 / PS_IN_S  # 1 nm²/ps = 1e-6 m²/s
M2_PER_S_IN_CM2_PER_S: Final = 1e4
S_PER_M_IN_MS_PER_CM: Final = 10.0  # 1 S/m = 10 mS/cm
AMU_IN_G: Final = 1.0 / AVOGADRO_PER_MOL  # 1 amu = 1 g/mol / N_A
NM3_IN_CM3: Final = 1e-21
BAR_IN_PA: Final = 1e5
KJMOL_IN_J: Final = 1e3 / AVOGADRO_PER_MOL  # 1 kJ/mol per particle, in J
CM_IN_M: Final = 1e-2
SPEED_OF_LIGHT_CM_PER_PS: Final = SPEED_OF_LIGHT_M_PER_S / CM_IN_M * PS_IN_S  # ν̃ = f / c
BOHR_IN_NM: Final = 0.0529177210903  # CODATA 2018 bohr radius, nm (Raman model files, A10)
BOLTZMANN_KJMOL_PER_K: Final = BOLTZMANN_J_PER_K / KJMOL_IN_J
GAS_CONSTANT_KJ_PER_MOL_K: Final = BOLTZMANN_KJMOL_PER_K
# ε₀ in spec units, e² / (kJ mol⁻¹ nm): 1/(4πε₀) ≈ 138.935 kJ mol⁻¹ nm e⁻²
EPSILON0_E2_PER_KJMOL_NM: Final = (
    VACUUM_PERMITTIVITY_F_PER_M / ELEMENTARY_CHARGE_C**2 * KJMOL_IN_J * NM_IN_M
)
# Madelung-like constant of the Yeh–Hummer correction for a cubic box (dimensionless):
# D∞ = D_PBC + k_B T ξ / (6π η L). Yeh & Hummer, J. Phys. Chem. B 108, 15873 (2004).
YEH_HUMMER_XI_CUBIC: Final = 2.837297
