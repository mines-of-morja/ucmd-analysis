# ucmd-analysis

The trajectory analysis of **UnitcellMD**. It reads system packages and H5MD trajectories and
computes structure (RDFs, coordination, ion association), self-diffusion, and Onsager transport
coefficients, giving conductivity and transference numbers, each with an uncertainty. It does
not depend on the engine that produced the trajectory.

**Status:** the A1 core (the `a1` branch is merged) and the analyses below are on `main`;
progress is tracked in UnitcellMD's
[docs/STATUS.md](https://github.com/mines-of-morja/UnitcellMD/blob/main/docs/STATUS.md). Plan and
shared spec: [UnitcellMD](https://github.com/mines-of-morja/UnitcellMD).

| Command | What it gives |
|---|---|
| `ucmd-analyze transport TRAJ.h5 --temperature-K T [--viscosity-mPa-s η] [--nu-e-cm3-per-mol ν_e] [--tdf TDF]` | D of every species (Yeh–Hummer-corrected with η); Onsager L₊₊, L₋₋, L₊₋; κ, κ_NE, ionicity; t₊ in the COM and SOL frames and, with the salt's partial molar volume ν_e, in the VOL frame (conventions A and B, ADR 0013); κ split into self and distinct parts; with the TDF, the salt diffusion coefficient D± in the SOL frame and, with ν_e, the VOL frame (design A11) |
| `ucmd-analyze diffusion TRAJ.h5 --temperature-K T [--species A,B] [--viscosity-mPa-s η]` | D of neutral species such as pure water (block errors; Yeh–Hummer-corrected with η, cubic boxes). `transport` refuses neutral ions and points here |
| `ucmd-analyze onsager-gk TRAJ.h5 --temperature-K T --plateau-ps LO HI --max-lag-ps M` | L_ij, κ, t₊ (COM) from velocities (Green–Kubo) next to the Einstein form over the same lags: a check of the analysis, not an independent estimate. Needs H5MD velocities at a fine stride |
| `ucmd-analyze stefan-maxwell TRAJ.h5 --temperature-K T [--merge solvent=EC,EMC]` | Onsager matrix L_ij of all species (barycentric, Einstein) and the Stefan–Maxwell diffusivities Đ_ij with the frictions 1/Đ_ij (average those: Đ has a pole where a coupling changes sign). The Green–Kubo form of the whole matrix, next to the Einstein form over the same lags, is `stefan_maxwell_green_kubo()` (library). Validated on a synthetic trajectory with prescribed Đ (A8.2) and by Green–Kubo against Einstein for all species (A8.3), `tests/test_stefan_maxwell_trajectory.py` |
| `ucmd-analyze tdf TRAJ.h5 --k-max-per-nm K [--form matrix]` | thermodynamic factor (Newman) of a 1:1 salt from partial structure factors at small k, with partial molar volumes; refuses runs too short for the slowest mode. Not validated on an electrolyte: the LJ target passed, the NaCl target was cancelled (`_meta.validation`, design A1.7) |
| `ucmd-analyze rdf TRAJ.h5 --a Li:Li --b EC:O:1` | g(r), first peak, coordination number |
| `ucmd-analyze density TRAJ.h5` | density |
| `ucmd-analyze clusters TRAJ.h5` | Li⁺–PF₆⁻ cluster populations (free, pairs, triple ions, …) |
| `ucmd-analyze shell TRAJ.h5 --b EC:O:1 --b EMC:O:1 --b PF6:P` | first-shell composition of Li⁺ |
| `ucmd-analyze residence TRAJ.h5 --b EC:O:1` | intermittent and continuous residence times |
| `ucmd-analyze dielectric TRAJ.h5 --temperature-K 298.15` | static ε from the total dipole of the neutral molecules (tin-foil boundaries) |
| `ucmd-analyze hvap --liquid L.tsv --molecules N --gas G.tsv --temperature-K T` | ΔH_vap = ⟨U_gas⟩ − ⟨U_liq⟩/N + RT from two thermo tables |
| `ucmd-analyze viscosity THERMO.tsv --temperature-K T` | Green–Kubo shear viscosity from the pressure-tensor columns (spec 0.1.1), block errors and the running integral |
| `ucmd-analyze viscosity T1.tsv T2.tsv … --temperature-K T --method time-decomposition --segment-ps S --skip-ps S0 --trajectory 1.h5 --trajectory 2.h5 …` | V-1's Green–Kubo viscosity over several runs: the time-decomposition plateau rule of Zhang, Otani & Maginn 2015 with a bootstrap error, the model-free value η̄(t_cut/2), the lower-bound flag; a run whose ADR 0020 T_com check fails, or has none, is left out (`--t-com-report-only` to only report it) |
| `ucmd-analyze t-com TRAJ.h5 --temperature-K T0` | ADR 0020's check: the molecule-centre temperature from velocities, within max(2 SE, 0.5 K) of T₀ |
| `ucmd-analyze dt-half TRAJ.h5 … --timestep-fs 1 --temperature-K T0` | ΔT_half from forces and the thermostat targets T₀ − ⅔ΔT_half (on-step) and T₀ + ⅓ΔT_half (half-step); refuses Drude and constrained packages |

Every number carries a block error (`--blocks`, default 5). Contact cutoffs default to the first
minimum of g(r) and are reported. Atom groups are `MOLECULE:ELEMENT[:BONDS]`, e.g. `EC:O:1` for
the carbonyl oxygen. Output is JSON.

**Planned** (PLAN.md, track A): per-solvent frames of t₊.

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Python ≥ 3.12.

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
