"""VDOS and IR absorption from velocities (A9): array cores, chunked H5MD reading, tables.

Design: UnitcellMD docs/design/A9-vdos-ir.md §2–§8. The cores vdos_from_velocities and
ir_from_velocities operate on arrays; spectra_from_h5md reads velocities chunk-wise out of an
H5MD trajectory (io.read_h5md_chunks), and write_tables writes the ucmd-tables the GUI draws.

- **VDOS (mass-weighted):** C(k) = Σ_a m_a ⟨v_a(0)·v_a(k)⟩ is the autocorrelation of
  √m·v (the core sums over components). Reported is g(ν̃) = 2c·S(ν̃)/(k_B T) with k_B T in
  amu·nm²/ps² (1 amu·nm²/ps² = 1 kJ/mol per particle), so by the core's sum rule and
  equipartition ∫₀^∞ g dν̃ = 3·n_atoms (the classical degrees-of-freedom count).
- **IR (charge current):** the cell dipole of ions in a periodic box is ill-defined, its
  derivative is not: J(t) = Σ_a q_a v_a (e·nm/ps). With ω²⟨MM⟩(ω) = ⟨JJ⟩(ω),
  σ(ν̃) = β·S_J(ν̃)/(6V) in SI S/m and α(ν̃)·n(ν̃) = σ/(c·ε₀) in cm⁻¹ (n taken constant, so
  the reported quantity is α·n, not α). The DC conductivity lives at the low-ν̃ end of σ;
  molecular dipoles that relax slower than the max lag add to it there (κ check below).
- **Self and cross:** J = Σ_s J_s over molecule species → ⟨JJ⟩ = Σ_s⟨J_sJ_s⟩ + cross terms.
  Per-species self spectra are reported individually; the sum of all cross terms is one `cross`
  series, computed as full − Σ self per block, so full = Σ self + cross holds exactly per block.
- **No mean is subtracted**, neither from J nor from √m·v (UnitcellMD#82; for the VDOS decided
  2026-12-22). Subtracting a block mean shifts the unbiased ACF by about −S(0)/T_block at every
  lag, so S(0) loses the fraction Σ_k w_k·dt/T_block of the two-sided lag window w — one half for
  Hann with max lag = half a block, all of it with no window — whatever the correlation time.
  For J that is σ(0); for the VDOS it is g(0), which carries the self-diffusion (the per-atom
  block mean is the atom's displacement over the block divided by its length). A drift of the
  whole system is the barycentre's: J does not see it (Σ q_a = 0), and in the VDOS it is 3 of the
  3N degrees of freedom; the engine removes the total momentum at the start, and momentum-
  conserving dynamics keep it zero. spectra_from_h5md reports its share of the kinetic energy.
- **Drude packages (spec 0.2.0):** trajectories hold the cores only, with the charges q' of the
  package, so the IR is a fixed-charge IR; the Drude motion is not in it.
- **κ check (A9 §5 item 1):** spectra_from_h5md sets σ(ν̃ = 0) of 'full' against the Green–Kubo
  κ of green_kubo (ionic centre-of-mass currents `species_current`, scaled charges), on the same
  blocks and with the same lag window (`_kappa_check`). A consistency number, not a test: both
  come from the same velocities (A1.5 §1).
- **Intensities:** classical headline. The exact quantum line shape is
  α·n = ω(1 − e^{−βħω})/(6ħcε₀V)·∫⟨MM⟩_qm e^{−iωt} dt; the harmonic correction
  ⟨MM⟩_qm(ω) ≈ βħω/(1 − e^{−βħω})·⟨MM⟩_cl(ω) turns it into β ω²⟨MM⟩_cl/(6cε₀V), the classical
  expression used here. So the IR has one column, classical = harmonic-corrected; multiplying by
  the factor again would count it twice (UnitcellMD#82, decided 2026-12-19). Raman keeps two
  columns (its cross section has no ω(1 − e^{−βħω}) prefactor).
  Errors: spectra per contiguous block, mean ± sem.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import constants as c
from .green_kubo import species_current
from .io import read_h5md_chunks
from .spectra import autocorrelation, cosine_spectrum, taper
from .uncertainty import blocks, mean_sem


def _check_velocities(v_nm_per_ps: np.ndarray, per_atom: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(v_nm_per_ps, dtype=float)
    if v.ndim != 3 or v.shape[2] != 3:
        raise ValueError(f"velocities must have shape (frames, atoms, 3), got {v.shape}")
    if np.asarray(per_atom).shape != (v.shape[1],):
        raise ValueError(f"{name} must have shape ({v.shape[1]},), one entry per atom")
    return v


def _lag_and_block(n_frames: int, dt_ps: float, max_lag_ps: float,
                   n_blocks: int) -> tuple[int, int]:  # fmt: skip
    n_lag = round(max_lag_ps / dt_ps) + 1
    size = n_frames // n_blocks
    if size < n_lag:
        raise ValueError(
            f"blocks of {size} frames are shorter than the max lag of {n_lag} frames "
            f"({max_lag_ps} ps); use fewer blocks or a shorter max lag"
        )
    return n_lag, size


def _summary(values: np.ndarray, n_blocks: int) -> dict:
    sem = (
        values.std(axis=0, ddof=1) / np.sqrt(n_blocks)
        if n_blocks > 1
        else np.full(values.shape[1], np.nan)
    )
    return {"mean": values.mean(axis=0), "sem": sem}


def resolution_cm(max_lag_ps: float, window: str) -> float:
    """Full width (cm⁻¹) of the main lobe of the two-sided lag window, zero to zero: the window
    of length 2L has its first zeros at ±1/L (Hann) or ±1/(2L) (none), so 2/(c·L) or 1/(c·L).
    It sets the resolution; the padded point spacing does not (A9 §4)."""
    lobes = {"hann": 2.0, "none": 1.0}
    if window not in lobes:
        raise ValueError(f"window {window!r}: use one of {tuple(lobes)}")
    return lobes[window] / (c.SPEED_OF_LIGHT_CM_PER_PS * max_lag_ps)


def ensemble_from_run_config(text: str | None) -> str:
    """The ensemble of a run from its resolved run configuration (spec run-config.md): NVE
    without a [thermostat], NVT with one, NPT (NPH) with a [barostat]; with the kinds and the
    coupling keys, which set how much a thermostat broadens bands (A9 §10 risk 4)."""
    if text is None:
        return "not recorded in the trajectory"
    import tomllib

    config = tomllib.loads(text)

    def coupling(table: dict) -> str:
        keys = [f"{k} = {table[k]:g}" for k in ("tau_ps", "friction_per_ps") if k in table]
        return ", ".join([str(table.get("kind", "unknown")), *keys])

    thermostat, barostat = config.get("thermostat"), config.get("barostat")
    parts = [coupling(thermostat)] if thermostat else []
    if barostat:
        parts.append("barostat " + coupling(barostat))
    name = ("NPT" if thermostat else "NPH") if barostat else ("NVT" if thermostat else "NVE")
    return f"{name} ({'; '.join(parts)})" if parts else name


def vdos_from_velocities(v_nm_per_ps: np.ndarray, masses_amu: np.ndarray, dt_ps: float,
                         temperature_K: float, *, max_lag_ps: float, n_blocks: int = 5,
                         window: str = "hann", pad: int = 4) -> dict:  # fmt: skip
    """Mass-weighted VDOS g(ν̃) of velocities sampled every dt_ps, block mean ± sem.

    Normalized so that ∫₀^∞ g dν̃ = 3·n_atoms (equipartition and the core's sum rule).
    """
    v = _check_velocities(v_nm_per_ps, masses_amu, "masses_amu")
    m = np.asarray(masses_amu, dtype=float)
    return _vdos_from_weighted(v * np.sqrt(m)[None, :, None], dt_ps, temperature_K,
                               max_lag_ps=max_lag_ps, n_blocks=n_blocks, window=window,
                               pad=pad)  # fmt: skip


def _vdos_from_weighted(weighted: np.ndarray, dt_ps: float, temperature_K: float, *,
                        max_lag_ps: float, n_blocks: int, window: str,
                        pad: int) -> dict:  # fmt: skip
    """vdos_from_velocities of an already mass-weighted series (frames, atoms, 3)."""
    n_lag, size = _lag_and_block(weighted.shape[0], dt_ps, max_lag_ps, n_blocks)
    acfs = np.stack([autocorrelation(weighted[s], n_lag)
                     for s in blocks(weighted.shape[0], n_blocks)])  # fmt: skip
    return _vdos_from_acfs(acfs, size, weighted.shape[1], dt_ps, temperature_K,
                           window=window, pad=pad)  # fmt: skip


class _StreamingAcf:
    """Unbiased ACF of a series minus a given per-block mean, per block, from consecutive chunks.

    Equals `autocorrelation(x - mean, n_lag)` of every block (`means`, (blocks, columns); the VDOS
    passes zeros, UnitcellMD#82). Only the last n_lag − 1 frames of the running block are kept,
    in one array that is reused from block to block: the cross terms of a chunk with its past are
    one FFT cross-correlation, summed over the columns in the frequency domain. Everything else
    is built per batch of COLUMNS columns, so a chunk is never copied at full width (proposed
    patch for UnitcellMD#82: the note's < 4 GB).
    """

    COLUMNS = 256  # columns per FFT batch: bounds the complex work arrays

    def __init__(self, size: int, n_lag: int, means: np.ndarray) -> None:
        self.size, self.n_lag, self.means = size, n_lag, means
        self.sums = np.zeros((len(means), n_lag))
        self.tail = np.zeros((n_lag - 1, means.shape[1]))  # last n_lag − 1 frames, mean-free
        self.block = -1  # the block the tail belongs to

    def add(self, block: int, x: np.ndarray) -> None:
        """The next frames (frames, columns) of `block`; blocks come in order."""
        if block < self.block:
            raise ValueError(f"block {block} after block {self.block}: blocks come in order")
        if block != self.block:  # a new block starts with no past
            self.tail[:] = 0.0
            self.block = block
        keep = self.n_lag - 1
        x = np.asarray(x, dtype=float)
        n = len(x)
        n_fft = 1 << (keep + n + self.n_lag - 1).bit_length()
        acc = 0.0
        for lo in range(0, x.shape[1], self.COLUMNS):
            cols = slice(lo, lo + self.COLUMNS)
            ext = np.concatenate([self.tail[:, cols], x[:, cols] - self.means[block, cols]])
            new = np.zeros_like(ext)
            new[keep:] = ext[keep:]
            f_ext = np.fft.rfft(ext, n=n_fft, axis=0)
            f_new = np.fft.rfft(new, n=n_fft, axis=0)
            acc = acc + (f_ext.conj() * f_new).sum(axis=1)
            if keep:
                self.tail[:, cols] = ext[n:]  # batches are disjoint columns: safe in place
        self.sums[block] += np.fft.irfft(acc, n=n_fft)[: self.n_lag]

    def acfs(self) -> np.ndarray:
        return self.sums / (self.size - np.arange(self.n_lag))


def _vdos_from_acfs(acfs: np.ndarray, size: int, n_atoms: int, dt_ps: float,
                    temperature_K: float, *, window: str, pad: int) -> dict:  # fmt: skip
    """VDOS dict from the per-block ACFs C(k) = Σ_a m_a ⟨v_a(0)·v_a(k)⟩, shape (blocks, lags)."""
    n_blocks, n_lag = acfs.shape
    per = []
    for acf in acfs:
        nu, spectrum = cosine_spectrum(acf, dt_ps, window=window, pad=pad)
        per.append(spectrum)
    kt = c.BOLTZMANN_J_PER_K * temperature_K / c.KJMOL_IN_J  # amu·nm²/ps²
    g = 2.0 * c.SPEED_OF_LIGHT_CM_PER_PS * np.stack(per) / kt

    return {
        "wavenumber_cm": nu,
        "vdos_per_cm": _summary(g, n_blocks),
        "blocks": g,
        "settings": {
            "dt_ps": dt_ps,
            "max_lag_ps": (n_lag - 1) * dt_ps,
            "resolution_cm": resolution_cm((n_lag - 1) * dt_ps, window),
            "n_blocks": n_blocks,
            "block_ps": size * dt_ps,
            "window": window,
            "pad": pad,
            "temperature_K": temperature_K,
            "n_atoms": n_atoms,
        },
        "notes": [
            "g(ν̃) = 2c·S(ν̃)/(k_B T) of C(t) = Σ_a m_a⟨v_a(0)·v_a(t)⟩; ∫g dν̃ = 3·n_atoms",
            "no mean velocity subtracted: g(0) keeps the self-diffusion (UnitcellMD#82)",
        ],
    }


def ir_from_velocities(v_nm_per_ps: np.ndarray, charges_e: np.ndarray, dt_ps: float,
                       temperature_K: float, volume_nm3: float, *,
                       species_atoms: dict[str, np.ndarray] | None = None,
                       max_lag_ps: float, n_blocks: int = 5, window: str = "hann",
                       pad: int = 4) -> dict:  # fmt: skip
    """IR spectrum σ(ν̃) [S/m] and α·n(ν̃) [cm⁻¹] from the charge current J = Σ q_a v_a.

    `species_atoms` maps a species name to its atom indices; each species gets a self
    spectrum from J_s, and `cross` = full − Σ self (exactly, per block).
    """
    v = _check_velocities(v_nm_per_ps, charges_e, "charges_e")
    q = np.asarray(charges_e, dtype=float)
    species_atoms = species_atoms or {}
    for name, idx in species_atoms.items():
        idx = np.asarray(idx, dtype=int)
        if idx.ndim != 1 or (len(idx) and (idx.min() < 0 or idx.max() >= v.shape[1])):
            raise ValueError(f"species {name!r}: atom indices must lie in 0..{v.shape[1] - 1}")

    j_full = (v * q[None, :, None]).sum(axis=1)
    j_species = {name: (v[:, idx, :] * q[idx][None, :, None]).sum(axis=1)
                 for name, idx in species_atoms.items()}  # fmt: skip
    return _ir_from_currents(j_full, j_species, dt_ps, temperature_K, volume_nm3,
                             max_lag_ps=max_lag_ps, n_blocks=n_blocks, window=window,
                             pad=pad)  # fmt: skip


def _ir_from_currents(j_full: np.ndarray, j_species: dict[str, np.ndarray], dt_ps: float,
                      temperature_K: float, volume_nm3: float, *, max_lag_ps: float,
                      n_blocks: int, window: str, pad: int) -> dict:  # fmt: skip
    """ir_from_velocities of ready currents: the total J and the per-species J_s, (frames, 3)."""
    n_lag, size = _lag_and_block(len(j_full), dt_ps, max_lag_ps, n_blocks)
    currents = {"full": j_full, **j_species}
    names = ["full", *j_species, "cross"]

    s_j: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for s in blocks(len(j_full), n_blocks):
        per_block = {}
        for name, j in currents.items():
            acf = autocorrelation(j[s], n_lag)  # no mean subtracted: it would halve σ(0)
            nu, per_block[name] = cosine_spectrum(acf, dt_ps, window=window, pad=pad)
        per_block["cross"] = per_block["full"] - sum(per_block[name] for name in j_species)
        for name in names:
            s_j[name].append(per_block[name])

    # σ = β·S_J/(6V) in SI: S_J [e²·nm²/ps] → [C²·m²/s], V [nm³] → [m³], β = 1/(k_B T) [1/J].
    j_si = c.ELEMENTARY_CHARGE_C * c.NM_IN_M / c.PS_IN_S  # 1 e·nm/ps in C·m/s
    to_sigma = j_si**2 * c.PS_IN_S / (6.0 * volume_nm3 * c.NM_IN_M**3)
    to_sigma /= c.BOLTZMANN_J_PER_K * temperature_K
    to_alpha_n = to_sigma / (c.SPEED_OF_LIGHT_M_PER_S * c.VACUUM_PERMITTIVITY_F_PER_M) * c.CM_IN_M
    sigma = {name: np.stack(s_j[name]) * to_sigma for name in names}
    alpha_n = {name: np.stack(s_j[name]) * to_alpha_n for name in names}

    return {
        "wavenumber_cm": nu,
        "classical": {
            name: {
                "sigma_S_per_m": _summary(sigma[name], n_blocks),
                "alpha_n_per_cm": _summary(alpha_n[name], n_blocks),
            }
            for name in names
        },
        "blocks": {"sigma_S_per_m": sigma, "alpha_n_per_cm": alpha_n},  # classical
        "settings": {
            "dt_ps": dt_ps,
            "max_lag_ps": (n_lag - 1) * dt_ps,
            "resolution_cm": resolution_cm((n_lag - 1) * dt_ps, window),
            "n_blocks": n_blocks,
            "block_ps": size * dt_ps,
            "window": window,
            "pad": pad,
            "temperature_K": temperature_K,
            "volume_nm3": volume_nm3,
        },
        "notes": [
            "σ(ν̃) = β·S_J(ν̃)/(6V) with J = Σ q_a v_a; α·n = σ/(c·ε₀), n taken constant",
            "one intensity, classical = harmonic-corrected: β ω²⟨MM⟩_cl already is the quantum α·n "
            "in the harmonic approximation (factor βħω/(1−e^{−βħω}) not applied twice)",
            "cross = full − Σ self per block, so full = Σ self + cross holds exactly",
            "the DC conductivity is the low-ν̃ end of the σ column of 'full'; molecular dipoles "
            "relaxing slower than the max lag add to it (κ check of spectra_from_h5md)",
        ],
    }


def _group_atom_indices(system, spec: str) -> np.ndarray:
    """Atom indices of a VDOS group: a species name, or MOLECULE:ELEMENT[:BONDS] as cli._group."""
    if spec in system.species:
        return system.species[spec].atoms.ravel()
    parts = spec.split(":")
    bonded = int(parts[2]) if len(parts) > 2 else None
    idx = system.atoms_where(parts[0], parts[1], bonded=bonded)
    if not len(idx):
        raise ValueError(f"vdos group {spec!r} matches no atoms")
    return idx


def _run_config(path: Path | str) -> str | None:
    """The resolved run configuration stored in the trajectory, or None if it has none."""
    import h5py

    with h5py.File(path, "r") as fh:
        config = fh["parameters/ucmd"].get("run_config_toml")
        if config is None:
            return None
        text = config[()]
        return text.decode("utf-8") if isinstance(text, bytes) else str(text)


def _block_pieces(offset: int, n: int, size: int, n_blocks: int) -> list[tuple[int, slice]]:
    """(block, slice of the chunk) for the frames [offset, offset + n) that lie in a block."""
    out = []
    for b in range(n_blocks):
        lo, hi = max(b * size, offset), min((b + 1) * size, offset + n)
        if lo < hi:
            out.append((b, slice(lo - offset, hi - offset)))
    return out


def _kappa_check(sigma0_blocks: np.ndarray, j_q: np.ndarray, volumes_nm3: np.ndarray,
                 z: dict[str, float], dt_ps: float, temperature_K: float, *, n_lag: int,
                 n_blocks: int, window: str) -> dict:  # fmt: skip
    """A9 §5 item 1: σ(ν̃ = 0) of 'full' per block against the Green–Kubo κ of the same blocks.

    κ is green_kubo's κ = e²/(3k_B T V)·∫⟨J_q(0)·J_q(t)⟩dt of the ionic current
    J_q = Σ_s z_s J_s (`species_current`, scaled charges z_s, e·nm/ps), with green_kubo's unit
    chain and per-block volume. The integral is cut as the spectrum cuts it: the sum
    dt·[C₀/2 + Σ_{k≥1} w_k C_k] with the spectrum's lag window w, which is σ(0) = β·S_J(0)/(6V)
    term by term. In the continuum, by parts, it is the running integral I(t) averaged over
    0..L (L the max lag) with the weight −dw/dt, (π/2L)·sin(πt/L) for Hann; without a window it
    is I(L) (mine). Padding does not
    change σ(0). green_kubo's own κ (a flat plateau window, blocks ≥ 4× the lag) is not used: its
    window is fixed by the user before a comparison.

    For a neutral system J_full − J_q is the time derivative of the molecular dipoles about their
    centres of mass (mine). Its zero-frequency weight vanishes only when the lag window is long
    against the dipoles' relaxation time; dipoles M relaxing exponentially with τ ≫ max lag add
    about β⟨M²⟩/(3Vτ) to σ(0) (mine). So the ratio tells how much of σ(0) is not ionic conduction.
    """
    w = taper(n_lag, window)
    kappa = []
    for s in blocks(len(j_q), n_blocks):
        acf = autocorrelation(j_q[s], n_lag)  # no mean subtracted, as for J (module docstring)
        integral = dt_ps * (0.5 * acf[0] + float(np.dot(w[1:], acf[1:])))  # e²·nm²/ps
        v_m3 = float(volumes_nm3[s].mean()) * c.NM_IN_M**3
        pre = c.NM2_PER_PS_IN_M2_PER_S / (3 * c.BOLTZMANN_J_PER_K * temperature_K * v_m3)
        kappa.append(c.ELEMENTARY_CHARGE_C**2 * pre * integral)  # S/m
    kappa_b = np.array(kappa)
    sigma = dict(zip(("mean", "sem"), mean_sem(sigma0_blocks), strict=True))
    kap = dict(zip(("mean", "sem"), mean_sem(kappa_b), strict=True))
    # ratio of the block means; first-order error from the paired blocks: sem(σ_b − r·κ_b)/κ̄
    ratio = ratio_sem = float("nan")
    if kap["mean"] != 0.0:  # κ̄ = 0 only if the ions do not move
        ratio = sigma["mean"] / kap["mean"]
        ratio_sem = mean_sem(sigma0_blocks - ratio * kappa_b)[1] / abs(kap["mean"])
    return {
        "sigma0_S_per_m": sigma,
        "kappa_gk_S_per_m": kap,
        "difference_S_per_m": dict(
            zip(("mean", "sem"), mean_sem(sigma0_blocks - kappa_b), strict=True)
        ),  # σ(0) − κ, paired by block
        "ratio": {"mean": ratio, "sem": ratio_sem},
        "charges": "scaled",
        "z": dict(z),
        "note": "σ(ν̃ = 0) of 'full' against the Green–Kubo κ of the ionic centre-of-mass currents "
        "(green_kubo.species_current, scaled charges) over the same blocks and lag window; the "
        "same velocities, so not an independent estimate (A1.5 §1); the difference comes from "
        "molecular dipoles that relax slower than the max lag (A9 §5)",
    }


def spectra_from_h5md(path: Path | str, temperature_K: float, *,
                      vdos_groups: list[str] | None = None, neutral_only: bool = False,
                      max_lag_ps: float | None = None, n_blocks: int = 5, window: str = "hann",
                      pad: int = 4, chunk_frames: int = 1000) -> dict:  # fmt: skip
    """VDOS and IR of a spec H5MD trajectory, read chunk-wise (io.read_h5md_chunks).

    Two passes over the file. Pass 1 keeps the charge current J(t) per molecule species (frames,
    3) for the IR part, and sums the barycentre's kinetic energy |Σ m v|²/M against the total
    Σ m v² (`meta["barycentre_kinetic_fraction"]`; nothing is subtracted), and the ionic current
    Σ_s z_s J_s of the charged species for the κ check (`meta["kappa_check"]`, `_kappa_check`;
    with `neutral_only` or without ions it says why it does not apply). Pass 2 builds the
    VDOS ACF of every block from the chunks (`_StreamingAcf`): per group only the last n_lag − 1
    frames of the running block are held, never the whole series; the peak memory is about six
    chunk arrays (chunk_frames × atoms × 3 × 8 B; positions are read too) plus one
    (n_lag − 1)-frame tail per VDOS group. Default VDOS groups are `all` plus one per
    molecule species; `vdos_groups` overrides them (species names or MOLECULE:ELEMENT[:BONDS]).
    `neutral_only` restricts the current (full and self series) to molecule types with zero net
    charge; the VDOS groups are unaffected. `max_lag_ps=None` is half the block length. Returns
    {"ir": ..., "vdos": {group: ...}, "meta": {...}} with the dicts of ir_from_velocities and
    vdos_from_velocities. A file without velocities raises io's ValueError.
    """
    j_parts: dict[str, list[np.ndarray]] | None = None
    times, volumes = [], []
    kinetic_com = kinetic_all = 0.0  # Σ_t |P_t|²/M and Σ_t Σ_a m_a v_a² (amu·nm²/ps²)
    j_ion: list[np.ndarray] = []  # Σ_s z_s J_s, scaled charges (e·nm/ps), for the κ check
    run_config = _run_config(path)
    for chunk in read_h5md_chunks(path, chunk_frames=chunk_frames, velocities=True):
        if j_parts is None:
            system = chunk.system
            species = {n: m.atoms.ravel() for n, m in system.species.items()
                       if not neutral_only or abs(m.charge) < 1e-6}  # fmt: skip
            if not species:
                raise ValueError("no molecule species carry the current")
            if vdos_groups is None:
                groups = {"all": np.arange(system.n_atoms)}
                groups.update({n: m.atoms.ravel() for n, m in system.species.items()})
            else:
                groups = {g: _group_atom_indices(system, g) for g in vdos_groups}
            contrib = np.sort(np.concatenate(list(species.values())))
            j_parts = {"full": [], **{n: [] for n in species}}
            ions = {n: m.charge for n, m in system.species.items() if abs(m.charge) >= 1e-6}
        v = chunk.velocities_nm_per_ps
        times.append(chunk.times_ps)
        volumes.append(chunk.volumes_nm3())
        q, m = system.charges, system.masses
        j_parts["full"].append((v[:, contrib, :] * q[contrib][None, :, None]).sum(axis=1))
        for name, idx in species.items():
            j_parts[name].append((v[:, idx, :] * q[idx][None, :, None]).sum(axis=1))
        if ions and not neutral_only:
            j_ion.append(sum(z * species_current(chunk, system.species[n])
                             for n, z in ions.items()))  # fmt: skip
        momentum = np.einsum("a,fak->fk", m, v)
        kinetic_com += float(np.sum(momentum**2)) / float(m.sum())
        kinetic_all += float(np.einsum("a,fak,fak->", m, v, v))
    if j_parts is None:
        raise ValueError(f"{path}: no frames")
    t = np.concatenate(times)
    dt_ps = float(np.mean(np.diff(t)))
    block_ps = (len(t) // n_blocks) * dt_ps
    if max_lag_ps is None:
        max_lag_ps = 0.5 * block_ps
    kw = {"max_lag_ps": max_lag_ps, "n_blocks": n_blocks, "window": window, "pad": pad}
    volume = float(np.concatenate(volumes).mean())
    ir = _ir_from_currents(np.concatenate(j_parts["full"]),
                           {n: np.concatenate(p) for n, p in j_parts.items() if n != "full"},
                           dt_ps, temperature_K, volume, **kw)  # fmt: skip
    n_lag, size = _lag_and_block(len(t), dt_ps, max_lag_ps, n_blocks)
    if neutral_only:
        kappa_check = {"note": "not applicable: the current holds no ions (neutral_only)"}
    elif not ions:
        kappa_check = {"note": "not applicable: no charged species"}
    else:
        kappa_check = _kappa_check(ir["blocks"]["sigma_S_per_m"]["full"][:, 0],
                                   np.concatenate(j_ion), np.concatenate(volumes), ions, dt_ps,
                                   temperature_K, n_lag=n_lag, n_blocks=n_blocks,
                                   window=window)  # fmt: skip
    streams = {g: _StreamingAcf(size, n_lag, np.zeros((n_blocks, 3 * len(idx))))
               for g, idx in groups.items()}  # fmt: skip
    offset = 0
    for chunk in read_h5md_chunks(path, chunk_frames=chunk_frames, velocities=True):
        v, sqrt_m = chunk.velocities_nm_per_ps, np.sqrt(system.masses)
        for name, idx in groups.items():
            w = (v[:, idx, :] * sqrt_m[idx][None, :, None]).reshape(len(v), -1)
            for b, sel in _block_pieces(offset, len(v), size, n_blocks):
                streams[name].add(b, w[sel])
        offset += len(v)
    vdos = {g: _vdos_from_acfs(s.acfs(), size, len(groups[g]), dt_ps, temperature_K,
                               window=window, pad=pad)
            for g, s in streams.items()}  # fmt: skip
    meta = {
        "trajectory": str(path),
        "temperature_K": temperature_K,
        "frames": len(t),
        "dt_ps": dt_ps,
        "volume_nm3": volume,
        "neutral_only": neutral_only,
        "ir_species": [n for n in j_parts if n != "full"],
        "vdos_groups": list(groups),
        "ensemble": ensemble_from_run_config(run_config),
        "barycentre_kinetic_fraction": kinetic_com / kinetic_all if kinetic_all > 0 else 0.0,
        "window": window,
        "pad": pad,
        "n_blocks": n_blocks,
        "block_ps": block_ps,
        "max_lag_ps": max_lag_ps,
        "resolution_cm": ir["settings"]["resolution_cm"],
        "kappa_check": kappa_check,
        "chunk_frames": chunk_frames,
    }
    return {"ir": ir, "vdos": vdos, "meta": meta}


def _cell(x: float) -> str:
    return f"{x:.6g}"


def _kappa_note(check: dict | None) -> str:
    """The IR header line of the κ check (A9 §5 item 1), ASCII like the other notes."""
    if check is None:
        return "# note: kappa check: not in the result"
    if "ratio" not in check:
        return f"# note: kappa check: {check['note']}"
    s, k, r = check["sigma0_S_per_m"], check["kappa_gk_S_per_m"], check["ratio"]
    return (
        f"# note: kappa check: sigma(0) of full {s['mean']:.4g} +/- {s['sem']:.2g} S/m, "
        f"Green-Kubo kappa {k['mean']:.4g} +/- {k['sem']:.2g} S/m (ionic centre-of-mass "
        "currents, scaled charges, same blocks and lag window), ratio "
        f"{r['mean']:.3g} +/- {r['sem']:.2g}; same velocities, not an independent estimate; a "
        "difference comes from molecular dipoles that relax slower than the max lag"
    )


def write_tables(prefix: Path | str, result: dict) -> list[Path]:
    """Write <prefix>-ir.tsv and <prefix>-vdos.tsv in the ucmd-table format; returns the paths.

    Long format: one x, one y, one group column, one row per (point, series/group); a `nan` cell
    has no value. The `# plot:` line names existing columns. The GUI fits and averages nothing.
    The IR has one α·n column: classical = harmonic-corrected (module docstring).
    """
    prefix = Path(prefix)
    meta, ir, vdos = result["meta"], result["ir"], result["vdos"]
    s = ir["settings"]
    settings_note = (f"window={s['window']} pad={s['pad']} n_blocks={s['n_blocks']} "
                     f"block={s['block_ps']:.3g}ps max_lag={s['max_lag_ps']:.3g}ps")  # fmt: skip
    nu = ir["wavenumber_cm"]
    spacing = float(nu[1] - nu[0]) if len(nu) > 1 else float("nan")
    run_notes = [
        f"# note: ensemble: {meta.get('ensemble', 'not recorded in the trajectory')}",
        f"# note: resolution {s['resolution_cm']:.3g} cm-1 (main lobe of the {s['window']} lag "
        f"window, zero to zero); point spacing {spacing:.3g} cm-1 (pad {s['pad']}: padding "
        "interpolates, it adds no resolution)",
    ]
    header = ["wavenumber_cm", "series", "alpha_n_classical_per_cm",
              "alpha_n_classical_per_cm_sem", "sigma_S_per_m", "sigma_S_per_m_sem"]  # fmt: skip
    lines = [
        "# ucmd-table 1",
        f"# title: IR spectrum, {meta['temperature_K']:g} K",
        f"# note: {settings_note}",
        *run_notes,
        "# note: one intensity, classical = harmonic-corrected: beta*w^2*<MM>_cl already is the "
        "quantum result in the harmonic approximation; do not multiply by x/(1-exp(-x))",
        "# note: fixed charges, no electronic polarization: band positions are the force "
        "field's, intensities semi-quantitative",
        "# note: constrained bonds give no bands; a strong thermostat broadens bands",
        _kappa_note(meta.get("kappa_check")),
        "# plot: x=wavenumber_cm y=alpha_n_classical_per_cm group=series",
        "\t".join(header),
    ]
    series = [("full", "full")]
    series += [(f"self:{n}", n) for n in meta["ir_species"]]
    series += [("cross", "cross")]
    for label, key in series:
        cl = ir["classical"][key]
        for k in range(len(nu)):
            lines.append("\t".join([
                _cell(nu[k]), label,
                _cell(cl["alpha_n_per_cm"]["mean"][k]), _cell(cl["alpha_n_per_cm"]["sem"][k]),
                _cell(cl["sigma_S_per_m"]["mean"][k]), _cell(cl["sigma_S_per_m"]["sem"][k]),
            ]))  # fmt: skip
    ir_path = prefix.parent / f"{prefix.name}-ir.tsv"
    ir_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    nu = next(iter(vdos.values()))["wavenumber_cm"]
    lines = [
        "# ucmd-table 1",
        f"# title: mass-weighted VDOS, {meta['temperature_K']:g} K",
        f"# note: {settings_note}",
        *run_notes,
        "# note: g normalized so that its integral over nu is 3*n_atoms per group "
        "(classical degrees of freedom)",
        "# note: constrained bonds give no bands; a strong thermostat broadens bands",
        "# plot: x=wavenumber_cm y=vdos_per_cm group=group",
        "\t".join(["wavenumber_cm", "group", "vdos_per_cm", "vdos_per_cm_sem"]),
    ]
    for group, res in vdos.items():
        g = res["vdos_per_cm"]
        for k in range(len(nu)):
            row = [_cell(nu[k]), group, _cell(g["mean"][k]), _cell(g["sem"][k])]
            lines.append("\t".join(row))
    vdos_path = prefix.parent / f"{prefix.name}-vdos.tsv"
    vdos_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [ir_path, vdos_path]
