"""Building the system polarizability α(t) from a trajectory (A10, assembly).

Design: UnitcellMD docs/design/A10-raman.md §2 (model), §3 (model file), §5 (bound/free),
§9 (CLI and the ucmd-table output). The spectral core is `raman`.

- **Model file (§3):** one NPZ per molecule type, written by `tools/qm/polarizability.py`
  (`write_model`); this module reads it independently with the same keys and units: α0 in a₀³,
  ∂α/∂x in a₀² (per bohr), the reference geometry in nm. Atomic units are converted at this
  boundary (only the bohr↔nm length conversion is needed).
- **Per-molecule α (§2, first order in the Cartesian displacements, Eckart frame):**
  α_m(t) = R [α0 + Σ_k (∂α/∂x_k) d_k] Rᵀ with d = Rᵀ(x − x_com) − (ref − ref_com) in bohr and
  R the mass-weighted Kabsch rotation of x onto ref. The minimum of the mass-weighted RMSD is
  the Eckart frame (Kudin & Dymarsky, J. Chem. Phys. 122, 224105 (2005) [to be verified]) —
  the same alignment the QM side uses when the finite differences are taken.
- **Bound/free (§5), membership fixed per block:** the rule of G2 (UnitcellMD
  `docs/decisions/delegated-2026-12-08-gruber.md` G2; `studies/2026-12-08_gruber-vc-spectra/`
  README §3 and `analyze.py`, `classify`), which the author's review of 2026-12-14
  (UnitcellMD#82) asks for. Per frame, a molecule touches a Li if any Li lies within r_cut of
  one of its carbonyl O atoms. Per block, it is bound if it touches a Li in every frame of the
  block, free if in none, and mixed otherwise. A mixed molecule is dropped from
  `<species>:bound` and `<species>:free` for that block; the species and `all` series keep
  every molecule (A10 §2 eq. (1); G2 has no total series). The blocks are those of
  `raman.raman_spectrum`, `uncertainty.blocks(n_frames, n_blocks)`; the remainder frames at the
  end are not used. The counts of bound, free and mixed molecules per block are returned in
  `meta["membership"]` and written into the table header, so the bias stays visible.
  A10 §5 proposed the state at each block's time origin instead; the review replaced it.
- **Cutoff:** `r_cut_nm` is one number for every carbonyl species (A10 §5 as built: the CLI's
  `auto` is the first minimum of the g(Li–O) pooled over them) or a dict with one number per
  split species (G2 took one first minimum per species; A10 §5, open point 2). A dict names
  exactly the split species; nothing is filled in. With `split_sites` only the dict is
  accepted, because one number would put the Li–O cutoff on another contact.
- **Other contact sites (optional):** `split_sites` adds species split by another site, e.g.
  {"PF6": ("P", None)} for G2's PF₆⁻ rule (paired if its P is within the Li–P contact cutoff;
  A10 §5, open point 3). bound then means "in contact with a Li in every frame of the block"
  (for PF₆⁻ a contact ion pair). Without it nothing but the carbonyl species is split.
- **Totals, and blocks without a member:** `<species>:bound` and `<species>:free` are sums over
  the members of each block, not per-molecule means (G2 averaged per molecule). A class with no
  member in a block is a sum over no molecule, α ≡ 0 there: the total of no molecule, which is
  the correct value of a total and stays in the spectrum's block means (leaving it out would
  raise the mean total by n_blocks / n_nonempty). The header names such blocks, and
  `raman.band` leaves them out of its per-block ratio ρ, where they would be 0/0.
- Species without a model are skipped and listed; they contribute nothing to α.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import constants as c
from .association import contacts
from .io import Molecules, Trajectory, read_h5md_chunks
from .uncertainty import blocks

FORMAT = "ucmd-raman-model"
FORMAT_VERSION = 1

TABLE_MAGIC = "# ucmd-table 1"  # the builder gui/table_file.py format (not imported)
INTENSITIES = (
    ("i_iso", "I_iso"),
    ("i_vh", "I_VH"),
    ("i_vv", "I_VV"),
    ("i_vh_offdiag", "I_VH_offdiag"),
)


def load_model(path: Path | str) -> dict:
    """One molecule type's Raman model (A10 §3); the reader matching tools/qm `write_model`."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as npz:
        fmt = str(npz["format"].item())
        version = int(npz["format_version"].item())
        if fmt != FORMAT or version != FORMAT_VERSION:
            raise ValueError(f"{path}: not a {FORMAT} v{FORMAT_VERSION} file ({fmt} v{version})")
        model = {
            "molecule_type": str(npz["molecule_type"].item()),
            "elements": [str(e) for e in npz["elements"]],
            "xyz_ref_nm": np.asarray(npz["xyz_ref_nm"], dtype=float),
            "masses_amu": np.asarray(npz["masses_amu"], dtype=float),
            "alpha0_au": np.asarray(npz["alpha0_au"], dtype=float),
            "dalpha_dx_au": np.asarray(npz["dalpha_dx_au"], dtype=float),
            "metadata": json.loads(str(npz["metadata"].item())),
        }
    n = len(model["elements"])
    if model["xyz_ref_nm"].shape != (n, 3) or model["masses_amu"].shape != (n,):
        raise ValueError(f"{path}: geometry and masses do not match the {n} elements")
    if model["alpha0_au"].shape != (3, 3):
        raise ValueError(f"{path}: alpha0_au must be (3, 3), got {model['alpha0_au'].shape}")
    if model["dalpha_dx_au"].shape != (3 * n, 3, 3):
        raise ValueError(f"{path}: dalpha_dx_au must be (3N, 3, 3) with N = {n}")
    return model


def check_topology(model: dict, elements) -> None:
    """Refuse an atom-order mismatch (invariant 4, A10 §3): no silent reordering.

    `elements` is the molecule type's template atom order of the system package; on any
    mismatch the error names the molecule type and the first differing position.
    """
    given = [str(e) for e in elements]
    ref = list(model["elements"])
    if len(given) != len(ref):
        raise ValueError(
            f"{model['molecule_type']}: atom count differs, model {len(ref)} vs system {len(given)}"
        )
    for i, (a, b) in enumerate(zip(ref, given, strict=True)):
        if a != b:
            raise ValueError(
                f"{model['molecule_type']}: element mismatch at position {i}: model has {a}, "
                f"system has {b}"
            )


def kabsch(ref: np.ndarray, x: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Rotation R (..., 3, 3) with det +1 minimising Σ_a m_a |R (ref_a − ref_com) − (x_a − x_com)|².

    Mass-weighted (the Eckart frame, Kudin & Dymarsky [to be verified]); ref is (N, 3) and x
    (..., N, 3), so R is vectorised over molecules and frames.
    """
    ref, x, m = np.asarray(ref, float), np.asarray(x, float), np.asarray(masses, float)
    w = m / m.sum()
    y = ref - np.einsum("a,ab->b", w, ref)
    z = x - np.einsum("...ab,a->...b", x, w)[..., None, :]
    h = np.einsum("ab,a,...ac->...bc", y, m, z)
    u, _, vt = np.linalg.svd(h)
    d = np.asarray(np.sign(np.linalg.det(u) * np.linalg.det(vt)))
    v = np.swapaxes(vt, -1, -2).copy()
    v[..., :, 2] *= d[..., None]
    return v @ np.swapaxes(u, -1, -2)


def molecule_alpha(x_nm: np.ndarray, model: dict) -> np.ndarray:
    """α (..., 3, 3) in a₀³ of molecule geometries x_nm (..., N, 3) in nm (frames, molecules)."""
    x = np.asarray(x_nm, dtype=float)
    ref, m = model["xyz_ref_nm"], model["masses_amu"]
    w = m / m.sum()
    rot = kabsch(ref, x, m)
    z = x - np.einsum("...ab,a->...b", x, w)[..., None, :]
    d_bohr = np.einsum("...ji,...aj->...ai", rot, z) - (ref - np.einsum("a,ab->b", w, ref))
    d_bohr = d_bohr / c.BOHR_IN_NM
    alpha = model["alpha0_au"] + np.einsum(
        "kij,...k->...ij", model["dalpha_dx_au"], d_bohr.reshape(*d_bohr.shape[:-2], 3 * len(m))
    )
    return np.einsum("...ia,...ab,...jb->...ij", rot, alpha, rot)


def _rigid_basis(x: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Orthonormal mass-weighted translations and rotations about the centre of mass, (3N, r)
    with r = 6, or 5 for a linear molecule (rank from the singular values)."""
    sq = np.sqrt(masses)
    r = x - masses @ x / masses.sum()
    vecs = []
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        vecs.append((sq[:, None] * e).ravel())
        vecs.append((sq[:, None] * np.cross(e, r)).ravel())
    u, s, _ = np.linalg.svd(np.array(vecs).T, full_matrices=True)
    rank = int(np.sum(s > 1e-8 * s[0]))
    return u[:, :rank], u[:, rank:]


def normal_modes(x_nm: np.ndarray, masses_amu: np.ndarray, hessian_kj_mol_nm2: np.ndarray) -> dict:
    """Harmonic normal modes of one molecule at a minimum (A10 §8, A10.2's reference).

    The Cartesian Hessian (3N, 3N) in kJ mol⁻¹ nm⁻² is mass-weighted, the translations and
    the rotations about the centre of mass are projected out, and the rest is diagonalised
    (the standard vibrational analysis: E. B. Wilson, J. C. Decius, P. C. Cross, *Molecular
    Vibrations*, McGraw-Hill 1955, ch. 2 [ch. to be checked]). Returns, in ascending order:
    `omega2_per_ps2` (ω², ps⁻²; kJ mol⁻¹ nm⁻² amu⁻¹ = ps⁻²), `wavenumber_cm` (ν̃ = ω/(2πc))
    and `modes` (n_vib, N, 3): the Cartesian displacement per unit mass-weighted normal
    coordinate Q (nm per amu^½ nm), so x = x₀ + Σ_k ℓ_k Q_k and Σ_i m_i ℓ_ik·ℓ_il = δ_kl.
    A vibrational eigenvalue ≤ 0 means the geometry is not a minimum: refused, never clipped.
    """
    x = np.asarray(x_nm, dtype=float)
    m = np.asarray(masses_amu, dtype=float)
    h = np.asarray(hessian_kj_mol_nm2, dtype=float)
    n = len(x)
    if x.shape != (n, 3) or n < 2:
        raise ValueError(f"x_nm must be (N ≥ 2, 3), got {x.shape}")
    if m.shape != (n,) or not np.all(m > 0):
        raise ValueError(f"masses must be (N,) = ({n},) and positive, got {m.shape}")
    if h.shape != (3 * n, 3 * n):
        raise ValueError(f"hessian must have shape (3N, 3N) = ({3 * n}, {3 * n}), got {h.shape}")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(x))):
        raise ValueError("hessian and geometry must be finite")
    scale = np.abs(h).max()
    if np.abs(h - h.T).max() > 1e-8 * scale:
        raise ValueError("hessian is not symmetric")
    sq = np.repeat(np.sqrt(m), 3)
    hmw = 0.5 * (h + h.T) / np.outer(sq, sq)
    _, vib = _rigid_basis(x, m)
    lam, c_vib = np.linalg.eigh(vib.T @ hmw @ vib)
    if lam[0] <= 0:
        raise ValueError(
            f"not a minimum: vibrational eigenvalue {lam[0]:.6g} ps⁻² ≤ 0 "
            f"({np.sum(lam <= 0)} of {len(lam)})"
        )
    e = (vib @ c_vib).T  # (n_vib, 3N), mass-weighted, orthonormal
    return {
        "omega2_per_ps2": lam,
        "wavenumber_cm": np.sqrt(lam) / (2.0 * np.pi * c.SPEED_OF_LIGHT_CM_PER_PS),
        "modes": (e / sq).reshape(len(lam), n, 3),
    }


def mode_raman(model: dict, x_nm: np.ndarray, masses_amu: np.ndarray,
               hessian_kj_mol_nm2: np.ndarray, *, temperature_K: float | None = None,
               step: float = 1e-4) -> dict:  # fmt: skip
    """Raman tensors of a model file along the normal modes at x_nm (A10 §8 A10.2, §4 item 5).

    ∂α/∂Q_k is the central difference of `molecule_alpha` (this pipeline's α, Kabsch frame
    included) along ℓ_k of `normal_modes`, step `step` in amu^½ nm; at the model's reference
    geometry it equals the chain rule Σ_i (∂α/∂x_i) ℓ_ik. Per mode, with ᾱ′ = Tr(∂α/∂Q)/3 and
    γ′² = (3/2) Tr β′² (β′ the traceless part): the activity S = 45 ᾱ′² + 7 γ′² and the
    depolarization ratio ρ = 3γ′²/(45ᾱ′² + 4γ′²) (D. A. Long, *The Raman Effect*, Wiley 2002,
    ch. 5 [eq. no. to be checked]; A10 §8). S is also given in Å⁴ amu⁻¹, the unit of the
    activities printed by quantum-chemistry codes [Psi4 1.9.1 output to be checked], for §4
    item 5.

    With `temperature_K`, the classical band areas that `raman.band` should find on an α(t)
    series in a₀³ of one molecule with mode k in equilibrium, ⟨Q_k²⟩ = k_B T/ω_k² [mine]:
    isotropic ᾱ′² k_B T/ω², VH γ′² k_B T/(15 ω²) (the trace form Tr δβδβ/10 of `raman`, with
    Tr β′² = 2γ′²/3), VV = iso + (4/3) VH; all in a₀⁶.
    """
    x = np.asarray(x_nm, dtype=float)
    n = len(model["elements"])
    if x.shape != (n, 3):
        raise ValueError(f"{model['molecule_type']}: x_nm must be ({n}, 3) for its {n} atoms, "
                         f"got {x.shape}")  # fmt: skip
    nm = normal_modes(x, masses_amu, hessian_kj_mol_nm2)
    ell = nm["modes"]
    plus = molecule_alpha(x[None] + step * ell, model)
    minus = molecule_alpha(x[None] - step * ell, model)
    d = (plus - minus) / (2.0 * step)  # a₀³ per amu^½ nm
    d = 0.5 * (d + np.swapaxes(d, -1, -2))
    iso = np.trace(d, axis1=1, axis2=2) / 3.0
    aniso = d - iso[:, None, None] * np.eye(3)
    gamma2 = 1.5 * np.einsum("kij,kij->k", aniso, aniso)
    to_a2 = (c.BOHR_IN_NM * 10.0) ** 3 / 10.0  # a₀³ nm⁻¹ → Å³ Å⁻¹ = Å²
    out = {
        "molecule_type": model["molecule_type"],
        "wavenumber_cm": nm["wavenumber_cm"],
        "omega2_per_ps2": nm["omega2_per_ps2"],
        "dalpha_dq_au": d,
        "iso_prime_au": iso,
        "gamma2_prime_au": gamma2,
        "activity_A4_per_amu": (45.0 * iso**2 + 7.0 * gamma2) * to_a2**2,
        "depolarization_ratio": 3.0 * gamma2 / (45.0 * iso**2 + 4.0 * gamma2),
        "temperature_K": temperature_K,
    }
    if temperature_K is not None:
        q2 = c.BOLTZMANN_KJMOL_PER_K * float(temperature_K) / nm["omega2_per_ps2"]  # amu nm²
        out["area_iso_au"] = iso**2 * q2
        out["area_vh_au"] = gamma2 * q2 / 15.0
        out["area_vv_au"] = out["area_iso_au"] + 4.0 / 3.0 * out["area_vh_au"]
    return out


CARBONYL_SITE = ("O", 1)  # element, bonds: the carbonyl O (an O with exactly one bond)


def _site_text(site: tuple[str, int | None]) -> str:
    return site[0] if site[1] is None else f"{site[0]}:{site[1]}"


def _touch_mask(traj: Trajectory, mol: Molecules, li_group: np.ndarray, r_cut_nm: float,
                site: tuple[str, int | None] = CARBONYL_SITE) -> np.ndarray:  # fmt: skip
    """(frames, molecules) bool: some Li within r_cut of one of the molecule's contact-site atoms
    (by default its carbonyl O atoms) in that frame (A10 §5). Membership is decided from it per
    block (`block_membership`)."""
    o = traj.system.atoms_where(mol.name, site[0], bonded=site[1])
    if not len(o):
        if site == CARBONYL_SITE:
            raise ValueError(f"{mol.name}: no carbonyl O (an O with exactly one bond)")
        raise ValueError(f"{mol.name}: no contact site {_site_text(site)}")
    owner = np.empty(traj.system.n_atoms, dtype=np.int64)
    owner[mol.atoms.ravel()] = np.repeat(np.arange(mol.count), mol.atoms.shape[1])
    o_mol = owner[o]
    near = contacts(traj.positions_nm, traj.boxes_nm, li_group, o, r_cut_nm).any(axis=1)
    touch = np.zeros((len(traj), mol.count), dtype=bool)
    idx = (np.arange(len(traj))[:, None] * mol.count + o_mol[None, :]).ravel()
    np.logical_or.at(touch.reshape(-1), idx, near.ravel())
    return touch


def block_membership(touch: np.ndarray) -> np.ndarray:
    """Membership of each molecule over one block, from its per-frame mask (frames, molecules):
    1 bound (touches a Li in every frame), 0 free (in none), −1 mixed (G2 `classify`)."""
    t = np.asarray(touch, dtype=bool)
    if t.ndim != 2 or t.shape[0] < 1:
        raise ValueError(f"touch mask must be (frames ≥ 1, molecules), got {t.shape}")
    return np.where(t.all(axis=0), 1, np.where(~t.any(axis=0), 0, -1))


def _cuts_per_species(split: list[str], r_cut_nm: float | dict[str, float] | None,
                      ) -> dict[str, float]:  # fmt: skip
    """r_cut in nm per split species: one number for all, or a dict that names exactly the
    split species (A10 §5, open point 2). No value is filled in for a missing species."""
    if r_cut_nm is None:
        return {}
    if isinstance(r_cut_nm, dict):
        missing = [name for name in split if name not in r_cut_nm]
        if missing:
            raise ValueError(f"no r_cut for split species: {', '.join(missing)}")
        extra = sorted(set(r_cut_nm) - set(split))
        if extra:
            raise ValueError(f"r_cut given for species that are not split: {', '.join(extra)}")
        cuts = {name: float(r_cut_nm[name]) for name in split}
    else:
        cuts = {name: float(r_cut_nm) for name in split}
    bad = [name for name, v in cuts.items() if not (np.isfinite(v) and v > 0)]
    if bad:
        raise ValueError(f"r_cut must be finite and positive: {', '.join(bad)}")
    return cuts


def _chunk_parts(traj: Trajectory, models: dict[str, dict], sites: dict[str, tuple],
                 li_group: np.ndarray | None, cuts: dict[str, float]) -> dict:  # fmt: skip
    """Per modelled species of one chunk: the per-molecule α and the touch mask for the split
    species, each with its own site and r_cut, only the species sum for the others."""
    parts = {}
    for name, mol in traj.system.species.items():
        if name not in models:
            continue
        per_mol = molecule_alpha(traj.positions_nm[:, mol.atoms, :], models[name])
        if name in sites:
            touch = _touch_mask(traj, mol, li_group, cuts[name], sites[name])
            parts[name] = {"alpha": per_mol, "touch": touch}
        else:
            parts[name] = {"sum": per_mol.sum(axis=1)}
    return parts


def _block_series(pieces: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """The series of one block from its chunks, with the membership fixed over the block."""
    series: dict[str, np.ndarray] = {}
    counts: dict[str, dict] = {}
    for name, first in pieces[0].items():
        if "sum" in first:
            series[name] = np.concatenate([p[name]["sum"] for p in pieces])
            continue
        alpha = np.concatenate([p[name]["alpha"] for p in pieces])
        code = block_membership(np.concatenate([p[name]["touch"] for p in pieces]))
        series[name] = alpha.sum(axis=1)
        series[f"{name}:bound"] = alpha[:, code == 1].sum(axis=1)
        series[f"{name}:free"] = alpha[:, code == 0].sum(axis=1)
        counts[name] = {key: int(np.sum(code == val))
                        for key, val in (("bound", 1), ("free", 0), ("mixed", -1))}  # fmt: skip
    return {"all": sum(series[name] for name in pieces[0]), **series}, counts


def _block_slices(n_frames: int, n_blocks: int) -> list[slice]:
    """The blocks of `raman.raman_spectrum` (`uncertainty.blocks`), each of at least one frame."""
    if n_blocks < 1 or n_frames // n_blocks < 1:
        raise ValueError(f"{n_frames} frames cannot be cut into {n_blocks} blocks")
    return blocks(n_frames, n_blocks)


def _assemble(block_chunks: Iterable[Iterable[Trajectory]], n_frames: int, models: dict[str, dict],
              *, n_blocks: int, li_group: np.ndarray | None, carbonyl_groups: list[str] | None,
              r_cut_nm: float | dict[str, float] | None,
              split_sites: dict[str, tuple[str, int | None]] | None) -> dict:  # fmt: skip
    """Shared by `system_alpha` and `system_alpha_from_h5md`: one iterable of chunks per block
    of `_block_slices(n_frames, n_blocks)`."""
    both = sorted(set(carbonyl_groups or []) & set(split_sites or {}))
    if both:
        raise ValueError(f"species in carbonyl_groups and split_sites: {', '.join(both)} (a "
                         "carbonyl species is split by its carbonyl O)")  # fmt: skip
    if split_sites and r_cut_nm is not None and not isinstance(r_cut_nm, dict):
        raise ValueError("split_sites needs r_cut_nm as a dict with one value per split species: "
                         "one number would put the Li–O cutoff on another contact")  # fmt: skip
    sites = {name: CARBONYL_SITE for name in carbonyl_groups or []}
    sites.update({name: (str(el), b) for name, (el, b) in (split_sites or {}).items()})
    split = list(sites)
    if (li_group is None) != (r_cut_nm is None):
        raise ValueError("li_group and r_cut_nm must be given together")
    if split and li_group is None:
        raise ValueError("a bound/free split needs li_group and r_cut_nm")
    cuts = _cuts_per_species(split, r_cut_nm)
    size = n_frames // n_blocks
    parts: dict[str, list[np.ndarray]] = {}
    membership = {name: {"bound": [], "free": [], "mixed": []} for name in split}
    times: list[np.ndarray] = []
    system = None
    for chunks in block_chunks:
        pieces = []
        for chunk in chunks:
            if system is None:
                system = chunk.system
                for name, mol in system.species.items():
                    if name in models:
                        check_topology(models[name], [system.elements[i] for i in mol.atoms[0]])
                if not set(models) & set(system.species):
                    raise ValueError("none of the system's species has a model")
                missing = [n for n in split if n not in models or n not in system.species]
                if missing:
                    raise ValueError(f"split species without a model or not in the system: "
                                     f"{', '.join(missing)}")  # fmt: skip
            pieces.append(_chunk_parts(chunk, models, sites, li_group, cuts))
            times.append(chunk.times_ps)
        series, counts = _block_series(pieces)
        for key, value in series.items():
            parts.setdefault(key, []).append(value)
        for name, c_block in counts.items():
            for key, value in c_block.items():
                membership[name][key].append(value)
    t = np.concatenate(times)
    if len(t) != n_blocks * size:
        raise ValueError(f"read {len(t)} frames, expected {n_blocks} blocks of {size}")
    return {
        "series": {key: np.concatenate(value) for key, value in parts.items()},
        "meta": {
            "frames": n_blocks * size,
            "frames_unused": n_frames - n_blocks * size,
            "dt_ps": float(np.median(np.diff(t))) if len(t) > 1 else None,
            "n_blocks": n_blocks,
            "block_frames": size,
            "r_cut_nm": r_cut_nm,
            "r_cut_nm_per_species": cuts,
            "carbonyl_species": list(carbonyl_groups or []),
            "split_sites": {name: _site_text(site) for name, site in sites.items()},
            "membership": membership,
            "skipped_species": [n for n in system.species if n not in models],
            "unused_models": sorted(set(models) - set(system.species)),
        },
    }


def _frames_of(traj: Trajectory, sel: slice) -> Trajectory:
    v = traj.velocities_nm_per_ps
    return dataclasses.replace(
        traj,
        steps=traj.steps[sel],
        times_ps=traj.times_ps[sel],
        positions_nm=traj.positions_nm[sel],
        boxes_nm=traj.boxes_nm[sel],
        velocities_nm_per_ps=None if v is None else v[sel],
    )


def system_alpha(
    traj: Trajectory,
    models: dict[str, dict],
    *,
    n_blocks: int,
    li_group: np.ndarray | None = None,
    carbonyl_groups: list[str] | None = None,
    r_cut_nm: float | dict[str, float] | None = None,
    split_sites: dict[str, tuple[str, int | None]] | None = None,
) -> dict:
    """α(t) series (frames, 3, 3) in a₀³ of a trajectory in memory, cut into the `n_blocks`
    blocks of `raman.raman_spectrum`: "all", one per modelled species, and
    "<species>:bound"/"<species>:free" for the carbonyl species, with the membership fixed per
    block and mixed molecules dropped (G2, module docstring). Pass the same `n_blocks` to
    `raman_spectrum`; the series hold n_blocks · (frames // n_blocks) frames, so its blocks are
    these blocks.

    Returns {"series": {...}, "meta": {...}}; `meta["membership"][species]` holds the lists
    "bound", "free" and "mixed" with one count per block. Species of the system without a model
    are skipped and listed, models without a matching species likewise. `li_group` and
    `r_cut_nm` are given together and only with carbonyl groups. `r_cut_nm` is one number for
    all carbonyl species or a dict with one per split species, and a dict whenever
    `split_sites` is given (module docstring, "Cutoff");
    `meta["r_cut_nm_per_species"]` holds the value used for each. `split_sites` adds species
    split by another contact site, {species: (element, bonds or None)}, e.g. {"PF6": ("P",
    None)} (module docstring, "Other contact sites"); by default only carbonyl groups are split.
    A species named both in `carbonyl_groups` and in `split_sites` is refused.
    """
    return _assemble(
        ([_frames_of(traj, s)] for s in _block_slices(len(traj), n_blocks)),
        len(traj), models, n_blocks=n_blocks, li_group=li_group,
        carbonyl_groups=carbonyl_groups, r_cut_nm=r_cut_nm, split_sites=split_sites,
    )  # fmt: skip


def _n_frames(path: Path | str) -> int:
    """Number of stored frames of a spec H5MD trajectory (the layout io.read_h5md reads)."""
    import h5py

    with h5py.File(path, "r") as fh:
        return int(fh["particles/all/position/step"].shape[0])


def system_alpha_from_h5md(
    path: Path | str,
    models: dict[str, dict],
    *,
    n_blocks: int,
    chunk_frames: int,
    li_group: np.ndarray | None = None,
    carbonyl_groups: list[str] | None = None,
    r_cut_nm: float | dict[str, float] | None = None,
    split_sites: dict[str, tuple[str, int | None]] | None = None,
) -> dict:
    """`system_alpha` of a spec H5MD trajectory, read block by block in chunks of at most
    `chunk_frames` frames (io.read_h5md_chunks), so the whole trajectory is never in memory.

    Peak memory: one chunk of positions (chunk_frames × atoms × 3 × 8 B), the per-molecule α of
    the carbonyl species over one block (block frames × molecules × 9 × 8 B; 5000 frames and
    600 molecules are 0.2 GB), and the series (frames × 9 × 8 B each).
    """
    n = _n_frames(path)
    return _assemble(
        (read_h5md_chunks(path, chunk_frames=chunk_frames, start=s.start, stop=s.stop)
         for s in _block_slices(n, n_blocks)),
        n, models, n_blocks=n_blocks, li_group=li_group,
        carbonyl_groups=carbonyl_groups, r_cut_nm=r_cut_nm, split_sites=split_sites,
    )  # fmt: skip


def membership_notes(meta: dict) -> list[str]:
    """Header notes of the bound/free rule and the counts per block (A10 §5: bias visible)."""
    if not meta["membership"]:
        return []
    cuts = meta["r_cut_nm_per_species"]
    if len(set(cuts.values())) == 1:
        cut = f"r_cut = {next(iter(cuts.values())):.6g} nm"
    else:
        cut = "r_cut per species (nm): " + ", ".join(f"{n} {v:.6g}" for n, v in cuts.items())
    other = {n: v for n, v in meta["split_sites"].items() if v != _site_text(CARBONYL_SITE)}
    site = "a carbonyl O"
    if other:
        site = ("a contact site (carbonyl O; " + "; ".join(f"{n}: {v}" for n, v in other.items())
                + ")")  # fmt: skip
    notes = [
        f"bound/free membership fixed per block (G2; review UnitcellMD#82): bound = {site} "
        "within r_cut of a Li in every frame of the block, free = in none, mixed = in some; "
        "mixed molecules are dropped from <species>:bound and <species>:free and stay in "
        f"<species> and all; {cut}"
    ]
    for name, counts in meta["membership"].items():
        cells = "; ".join(
            f"{label} {','.join(str(v) for v in counts[key])}"
            for key, label in (("bound", "bound"), ("free", "free"), ("mixed", "mixed (dropped)"))
        )
        notes.append(f"{name} molecules per block ({meta['n_blocks']} blocks of "
                     f"{meta['block_frames']} frames): {cells}")  # fmt: skip
    for name, counts in meta["membership"].items():
        for key in ("bound", "free"):
            empty = [str(k) for k, v in enumerate(counts[key]) if v == 0]
            if empty:
                notes.append(
                    f"{name}:{key} has no member in block(s) {', '.join(empty)} (from 0): the "
                    "series is a total, so its spectrum there is the total of no molecule, 0, "
                    "and stays in the block means; per-block ratios (raman.band ρ) leave such "
                    "blocks out (A10 §5, point 4)"
                )
    return notes


def write_raman_table(path: Path | str, results: dict[str, dict], *, title: str,
                      notes: list[str]) -> None:  # fmt: skip
    """The spectra as a long-format ucmd-table (builder gui/table_file.py rules, not imported):
    one row per (series, wavenumber), `series` the single group column."""
    columns = ["wavenumber_cm", "series"]
    for col, _ in INTENSITIES:
        columns += [f"{col}_classical", f"{col}_classical_sem",
                    f"{col}_harmonic", f"{col}_harmonic_sem"]  # fmt: skip
    columns.append("n_blocks")
    lines = [
        TABLE_MAGIC,
        f"# title: {title}",
        "# plot: x=wavenumber_cm y=i_vv_classical group=series",
        *(f"# note: {note}" for note in notes),
        "\t".join(columns),
    ]
    for name, res in results.items():
        nu = res["wavenumber_cm"]
        blocks = res["settings"]["n_blocks"]
        cols = []
        for _, key in INTENSITIES:
            cols += [res["classical"][key]["mean"], res["classical"][key]["sem"],
                     res["harmonic"][key]["mean"], res["harmonic"][key]["sem"]]  # fmt: skip
        for i in range(len(nu)):
            row = [f"{nu[i]:.6g}", name, *(f"{v[i]:.6g}" for v in cols), str(blocks)]
            lines.append("\t".join(row))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
