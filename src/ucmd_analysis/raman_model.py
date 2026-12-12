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
- **Bound/free (§5), first version:** h_m(t) = 1 if any Li lies within r_cut of the molecule's
  carbonyl O, evaluated per frame (instantaneous state). §5 assigns the state at the time
  origin of each block/window instead; a molecule that exchanges within a window then counts
  fully as its initial state, while here it counts as bound for exactly the bound frames.
  The bias is stated in the output notes.
- Species without a model are skipped and listed; they contribute nothing to α.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import constants as c
from .association import contacts
from .io import Molecules, Trajectory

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


def _bound_mask(traj: Trajectory, mol: Molecules, li_group: np.ndarray,
                r_cut_nm: float) -> np.ndarray:  # fmt: skip
    """(frames, molecules) bool: any Li within r_cut of the molecule's carbonyl O (A10 §5)."""
    o = traj.system.atoms_where(mol.name, "O", bonded=1)
    if not len(o):
        raise ValueError(f"{mol.name}: no carbonyl O (an O with exactly one bond)")
    owner = np.empty(traj.system.n_atoms, dtype=np.int64)
    owner[mol.atoms.ravel()] = np.repeat(np.arange(mol.count), mol.atoms.shape[1])
    o_mol = owner[o]
    near = contacts(traj.positions_nm, traj.boxes_nm, li_group, o, r_cut_nm).any(axis=1)
    bound = np.zeros((len(traj), mol.count), dtype=bool)
    idx = (np.arange(len(traj))[:, None] * mol.count + o_mol[None, :]).ravel()
    np.logical_or.at(bound.reshape(-1), idx, near.ravel())
    return bound


def system_alpha(
    traj: Trajectory,
    models: dict[str, dict],
    *,
    li_group: np.ndarray | None = None,
    carbonyl_groups: list[str] | None = None,
    r_cut_nm: float | None = None,
) -> dict:
    """α(t) series (frames, 3, 3) in a₀³: "all", one per modelled species, and
    "<species>:bound"/"<species>:free" for the carbonyl species (instantaneous state, per frame).

    Species of the system without a model are skipped and listed, models without a matching
    species likewise. `li_group` and `r_cut_nm` are given together and only with carbonyl
    groups.
    """
    carbonyl = list(carbonyl_groups or [])
    if (li_group is None) != (r_cut_nm is None):
        raise ValueError("li_group and r_cut_nm must be given together")
    if carbonyl and li_group is None:
        raise ValueError("carbonyl_groups needs li_group and r_cut_nm")
    system = traj.system
    series: dict[str, np.ndarray] = {}
    skipped, bound_fraction = [], {}
    for name, mol in system.species.items():
        if name not in models:
            skipped.append(name)
            continue
        model = models[name]
        check_topology(model, [system.elements[i] for i in mol.atoms[0]])
        per_mol = molecule_alpha(traj.positions_nm[:, mol.atoms, :], model)
        series[name] = per_mol.sum(axis=1)
        if name in carbonyl:
            mask = _bound_mask(traj, mol, li_group, r_cut_nm)
            series[f"{name}:bound"] = np.einsum("fm,fmij->fij", mask.astype(float), per_mol)
            series[f"{name}:free"] = np.einsum("fm,fmij->fij", (~mask).astype(float), per_mol)
            bound_fraction[name] = float(mask.mean())
    if not series:
        raise ValueError("none of the system's species has a model")
    total = sum(series[name] for name in system.species if name in models)
    return {
        "series": {"all": total, **series},
        "skipped_species": skipped,
        "unused_models": sorted(set(models) - set(system.species)),
        "bound_fraction": bound_fraction,
    }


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
