"""Readers (PLAN.md A1.1): H5MD trajectories of the spec profile and their embedded system.json.

A trajectory carries the system it was produced from (spec/trajectory-h5md.md), so analysis needs
no other file. Positions are unwrapped and molecules whole.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Molecules:
    """The molecules of one species (molecule type) in canonical order."""

    name: str
    atoms: np.ndarray  # (n_molecules, atoms_per_molecule) global atom indices
    masses: np.ndarray  # (atoms_per_molecule,) amu
    formal_charge: int  # e, the type's formal charge (unscaled)
    charge: float  # e, the sum of the (possibly scaled) partial charges

    @property
    def count(self) -> int:
        return len(self.atoms)


@dataclass(frozen=True)
class System:
    doc: dict
    masses: np.ndarray
    charges: np.ndarray
    elements: list[str]
    species: dict[str, Molecules]
    bonds: list[tuple[int, int]]  # global atom indices

    @property
    def n_atoms(self) -> int:
        return len(self.masses)

    def total_mass_amu(self) -> float:
        return float(self.masses.sum())

    def atoms_where(self, molecule: str, element: str, *, bonded: int | None = None) -> np.ndarray:
        """Atoms of `element` in molecules of type `molecule`, optionally with exactly `bonded`
        bonds (e.g. carbonyl O: O with one bond)."""
        degree = np.zeros(self.n_atoms, dtype=int)
        for i, j in self.bonds:
            degree[i] += 1
            degree[j] += 1
        mol = self.species[molecule]
        local = [k for k, e in enumerate(self._type_elements[molecule]) if e == element]
        picked = mol.atoms[:, local].ravel()
        if bonded is not None:
            picked = picked[degree[picked] == bonded]
        return np.sort(picked)

    @property
    def _type_elements(self) -> dict[str, list[str]]:
        return {
            name: [a.get("element") or "X" for a in t["atoms"]]
            for name, t in self.doc["molecule_types"].items()
        }


def system_from_json(doc: dict) -> System:
    masses, charges, elements, bonds = [], [], [], []
    species: dict[str, list] = {}
    offset = 0
    for component in doc["components"]:
        name = component["molecule_type"]
        mtype = doc["molecule_types"][name]
        n = len(mtype["atoms"])
        for _ in range(component["count"]):
            species.setdefault(name, []).append(list(range(offset, offset + n)))
            for atom in mtype["atoms"]:
                masses.append(atom["mass_amu"])
                charges.append(atom.get("charge_e") or 0.0)
                elements.append(atom.get("element") or "X")
            bonds += [(offset + b["atoms"][0], offset + b["atoms"][1]) for b in mtype["bonds"]]
            offset += n
    out = {}
    for name, rows in species.items():
        t = doc["molecule_types"][name]
        out[name] = Molecules(
            name,
            np.array(rows, dtype=np.int64),
            np.array([a["mass_amu"] for a in t["atoms"]]),
            int(t.get("formal_charge_e", 0) or 0),
            float(sum(a.get("charge_e") or 0.0 for a in t["atoms"])),
        )
    return System(doc, np.array(masses), np.array(charges), elements, out, bonds)


@dataclass(frozen=True)
class Trajectory:
    system: System
    steps: np.ndarray
    times_ps: np.ndarray
    positions_nm: np.ndarray  # (frames, atoms, 3), unwrapped
    boxes_nm: np.ndarray  # (frames, 3, 3), rows a, b, c
    provenance: dict
    velocities_nm_per_ps: np.ndarray | None = None  # (frames, atoms, 3), only if asked for

    def __len__(self) -> int:
        return len(self.steps)

    def volumes_nm3(self) -> np.ndarray:
        return np.abs(np.linalg.det(self.boxes_nm))


def read_h5md(path: Path | str, *, start: int = 0, stop: int | None = None,
              stride: int = 1, velocities: bool = False) -> Trajectory:  # fmt: skip
    """Frames [start:stop:stride] of a spec H5MD trajectory. Velocities are optional in the spec
    profile and are read only if asked for; a file without them is then an error."""
    import h5py

    with h5py.File(path, "r") as fh:
        system, prov, box_steps, boxes = _static(fh)
        return _frames(fh, path, system, prov, box_steps, boxes,
                       slice(start, stop, stride), velocities)  # fmt: skip


def read_h5md_chunks(
    path: Path | str, *, chunk_frames: int, start: int = 0, stop: int | None = None,
    stride: int = 1, velocities: bool = False,
) -> Iterator[Trajectory]:  # fmt: skip
    """read_h5md as a generator (A8 §4, A9 §8): yields Trajectory objects of at most
    `chunk_frames` frames each, covering [start:stop:stride] consecutively, with the same
    semantics as read_h5md (dtype, units, errors, provenance) and one shared System. The file is
    opened once and stays open for the iteration, so the whole trajectory is never in memory."""
    if chunk_frames < 1:
        raise ValueError(f"chunk_frames must be ≥ 1, got {chunk_frames}")
    return _chunks(path, chunk_frames, start, stop, stride, velocities)


def _chunks(path: Path | str, chunk_frames: int, start: int, stop: int | None, stride: int,
            velocities: bool) -> Iterator[Trajectory]:  # fmt: skip
    import h5py

    with h5py.File(path, "r") as fh:
        system, prov, box_steps, boxes = _static(fh)
        n_stored = fh["particles/all/position/step"].shape[0]
        first, last, step = slice(start, stop, stride).indices(n_stored)
        if step < 1:
            raise ValueError(f"stride must be ≥ 1, got {stride}")
        n_sel = len(range(first, last, step))
        for offset in range(0, n_sel, chunk_frames):
            hi = first + min(offset + chunk_frames, n_sel) * step
            sel = slice(first + offset * step, hi, step)
            yield _frames(fh, path, system, prov, box_steps, boxes, sel, velocities)


def _static(fh) -> tuple[System, dict, np.ndarray, np.ndarray]:
    """The per-file data every slice shares: system, provenance and the box trajectory."""
    doc = json.loads(_text(fh["parameters/ucmd/system_json"][()]))
    box_g = fh["particles/all/box/edges"]
    box_steps = np.asarray(box_g["step"][()])
    boxes = np.asarray(box_g["value"][()], dtype=np.float64)
    params = fh["parameters/ucmd"]
    prov = {k: _text(v) for k, v in params.attrs.items()}
    if "backend" in params:
        prov["backend"] = {k: _text(v) for k, v in params["backend"].attrs.items()}
    return system_from_json(doc), prov, box_steps, boxes


def _frames(fh, path: Path | str, system: System, prov: dict, box_steps: np.ndarray,
            boxes: np.ndarray, sel: slice, velocities: bool) -> Trajectory:  # fmt: skip
    """One frame range of an open H5MD file, exactly read_h5md's per-slice work."""
    pos = fh["particles/all/position"]
    steps = np.asarray(pos["step"][sel])
    positions = np.asarray(pos["value"][sel], dtype=np.float64)
    vel = _velocities(fh, path, sel, steps) if velocities else None
    idx = np.searchsorted(box_steps, steps)
    return Trajectory(
        system,
        steps,
        np.asarray(pos["time"][sel], dtype=np.float64),
        positions,
        boxes[np.clip(idx, 0, len(boxes) - 1)],
        prov,
        vel,
    )


def _velocities(fh, path, sel: slice, steps: np.ndarray) -> np.ndarray:
    if "particles/all/velocity" not in fh:
        raise ValueError(
            f"{path}: no velocities; run with [output.trajectory] velocities = true and a stride "
            "that resolves the velocity correlation"
        )
    group = fh["particles/all/velocity"]
    if not np.array_equal(np.asarray(group["step"][sel]), steps):
        raise ValueError(f"{path}: velocities and positions are not stored at the same steps")
    return np.asarray(group["value"][sel], dtype=np.float64)


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _text(value.item())
    return str(value) if not isinstance(value, str) else value
