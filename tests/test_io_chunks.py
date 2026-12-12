"""Chunked H5MD reading (A8 §4, A9 §8): read_h5md_chunks yields consecutive Trajectory chunks
whose concatenation is exactly read_h5md, without the whole trajectory ever being in memory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ucmd_analysis.io import read_h5md, read_h5md_chunks

N_FRAMES, N_ATOMS, BOX_NM, DT_PS = 11, 5, 4.0, 0.5


def _doc() -> dict:
    atom = {"name": "X", "element": "Li", "mass_amu": 7.0, "charge_e": 0.8}
    return {
        "molecule_types": {"Li": {"formal_charge_e": 1, "atoms": [atom], "bonds": []}},
        "components": [{"molecule_type": "Li", "count": N_ATOMS}],
    }


def _write_h5md(path: Path, *, velocities: bool = True) -> None:
    """Same layout as test_a1_core.write_h5md, plus an optional velocity group."""
    import h5py

    rng = np.random.default_rng(2)
    steps = np.arange(N_FRAMES) * 2
    with h5py.File(path, "w") as fh:
        p = fh.create_group("particles/all/position")
        p["step"], p["time"], p["value"] = (
            steps,
            steps * DT_PS,
            rng.normal(size=(N_FRAMES, N_ATOMS, 3)),
        )
        if velocities:
            v = fh.create_group("particles/all/velocity")
            v["step"], v["time"], v["value"] = (
                steps,
                steps * DT_PS,
                rng.normal(size=(N_FRAMES, N_ATOMS, 3)),
            )
        e = fh.create_group("particles/all/box/edges")
        e["step"], e["time"] = steps, steps * DT_PS
        e["value"] = np.tile(np.eye(3) * BOX_NM, (N_FRAMES, 1, 1))
        u = fh.create_group("parameters/ucmd")
        u["system_json"] = json.dumps(_doc())
        u.attrs["engine_version"] = "synthetic"


def _concat(chunks: list, name: str) -> np.ndarray:
    return np.concatenate([getattr(c, name) for c in chunks])


def _assert_chunks_equal_read(chunks: list, ref, *, velocities: bool) -> None:
    assert np.array_equal(_concat(chunks, "steps"), ref.steps)
    assert np.array_equal(_concat(chunks, "times_ps"), ref.times_ps)
    assert np.array_equal(_concat(chunks, "positions_nm"), ref.positions_nm)
    assert np.array_equal(_concat(chunks, "boxes_nm"), ref.boxes_nm)
    if velocities:
        got = _concat(chunks, "velocities_nm_per_ps")
        assert np.array_equal(got, ref.velocities_nm_per_ps)
    else:
        assert all(c.velocities_nm_per_ps is None for c in chunks)
    for chunk in chunks:
        assert chunk.system is chunks[0].system  # one shared System
        assert chunk.provenance == ref.provenance
    assert chunks[0].system.doc == ref.system.doc
    assert np.array_equal(chunks[0].system.masses, ref.system.masses)


@pytest.mark.parametrize("chunk_frames", [1, 3, N_FRAMES + 5])
def test_concatenated_chunks_equal_read_h5md(tmp_path: Path, chunk_frames: int) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path)
    chunks = list(read_h5md_chunks(path, chunk_frames=chunk_frames))
    _assert_chunks_equal_read(chunks, read_h5md(path), velocities=False)


@pytest.mark.parametrize(
    "kw",
    [
        {"start": 1, "stop": 9},
        {"start": 0, "stop": 10, "stride": 3},  # stop not divisible by stride or chunk size
        {"start": 2, "stride": 2},
        {"start": 5},
    ],
)
def test_start_stop_stride_combinations(tmp_path: Path, kw: dict) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path)
    chunks = list(read_h5md_chunks(path, chunk_frames=2, **kw))
    _assert_chunks_equal_read(chunks, read_h5md(path, **kw), velocities=False)


def test_velocities_come_along(tmp_path: Path) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path)
    chunks = list(read_h5md_chunks(path, chunk_frames=3, velocities=True))
    _assert_chunks_equal_read(chunks, read_h5md(path, velocities=True), velocities=True)


def test_missing_velocities_raise_the_same_error(tmp_path: Path) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path, velocities=False)
    with pytest.raises(ValueError) as whole:
        read_h5md(path, velocities=True)
    with pytest.raises(ValueError) as chunked:
        list(read_h5md_chunks(path, chunk_frames=2, velocities=True))
    assert str(chunked.value) == str(whole.value)


def test_no_chunk_exceeds_chunk_frames_and_they_are_consecutive(tmp_path: Path) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path)
    chunks = list(read_h5md_chunks(path, chunk_frames=4))
    assert [len(c) for c in chunks] == [4, 4, 3]
    assert np.array_equal(_concat(chunks, "steps"), np.arange(N_FRAMES) * 2)


def test_chunk_frames_must_be_positive(tmp_path: Path) -> None:
    path = tmp_path / "t.h5"
    _write_h5md(path)
    with pytest.raises(ValueError, match="chunk_frames"):
        read_h5md_chunks(path, chunk_frames=0)
