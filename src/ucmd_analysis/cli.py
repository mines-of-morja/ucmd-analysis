"""`ucmd-analyze`: transport, structure and density of a spec H5MD trajectory (JSON output).

    ucmd-analyze transport TRAJ.h5 --temperature-K 293.15 --cation Li --anion PF6 [--skip-ps 0]
                      [--tdf 1.8]
    ucmd-analyze onsager-gk TRAJ.h5 --temperature-K 293.15 --plateau-ps 1 2 --max-lag-ps 3
    ucmd-analyze tdf TRAJ.h5 --k-max-per-nm 4 [--form matrix|scalar|coulomb]
    ucmd-analyze stefan-maxwell TRAJ.h5 --temperature-K 298.15 [--skip-ps 500]
    ucmd-analyze diffusion TRAJ.h5 --temperature-K 298.15 [--species water] [--viscosity-mPa-s 0.77]
    ucmd-analyze viscosity THERMO.tsv --temperature-K 298.15 [--skip-ps 0] [--max-lag-ps 5]
    ucmd-analyze viscosity T1.tsv T2.tsv T3.tsv --temperature-K 318.15 --method time-decomposition
        --segment-ps 300 --skip-ps 100 --trajectory 1.h5 --trajectory 2.h5 --trajectory 3.h5
    ucmd-analyze t-com TRAJ.h5 --temperature-K 298.15 [--skip-ps 50]
    ucmd-analyze dt-half TRAJ.h5 [TRAJ.h5 ...] --timestep-fs 1 --temperature-K 298.15
    ucmd-analyze rdf TRAJ.h5 --a Li:Li --b EC:O:1 [--r-max-nm 1.0] [--skip-ps 0]
    ucmd-analyze density TRAJ.h5 [--skip-ps 0]
    ucmd-analyze clusters TRAJ.h5 --cation Li:Li --anion PF6:P [--r-cut-nm auto]
    ucmd-analyze shell TRAJ.h5 --a Li:Li --b EC:O:1 --b EMC:O:1 --b PF6:P [--r-cut-nm auto ...]
    ucmd-analyze residence TRAJ.h5 --a Li:Li --b EC:O:1 [--r-cut-nm auto] [--tstar-ps 0]
    ucmd-analyze spectra TRAJ.h5 --temperature-K 298.15 [--vdos-group EC:O:1] [--out-prefix P]
    ucmd-analyze raman TRAJ.h5 --model EC=EC.npz --model PF6=PF6.npz --temperature-K 298.15
        [--max-lag-ps 5] [--n-blocks 5] [--r-cut-nm auto|<nm> | --r-cut-nm SPECIES=auto|<nm> ...]
        [--split-site PF6:P --r-cut-nm PF6=<nm>] [--chunk-frames N] [--out-prefix P]

Atom groups are MOLECULE:ELEMENT[:BONDS], e.g. EC:O:1 for the carbonyl oxygens of EC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import constants as c
from .association import clusters_with_blocks, contacts, shell_composition, with_blocks
from .dielectric import dielectric
from .green_kubo import onsager_green_kubo
from .hvap import hvap, potential_series
from .io import read_h5md
from .ir_vdos import spectra_from_h5md, write_tables
from .raman import raman_spectrum
from .raman_model import (
    load_model,
    membership_notes,
    system_alpha_from_h5md,
    write_raman_table,
)
from .salt_diffusion import salt_diffusion_from_transport
from .stefan_maxwell import stefan_maxwell
from .structure import coordination, rdf
from .temperature import delta_t_half, t_com_check, thermostat_targets
from .thermodynamic_factor import thermodynamic_factor
from .transport import FitWindow, diffusion, transport
from .uncertainty import blocks, mean_sem
from .viscosity import (
    ShearRun,
    TimeDecomposition,
    green_kubo,
    interval_ps,
    read_tensor,
    shear_components,
    viscosity_time_decomposition,
)


def _skip(traj, skip_ps: float):
    return int(np.searchsorted(traj.times_ps, traj.times_ps[0] + skip_ps))


def _group(system, spec: str) -> np.ndarray:
    parts = spec.split(":")
    bonded = int(parts[2]) if len(parts) > 2 else None
    return system.atoms_where(parts[0], parts[1], bonded=bonded)


def _r_cut(traj, a: np.ndarray, b: np.ndarray, value: str) -> float:
    """A number, or "auto": the first minimum of g(r) after its first peak, on ≤ 200 frames."""
    if value != "auto":
        return float(value)
    k = max(1, len(traj) // 200)
    rr, g = rdf(traj.positions_nm[::k], traj.boxes_nm[::k], a, b, r_max_nm=0.8, bins=160)
    return coordination(rr, g, 1.0)[1]


def _raman_split(args, ap: argparse.ArgumentParser, models: dict[str, dict]) -> tuple:
    """The bound/free split of `raman` from --r-cut-nm and --split-site (A10 §5): (carbonyl
    species, extra sites, Li atoms, the single r_cut or None, r_cut per species, how each was
    found). Nothing is filled in: a split species without a value is refused.

    - One value for every carbonyl species (auto: first minimum of the pooled g(Li–O)), or
      SPECIES=VALUE for each (open point 2: G2 took one first minimum per species); never both.
    - --split-site SPECIES:ELEMENT[:BONDS] splits a non-carbonyl species by that site (open
      point 3: G2 split PF₆⁻ by the Li–P contact), with an explicit SPECIES=NM: auto is
      refused, because the highest peak of g(Li–P) is the solvent-separated one and the first
      minimum after it is not the contact cutoff (UnitcellMD delegated-2026-12-08-gruber G4).
    """
    sites: dict[str, tuple[str, int | None]] = {}
    for spec in args.split_site or []:
        parts = spec.split(":")
        if len(parts) not in (2, 3) or not all(parts):
            ap.error(f"--split-site needs SPECIES:ELEMENT[:BONDS], got {spec!r}")
        if parts[0] in sites:
            ap.error(f"--split-site: species given twice: {parts[0]}")
        sites[parts[0]] = (parts[1], int(parts[2]) if len(parts) == 3 else None)
    if not args.r_cut_nm:
        if sites:
            name = next(iter(sites))
            ap.error(f"--split-site {name} needs --r-cut-nm {name}=NM")
        return [], {}, None, None, {}, {}
    single = [v for v in args.r_cut_nm if "=" not in v]
    per: dict[str, str] = {}
    for item in (v for v in args.r_cut_nm if "=" in v):
        name, _, value = item.partition("=")
        if name in per:
            ap.error(f"--r-cut-nm: species given twice: {name}")
        per[name] = value
    if len(single) > 1:
        ap.error("--r-cut-nm: give one value for all carbonyl species, or SPECIES=VALUE")
    head = read_h5md(args.trajectory, stop=200)
    system = head.system
    li = _group(system, f"{args.cation}:{args.cation}")
    candidates = [
        name
        for name in models
        if name in system.species and len(system.atoms_where(name, "O", bonded=1))
    ]
    cuts: dict[str, float] = {}
    how: dict[str, str] = {}
    for name in sites:
        if name not in models or name not in system.species:
            ap.error(f"--split-site {name}: not a modelled species of the system")
        if name in candidates:
            ap.error(f"--split-site {name}: a carbonyl species is split by its carbonyl O")
        if name not in per:
            ap.error(f"--split-site {name} needs --r-cut-nm {name}=NM")
        if per[name] == "auto":
            ap.error(
                f"--r-cut-nm {name}=auto: give a number for a --split-site species; the highest "
                "peak of g(Li–P) is the solvent-separated one, so the first minimum after it is "
                "not the contact cutoff (delegated-2026-12-08-gruber G4)"
            )
        cuts[name], how[name] = float(per[name]), "given"
    per_carbonyl = {n: v for n, v in per.items() if n not in sites}
    if single and per_carbonyl:
        ap.error("--r-cut-nm: one value for all carbonyl species or one SPECIES=VALUE per "
                 "carbonyl species, not both")  # fmt: skip
    if not (single or per_carbonyl):
        return [], sites, li, None, cuts, how
    if not candidates:
        ap.error("--r-cut-nm needs a modelled species with a carbonyl O (one bond)")
    r_cut = None
    if single:
        o_all = np.concatenate([system.atoms_where(n, "O", bonded=1) for n in candidates])
        r_cut = _r_cut(head, li, o_all, single[0])
        label = ("auto: first minimum of the pooled g(Li–O(carbonyl))" if single[0] == "auto"
                 else "given")  # fmt: skip
        carbonyl = {n: (r_cut, label) for n in candidates}
    else:
        missing = [n for n in candidates if n not in per_carbonyl]
        if missing:
            ap.error(f"--r-cut-nm: no value for the carbonyl species {', '.join(missing)}")
        extra = sorted(set(per_carbonyl) - set(candidates))
        if extra:
            ap.error(f"--r-cut-nm: not a modelled carbonyl species: {', '.join(extra)}")
        carbonyl = {}
        for n in candidates:
            value = per_carbonyl[n]
            carbonyl[n] = (_r_cut(head, li, system.atoms_where(n, "O", bonded=1), value),
                           f"auto: first minimum of g(Li–O(carbonyl)) of {n} alone"
                           if value == "auto" else "given")  # fmt: skip
    cuts = {n: v for n, (v, _) in carbonyl.items()} | cuts
    how = {n: h for n, (_, h) in carbonyl.items()} | how
    return list(carbonyl), sites, li, r_cut, cuts, how


def _raman(args, ap: argparse.ArgumentParser) -> int:
    """`raman` (A10): α(t) from QM derivative models, chunk-wise, then one spectrum per series."""
    models: dict[str, dict] = {}
    provenance: dict[str, dict] = {}
    for item in args.model:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--model needs SPECIES=PATH, got {item!r}")
        model = load_model(path)
        if model["molecule_type"] != name:
            ap.error(f"--model {item!r}: the file's molecule_type is {model['molecule_type']!r}")
        models[name] = model
        provenance[name] = {
            "path": path,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
    carbonyl, sites, li, r_cut, cuts, how = _raman_split(args, ap, models)
    # Membership is fixed per block, so α(t) is assembled with the spectrum's own blocks: the
    # series hold n_blocks · (frames // n_blocks) frames and raman_spectrum cuts the same blocks.
    # today's single value stays a float; per-species values and split sites go as a dict
    given = r_cut if r_cut is not None and not sites else (cuts or None)
    alpha = system_alpha_from_h5md(args.trajectory, models, n_blocks=args.n_blocks,
                                   chunk_frames=args.chunk_frames, li_group=li,
                                   carbonyl_groups=carbonyl, r_cut_nm=given,
                                   split_sites=sites or None)  # fmt: skip
    meta = alpha["meta"]
    dt_ps, frames = meta["dt_ps"], meta["frames"]
    results = {
        k: raman_spectrum(
            v, dt_ps, args.temperature_K, max_lag_ps=args.max_lag_ps, n_blocks=args.n_blocks
        )
        for k, v in alpha["series"].items()
    }
    notes = [
        f"T = {args.temperature_K} K; Hann window; {args.n_blocks} blocks of "
        f"{meta['block_frames']} frames; max lag {args.max_lag_ps} ps; dt = {dt_ps} ps; "
        f"{frames} frames used, {meta['frames_unused']} at the end unused",
        *membership_notes(meta),
        "classical spectra are the headline; harmonic = classical × βħω/(1−e^{−βħω}); "
        "no Stokes (ω_L−ω)⁴ factor; intensities in a₀⁶·ps",
    ]
    rest = [n for n in cuts if r_cut is None or n in sites]
    if rest:
        notes.insert(0, "r_cut_nm per species: "
                     + "; ".join(f"{n} = {cuts[n]} ({how[n]})" for n in rest))  # fmt: skip
    if r_cut is not None:
        label = ("auto: first minimum of g(Li–O(carbonyl))" if "auto" in args.r_cut_nm
                 else "given")  # fmt: skip
        notes.insert(0, f"r_cut_nm = {r_cut} ({label}); carbonyl species: {', '.join(carbonyl)}")
    if not cuts:
        notes.insert(0, "no bound/free split (--r-cut-nm not given)")
    if args.out_prefix:
        title = f"Raman spectrum, {Path(args.trajectory).name}, {args.temperature_K} K"
        model_notes = [f"model {n}: {p['path']} (sha256 {p['sha256']})"
                       for n, p in sorted(provenance.items())]  # fmt: skip
        write_raman_table(Path(f"{args.out_prefix}-raman.tsv"), results, title=title,
                          notes=[*notes, *model_notes])  # fmt: skip
    json.dump(
        {
            "trajectory": args.trajectory,
            "frames": frames,
            "frames_unused": meta["frames_unused"],
            "series": sorted(results),
            "settings": {
                "dt_ps": dt_ps,
                "max_lag_ps": args.max_lag_ps,
                "n_blocks": args.n_blocks,
                "block_frames": meta["block_frames"],
                "temperature_K": args.temperature_K,
                "window": "hann",
                "pad": 4,
                "chunk_frames": args.chunk_frames,
            },
            "models": provenance,
            "r_cut_nm": r_cut,
            "r_cut_nm_per_species": cuts or None,
            "r_cut_how": how or None,
            "carbonyl_species": carbonyl,
            "split_sites": {
                name: ":".join([name, el, *([] if b is None else [str(b)])])
                for name, (el, b) in sites.items()
            }
            or None,
            "membership": meta["membership"],
            "skipped_species": meta["skipped_species"],
            "unused_models": meta["unused_models"],
            "table": f"{args.out_prefix}-raman.tsv" if args.out_prefix else None,
            "notes": notes,
        },
        sys.stdout,
        indent=1,
    )
    print()
    return 0


def _viscosity_time_decomposition(args, ap: argparse.ArgumentParser) -> int:
    """`viscosity --method time-decomposition`: V-1's method over several runs, T_com-gated."""
    if args.segment_ps is None:
        ap.error("--method time-decomposition needs --segment-ps")
    if args.max_lag_ps is not None:
        ap.error("--max-lag-ps is for the block method; the time decomposition integrates to "
                 f"{TimeDecomposition.max_lag_fraction:g} of a segment")  # fmt: skip
    if not args.t_com_report_only and len(args.trajectory) != len(args.thermo):
        ap.error(f"give one --trajectory per thermo table ({len(args.thermo)}, in the same "
                 "order) for ADR 0020's T_com check, or --t-com-report-only")  # fmt: skip
    runs = []
    for path in args.thermo:
        t, p, volume = read_tensor(path)
        runs.append(ShearRun(path, t, shear_components(p), volume))
    checks = {path: t_com_check(traj, args.temperature_K, args.skip_ps)
              for path, traj in zip(args.thermo, args.trajectory, strict=False)}  # fmt: skip
    settings = TimeDecomposition(n_boot=args.bootstrap, seed=args.seed)
    out = viscosity_time_decomposition(runs, args.temperature_K, skip_ps=args.skip_ps,
                                       segment_ps=args.segment_ps, checks=checks,
                                       t_com_report_only=args.t_com_report_only,
                                       settings=settings)  # fmt: skip
    out.update({"thermo": args.thermo, "trajectories": args.trajectory})
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ucmd-analyze", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transport")
    sm = sub.add_parser("stefan-maxwell", help="Onsager matrix of all species, Stefan–Maxwell Đ_ij")
    df = sub.add_parser("diffusion", help="self-diffusion of neutral species, e.g. pure water")
    r = sub.add_parser("rdf")
    d = sub.add_parser("density")
    cl = sub.add_parser("clusters")
    sh = sub.add_parser("shell")
    rs = sub.add_parser("residence")
    di = sub.add_parser("dielectric", help="static ε from dipole fluctuations (A7)")
    hv = sub.add_parser("hvap", help="enthalpy of vaporization from two thermo tables (A5)")
    gk = sub.add_parser("onsager-gk", help="Green–Kubo check of L_ij (needs H5MD velocities)")
    td = sub.add_parser("tdf", help="thermodynamic factor from structure factors (A1.7)")
    vi = sub.add_parser("viscosity", help="Green–Kubo shear viscosity from a thermo table (A6)")
    vi.add_argument("thermo", nargs="+",
                    help="thermo table(s) with the pressure-tensor columns (spec 0.1.1); several "
                         "(one per run) for --method time-decomposition")  # fmt: skip
    vi.add_argument("--temperature-K", type=float, required=True, help="T0, not the target")
    vi.add_argument("--skip-ps", type=float, default=0.0,
                    help="blocks: rows with time_ps ≥ this; time-decomposition: from each "
                         "table's first row")  # fmt: skip
    vi.add_argument(
        "--method",
        choices=["blocks", "time-decomposition"],
        default="blocks",
        help="blocks (A6, the default) or V-1's time decomposition (Zhang 2015)",
    )
    vi.add_argument("--max-lag-ps", type=float, default=None, help="blocks: default 5")
    vi.add_argument("--blocks", type=int, default=5, help="blocks")
    vi.add_argument("--segment-ps", type=float, help="time-decomposition: segment length")
    vi.add_argument("--trajectory", action="append", default=[],
                    help="time-decomposition: one H5MD file with velocities per table, in the "
                         "same order, for ADR 0020's T_com check; a run that fails it is left "
                         "out")  # fmt: skip
    vi.add_argument(
        "--t-com-report-only",
        action="store_true",
        help="time-decomposition: every run enters; the check is only reported",
    )
    vi.add_argument("--bootstrap", type=int, default=TimeDecomposition.n_boot,
                    help="time-decomposition: bootstrap resamples")  # fmt: skip
    vi.add_argument("--seed", type=int, default=TimeDecomposition.seed,
                    help="time-decomposition: seed of the bootstrap")  # fmt: skip
    tc = sub.add_parser("t-com", help="ADR 0020's check: molecule-centre temperature")
    tc.add_argument("trajectory", help="H5MD trajectory with velocities")
    tc.add_argument("--temperature-K", type=float, required=True, help="T0, not the target")
    tc.add_argument("--skip-ps", type=float, default=0.0, help="from the first velocity frame")
    dh = sub.add_parser("dt-half", help="ADR 0020's ΔT_half from forces, thermostat targets")
    dh.add_argument("trajectory", nargs="+", help="H5MD trajectories with forces (pooled)")
    dh.add_argument("--timestep-fs", type=float, required=True)
    dh.add_argument("--temperature-K", type=float, required=True, help="T0")
    dh.add_argument("--skip-ps", type=float, default=0.0, help="from the first force frame")
    spc = sub.add_parser("spectra", help="VDOS and IR spectrum from H5MD velocities (A9)")
    spc.add_argument("trajectory")
    spc.add_argument("--temperature-K", type=float, required=True)
    spc.add_argument("--vdos-group", action="append", default=None, metavar="G",
                     help="species name or MOLECULE:ELEMENT[:BONDS]; repeatable "
                          "(default: 'all' plus one per species)")  # fmt: skip
    spc.add_argument("--neutral-only", action="store_true",
                     help="restrict the IR current to neutral molecule types")  # fmt: skip
    spc.add_argument("--window", choices=["hann", "none"], default="hann")
    spc.add_argument("--n-blocks", type=int, default=5)
    spc.add_argument("--max-lag-ps", type=float, default=None,
                     help="default: half the block length")  # fmt: skip
    spc.add_argument("--chunk-frames", type=int, default=1000,
                     help="frames read at a time; results do not depend on it")  # fmt: skip
    spc.add_argument("--out-prefix", help="writes <prefix>-ir.tsv and <prefix>-vdos.tsv")
    for p in (t, df, r, d, cl, sh, rs, di, gk, td, sm):
        p.add_argument("trajectory")
        p.add_argument("--skip-ps", type=float, default=0.0)
    t.add_argument("--temperature-K", type=float, required=True)
    t.add_argument("--cation", default="Li")
    t.add_argument("--anion", default="PF6")
    t.add_argument("--blocks", type=int, default=5)
    t.add_argument("--fit", type=float, nargs=2, default=(0.1, 0.5))
    t.add_argument("--charges", choices=["formal", "scaled"], default="formal")
    t.add_argument("--viscosity-mPa-s", type=float, default=None,
                   help="adds Yeh–Hummer-corrected D; record the source of η")  # fmt: skip
    t.add_argument("--nu-e-cm3-per-mol", type=float, default=None,
                   help="partial molar volume of the salt: adds t₊ (and, with --tdf, D±) in "
                        "the VOL frame (record its source)")  # fmt: skip
    t.add_argument("--nu-e-err-cm3-per-mol", type=float, default=None,
                   help="its error; needs --nu-e-cm3-per-mol")  # fmt: skip
    t.add_argument("--tdf", type=float, default=None,
                   help="thermodynamic factor 1 + dln f±/dln c (molarity basis, TDF_newman of "
                        "`ucmd-analyze tdf`): adds the salt diffusion coefficient D± (SOL "
                        "frame; VOL too with --nu-e-cm3-per-mol)")  # fmt: skip
    td.add_argument("--cation", default="Li")
    td.add_argument("--anion", default="PF6")
    td.add_argument("--k-max-per-nm", type=float, required=True,
                    help="largest k of the fit; scan it, the limit must not move")  # fmt: skip
    td.add_argument("--form", choices=["matrix", "scalar", "coulomb"], default="matrix")
    td.add_argument("--blocks", type=int, default=5)
    gk.add_argument("--temperature-K", type=float, required=True)
    gk.add_argument("--cation", default="Li")
    gk.add_argument("--anion", default="PF6")
    gk.add_argument("--plateau-ps", type=float, nargs=2, required=True, metavar=("LO", "HI"),
                    help="window of the running integral, fixed before the comparison")  # fmt: skip
    gk.add_argument("--max-lag-ps", type=float, required=True)
    gk.add_argument("--blocks", type=int, default=5)
    gk.add_argument("--fit", type=float, nargs=2, default=(0.1, 0.5), help="Einstein fit window")
    gk.add_argument("--charges", choices=["formal", "scaled"], default="formal")
    sm.add_argument("--temperature-K", type=float, required=True)
    sm.add_argument("--blocks", type=int, default=5)
    sm.add_argument(
        "--merge",
        action="append",
        metavar="NAME=A,B,...",
        default=[],
        help="one pseudo-species of those species, e.g. solvent=EC,DMC,EMC,VC",
    )
    sm.add_argument("--fit", type=float, nargs=2, default=(0.1, 0.5))
    df.add_argument("--temperature-K", type=float, required=True)
    df.add_argument("--species", help="comma-separated molecule types (default: all)")
    df.add_argument("--blocks", type=int, default=5)
    df.add_argument("--fit", type=float, nargs=2, default=(0.1, 0.5))
    df.add_argument("--viscosity-mPa-s", type=float, default=None,
                    help="adds Yeh–Hummer-corrected D; record the source of η")  # fmt: skip
    r.add_argument("--a", required=True)
    r.add_argument("--b", required=True)
    r.add_argument("--r-max-nm", type=float, default=1.0)
    r.add_argument("--bins", type=int, default=200)
    for p in (cl, rs):
        p.add_argument("--r-cut-nm", default="auto")
    for p in (cl, sh, rs):
        p.add_argument("--blocks", type=int, default=5)
    cl.add_argument("--cation", default="Li:Li")
    cl.add_argument("--anion", default="PF6:P")
    sh.add_argument("--a", default="Li:Li")
    sh.add_argument("--b", action="append", required=True)
    sh.add_argument("--r-cut-nm", action="append", help="one per --b, or auto (default)")
    rs.add_argument("--a", default="Li:Li")
    rs.add_argument("--b", required=True)
    rs.add_argument("--tstar-ps", type=float, default=0.0)
    di.add_argument("--temperature-K", type=float, required=True)
    di.add_argument("--molecules", help="comma-separated neutral molecule types (default: all)")
    di.add_argument("--blocks", type=int, default=5)
    hv.add_argument("--liquid", required=True, help="thermo table of the liquid run")
    hv.add_argument("--molecules", type=int, required=True, help="molecules in the liquid box")
    hv.add_argument("--gas", required=True, help="thermo table of one molecule alone")
    hv.add_argument("--temperature-K", type=float, required=True)
    hv.add_argument("--skip-ps", type=float, default=0.0, help="skipped in both tables")
    hv.add_argument("--blocks", type=int, default=5)
    ra = sub.add_parser("raman", help="Raman spectra from QM polarizability models (A10)")
    ra.add_argument("trajectory")
    ra.add_argument("--model", action="append", required=True, metavar="SPECIES=PATH",
                    help="one NPZ model file (tools/qm) per modelled molecule type")  # fmt: skip
    ra.add_argument("--temperature-K", type=float, required=True)
    ra.add_argument("--max-lag-ps", type=float, default=5.0)
    ra.add_argument("--n-blocks", type=int, default=5)
    ra.add_argument(
        "--r-cut-nm",
        action="append",
        default=None,
        metavar="auto|NM|SPECIES=auto|NM",
        help="bound/free split of carbonyl species against Li, membership fixed per block: one "
        "value for all carbonyl species (auto: first minimum of the pooled g(Li–O)), or "
        "SPECIES=VALUE once per carbonyl species (auto: that species' own g(Li–O))",
    )
    ra.add_argument(
        "--split-site",
        action="append",
        default=None,
        metavar="SPECIES:ELEMENT[:BONDS]",
        help="also split a non-carbonyl species by this contact site, e.g. PF6:P for contact "
        "pairs with Li (G2's rule); needs --r-cut-nm SPECIES=NM, a number",
    )
    ra.add_argument("--cation", default="Li")
    ra.add_argument(
        "--chunk-frames",
        type=int,
        default=5000,
        help="frames read at a time; kept in memory: the α(t) series and, for one block, the "
        "per-molecule α of the bound/free species",
    )
    ra.add_argument("--out-prefix", default=None,
                    help="writes PREFIX-raman.tsv in the ucmd-table format")  # fmt: skip
    args = ap.parse_args(argv)
    if args.command == "transport":
        if args.nu_e_err_cm3_per_mol is not None and args.nu_e_cm3_per_mol is None:
            ap.error("--nu-e-err-cm3-per-mol needs --nu-e-cm3-per-mol")
    if args.command == "viscosity" and args.method == "time-decomposition":
        return _viscosity_time_decomposition(args, ap)
    if args.command == "viscosity":
        if len(args.thermo) != 1:
            ap.error("the block method takes one thermo table; several runs need "
                     "--method time-decomposition")  # fmt: skip
        if args.segment_ps is not None or args.trajectory or args.t_com_report_only:
            ap.error("--segment-ps, --trajectory and --t-com-report-only belong to "
                     "--method time-decomposition")  # fmt: skip
        t, p, volume = read_tensor(args.thermo[0], args.skip_ps)
        max_lag = 5.0 if args.max_lag_ps is None else args.max_lag_ps
        out = green_kubo(shear_components(p), interval_ps(t), volume, args.temperature_K,
                         n_blocks=args.blocks, max_lag_ps=max_lag)  # fmt: skip
        eta = out["viscosity_Pa_s"]
        out["viscosity_mPa_s"] = {"mean": eta["mean"] * 1e3, "sem": eta["sem"] * 1e3}
        out.update({"thermo": args.thermo[0], "skip_ps": args.skip_ps})
        json.dump(out, sys.stdout, indent=1)
        print()
        return 0
    if args.command == "t-com":
        out = t_com_check(args.trajectory, args.temperature_K, args.skip_ps)
        out.update({"trajectory": args.trajectory, "T0_K": args.temperature_K,
                    "skip_ps": args.skip_ps})  # fmt: skip
        json.dump(out, sys.stdout, indent=1)
        print()
        return 0
    if args.command == "dt-half":
        out = delta_t_half(args.trajectory, args.timestep_fs, args.skip_ps)
        targets = thermostat_targets(args.temperature_K, out["dT_half_K"])
        out.update({"trajectories": args.trajectory, "T0_K": args.temperature_K,
                    "targets": targets})  # fmt: skip
        json.dump(out, sys.stdout, indent=1)
        print()
        return 0
    if args.command == "hvap":
        out = hvap(potential_series(args.liquid, args.skip_ps), args.molecules,
                   potential_series(args.gas, args.skip_ps), args.temperature_K,
                   n_blocks=args.blocks)  # fmt: skip
        out.update({"liquid": args.liquid, "gas": args.gas, "skip_ps": args.skip_ps})
        json.dump(out, sys.stdout, indent=1)
        print()
        return 0
    if args.command == "spectra":
        result = spectra_from_h5md(args.trajectory, args.temperature_K,
                                   vdos_groups=args.vdos_group, neutral_only=args.neutral_only,
                                   max_lag_ps=args.max_lag_ps, n_blocks=args.n_blocks,
                                   window=args.window, chunk_frames=args.chunk_frames)  # fmt: skip
        out = {
            "meta": result["meta"],
            "ir_series": ["full", *(f"self:{n}" for n in result["meta"]["ir_species"]), "cross"],
            "vdos_groups": list(result["vdos"]),
            "notes": result["ir"]["notes"],
        }
        if args.out_prefix:
            out["tables"] = [str(p) for p in write_tables(args.out_prefix, result)]
        json.dump(out, sys.stdout, indent=1)
        print()
        return 0
    if args.command == "raman":
        return _raman(args, ap)
    vel = args.command == "onsager-gk"
    traj = read_h5md(args.trajectory, velocities=vel)
    k = _skip(traj, args.skip_ps)
    if k:
        traj = read_h5md(args.trajectory, start=k, velocities=vel)
    if args.command == "transport":
        out = transport(
            traj, args.temperature_K, args.cation, args.anion, n_blocks=args.blocks,
            window=FitWindow(*args.fit), charges=args.charges,
            viscosity_Pa_s=None if args.viscosity_mPa_s is None else args.viscosity_mPa_s * 1e-3,
            nu_e_cm3_per_mol=args.nu_e_cm3_per_mol,
            nu_e_err_cm3_per_mol=args.nu_e_err_cm3_per_mol,
            keep_blocks=args.tdf is not None,
        )  # fmt: skip
        if args.tdf is not None:
            out["salt_diffusion"] = salt_diffusion_from_transport(out, args.tdf)
            del out["_blocks"]
    elif args.command == "stefan-maxwell":
        merge = {k: v.split(",") for k, v in (m.split("=", 1) for m in args.merge)}
        out = stefan_maxwell(traj, args.temperature_K, merge=merge, n_blocks=args.blocks,
                             window=FitWindow(*args.fit))  # fmt: skip
        out.update({"trajectory": args.trajectory, "skip_ps": args.skip_ps})
    elif args.command == "onsager-gk":
        out = onsager_green_kubo(
            traj, args.temperature_K, args.cation, args.anion, plateau_ps=tuple(args.plateau_ps),
            max_lag_ps=args.max_lag_ps, n_blocks=args.blocks, window=FitWindow(*args.fit),
            charges=args.charges,
        )  # fmt: skip
        out.update({"trajectory": args.trajectory, "skip_ps": args.skip_ps})
    elif args.command == "tdf":
        out = thermodynamic_factor(traj, args.cation, args.anion, k_max_nm=args.k_max_per_nm,
                                   n_blocks=args.blocks, form=args.form)  # fmt: skip
        out.update({"trajectory": args.trajectory, "skip_ps": args.skip_ps})
    elif args.command == "diffusion":
        out = diffusion(
            traj, args.temperature_K, species=args.species.split(",") if args.species else None,
            n_blocks=args.blocks, window=FitWindow(*args.fit),
            viscosity_Pa_s=None if args.viscosity_mPa_s is None else args.viscosity_mPa_s * 1e-3,
        )  # fmt: skip
    elif args.command == "rdf":
        a, b = _group(traj.system, args.a), _group(traj.system, args.b)
        rr, g = rdf(traj.positions_nm, traj.boxes_nm, a, b, r_max_nm=args.r_max_nm,
                    bins=args.bins)  # fmt: skip
        rho_b = len(b) / float(traj.volumes_nm3().mean())
        n, r_cut = coordination(rr, g, rho_b)
        out = {"a": args.a, "b": args.b, "n_a": len(a), "n_b": len(b), "frames": len(traj),
               "first_peak_nm": float(rr[np.argmax(g)]), "g_max": float(g.max()),
               "coordination_number": n, "r_cut_nm": r_cut,
               "r_nm": rr.round(5).tolist(), "g": g.round(5).tolist()}  # fmt: skip
    elif args.command == "clusters":
        a, b = _group(traj.system, args.cation), _group(traj.system, args.anion)
        r_cut = _r_cut(traj, a, b, args.r_cut_nm)
        out = clusters_with_blocks(contacts(traj.positions_nm, traj.boxes_nm, a, b, r_cut),
                                   args.blocks)  # fmt: skip
        out.update({"cation": args.cation, "anion": args.anion, "r_cut_nm": r_cut,
                    "frames": len(traj)})  # fmt: skip
    elif args.command == "shell":
        a = _group(traj.system, args.a)
        cuts = args.r_cut_nm or ["auto"] * len(args.b)
        if len(cuts) != len(args.b):
            ap.error("give --r-cut-nm once per --b, or not at all")
        per, used = {}, {}
        for spec, cut in zip(args.b, cuts, strict=True):
            b = _group(traj.system, spec)
            used[spec] = _r_cut(traj, a, b, cut)
            per[spec] = contacts(traj.positions_nm, traj.boxes_nm, a, b, used[spec])
        out = shell_composition(per)
        out.update({"a": args.a, "r_cut_nm": used, "frames": len(traj)})
    elif args.command == "dielectric":
        types = args.molecules.split(",") if args.molecules else None
        out = dielectric(traj, args.temperature_K, molecule_types=types, blocks=args.blocks)
    elif args.command == "residence":
        a, b = _group(traj.system, args.a), _group(traj.system, args.b)
        r_cut = _r_cut(traj, a, b, args.r_cut_nm)
        dt = float(np.diff(traj.times_ps).mean())
        out = with_blocks(contacts(traj.positions_nm, traj.boxes_nm, a, b, r_cut), dt,
                          args.blocks, tstar_ps=args.tstar_ps)  # fmt: skip
        out.update({"a": args.a, "b": args.b, "r_cut_nm": r_cut, "frames": len(traj),
                    "frame_interval_ps": dt})  # fmt: skip
    else:
        mass_g = traj.system.total_mass_amu() * c.AMU_IN_G
        rho = mass_g / (traj.volumes_nm3() * c.NM3_IN_CM3)
        values = [rho[s].mean() for s in blocks(len(rho), 5)]
        mean, sem = mean_sem(values)
        out = {"density_g_cm3": {"mean": mean, "sem": sem}, "frames": len(traj)}
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
