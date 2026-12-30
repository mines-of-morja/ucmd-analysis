# Time-decomposition Green–Kubo viscosity: regression against a study's published numbers

The library's `viscosity_time_decomposition` (and `ucmd-analyze viscosity --method
time-decomposition`) ports V-1's analysis (UnitcellMD `studies/2026-11-28_v1-viscosity-gk/analyze.py`,
design `docs/design/V-1-viscosity-gpu.md` §7): the time-decomposition plateau rule of Zhang, Otani,
Maginn, J. Chem. Theory Comput. 11, 3537 (2015), the bootstrap error, the model-free value
η̄(t_cut/2) and ADR 0020's T_com rule (#119). The code was written anew from the description; this
report checks that it gives the published numbers.

## Verdict: reproduced

**Reference:** UnitcellMD `studies/2026-12-16_gruber-vc-viscosity-gk-T/result/viscosity_t_com_gated.json`
(commit 7ca4148), M1 Gruber electrolyte, 12 975 atoms, three runs per temperature, tensor every
3 fs. Its run data (`thermo.tsv`, `trajectory.h5`) are on the Linux disk, read only, and not listed
in `UNREADABLE-2026-12-12.tsv`.

| T | runs used (published = ours) | η published, mPa s | A: study's lag rule, max. relative difference | B: library defaults, η ± SD | B, max. relative difference |
|---|---|---|---|---|---|
| 0 °C | s1, s2, s3 | 22.147350016718633 ± 3.2813 | 4.2·10⁻¹⁶ | 22.1474 ± 3.2813 | 4.7·10⁻¹² |
| 25 °C | s1, s3 (s2 left out by T_com, as published) | 7.206820052269742 ± 1.4412 | 3.7·10⁻¹⁶ | 7.2068 ± 1.4412 | 3.8·10⁻¹⁴ |
| 45 °C | s1, s2, s3 | 4.831028032207249 ± 0.5532 | 1.2·10⁻¹⁵ | 4.8311 ± 0.5544 | 2.2·10⁻³ (the SD; η 1.0·10⁻⁵) |

"Max. relative difference" is over η, its bootstrap SD, t_cut, b, the segment count, the model-free
value and the four fit parameters. **T_com:** the library's `t_com_check` gives every published
T_com, SE and verdict of the nine runs to the last digit, including T25_s2's failure
(297.607 ± 0.227 K, −0.543 K from T₀).

- **A** builds the curves with the study's interval (median of the row differences) and window,
  int(0.4 · segment/dt) + 1 lags, and then calls the library's `time_decomposition`. It tests the
  port of the method alone: agreement to rounding.
- **B** is the library end to end. Two choices differ from the study on purpose:
  - the interval is the mean of `interval_ps` (ucmd-analysis #26), not the median;
  - the window has round(0.4 · segment/dt) + 1 lags. The study's int() truncated 0.4 · 300/0.003 =
    39 999.999… to 39 999, so its window ended one row short, at 119.997 ps instead of 120.000 ps.
  At 0 and 25 °C t_cut is set by σ(t) inside the window, so only the interval matters (10⁻¹²). At
  45 °C t_cut is the window's end, 120.000 against 119.997 ps. That moves η by 1·10⁻⁵ and the
  bootstrap SD by 0.2 %, far inside the SD of 11 %.

## Synthetic tests (`tests/test_viscosity_time_decomposition.py`)

- Maxwell fluid (Ornstein–Uhlenbeck stress, η = 3 mPa s, τ = 1 ps), 4 runs, 20 segments of 100 ps:
  η within 15 % and 3 SD of 3, model-free value within 3 SE, not a lower bound.
- One run split into two seeds at a segment boundary gives the same segments and identical η, SD
  and t_cut; swapping the runs leaves η unchanged to 10⁻¹².
- Three independent seeds: each single-seed η lies within 3 of its SD of the pooled η, and the pooled
  SD is smaller than the mean single-seed SD.
- τ = 20 ps against a 20 ps window: flagged as a lower bound.
- The estimator against its definition (uncentred mean of lagged products, trapezoid), the power
  law and two exponentials against exact curves, and the vectorized fit against a plain
  least-squares loop over the τ grid (to 10⁻¹⁰ in η, the same τ pair).
- The T_com rule: a failed or missing check leaves the run out (the result equals that of the
  other runs alone); report-only is an explicit opt-in.

## Commands

From the ucmd-analysis root, with `$UCMD_RUNS` the run folder on the Linux disk and the UnitcellMD
checkout one level up (about 20 s per temperature):

    for tag in T0 T25 T45; do
      HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH=src .venv/bin/python validation/v1-time-decomposition/regress.py \
        --runs "$UCMD_RUNS/2026-12-16_gruber-vc-viscosity-gk-T/runs" \
        --published ../studies/2026-12-16_gruber-vc-viscosity-gk-T/result/viscosity_t_com_gated.json \
        --tag $tag --out regress-$tag.json
    done

Run 2026-12-30 with ucmd-analysis at 16a0fa1 plus this change, Python 3.13.5, NumPy 2.5.5, h5py 3.16.0.
The output JSON files are not kept in git; the table above is copied from them.
