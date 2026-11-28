# P12-A science-derived calibration requirements (registered 2026-11-28)

Registered **before** any result of the FMPE budget sweep
(`$SCRATCH/abacus/p12a_fmpe_sweep_*`) was read and before any Paper 2 access to
the sealed phases ph018/ph019. This document adds requirements. It does not replace
or reinterpret the locked development gate: that gate's SBC-shape failure stays on
record (`SCIENCE_LOG.md`, 2026-11-28).

## Why

The locked SBC-shape gate (unweighted KS p > 0.01 on increment-coordinate ranks)
is a significance test. The error it tolerates is about 1.63/√n in KS distance:
0.010 at 25,000 rows, 0.036 at 2,000. Ranks of nearby galaxies are correlated,
so the nominal p-values are anti-conservative. Every tested P12-A model has failed
it, including the historical z ≥ 0.15 model with no gap bias. It measures whether a
deviation is detectable, not whether it harms the science. The requirements below
tie each tolerance to a use of the VAC, so a pass or fail has a scientific meaning.

## Scientific anchors (external to the model being judged)

- **Property signal.** The CIGALE closure gives a knot-minus-void contrast in the
  low-sSFR fraction of +7.77 pp (16–84% spatial bootstrap [7.33, 8.35], half-width
  0.51 pp) and −0.205 dex in mean log sSFR, at matched mass and redshift. Steps
  between adjacent classes are about 2.6 pp (`~/GraphWeb_DESI/docs/p12a_cigale_environment_20260928.md`).
  Historical VAC, z ≥ 0.15. Used only as an order-of-magnitude anchor.
- **Eigenvalue scale.** Truth-only, natural-weighted, ph012+ph013, [0.01,0.55)
  (`p12a_development_table_62094904`). Truth SD and the smallest step in mean
  between adjacent T-Web classes:

| Coordinate | Truth SD | Smallest adjacent-class step |
|---|---:|---:|
| λ1 | 0.209 | 0.046 |
| λ2 | 0.264 | 0.108 |
| λ3 | 0.325 | 0.273 |
| λ2−λ1 | 0.192 | 0.062 |
| λ3−λ2 | 0.161 | 0.042 |

## Requirements

Each requirement is evaluated separately on each evaluation phase, natural-weighted,
with the deployment's frozen width correction.

| ID | VAC use protected | Requirement | Rationale |
|---|---|---|---|
| **R1** | Per-galaxy T-Web class probabilities, and posterior-weighted class contrasts | For each class: mean predicted probability minus true fraction ≤ 2 pp in magnitude, **and** 10-bin expected calibration error ≤ 0.02 | Up to ~2% of galaxies mis-assigned changes a class contrast Δ by ≲ 2fΔ ≈ 0.3 pp on the 7.8 pp anchor. That is below the anchor's 0.51 pp half-width. |
| **R2** | Absolute continuous values (uniform offset) | \|mean posterior-mean − truth\| ≤ 0.1 × truth SD for λ1, λ2, λ3, λ2−λ1, λ3−λ2 (0.021 / 0.026 / 0.032 / 0.019 / 0.016) | A uniform offset cancels in comparisons between subsamples. Its main effect is on the class threshold at 0.2, which R1 already protects. This only bounds absolute values. |
| **R3** | Continuous environment trends between galaxy subsamples at fixed mass and redshift | For each coordinate, max − min of the mean bias across bins of every conditioning observable is ≤ 0.2 × the smallest adjacent-class step (λ1 0.009, λ2 0.022, λ3 0.055, λ2−λ1 0.012, λ3−λ2 0.008). Bins: quartiles of each of the three encoder eigenvalue predictions, of log selection density and of boundary distance; the four redshift shells; the two caps. | For a calibrated posterior, the mean bias is zero inside any bin defined by the data it conditions on, so this is a fair test. Bins defined by truth are not, because of shrinkage. A spurious shift of 0.2 class steps between subsamples is about 0.5 pp on the property anchor, equal to its half-width. Galaxy properties enter a trend only through these observables. |
| **R4** | Per-galaxy uncertainty intervals | Marginal 68/90% coverage within ±0.03, and shell-conditioned 68% coverage within ±0.06, for λ1, λ2, λ3 | Unchanged tolerance gates from the locked protocol. |
| **R5** | Point accuracy | Posterior-mean R²(λ1) ≥ encoder R²(λ1) − 0.02 | Unchanged from the locked protocol. |

**Always reported, never decisive.** For each increment coordinate: KS distance and
p-value, mean rank with spatial- or phase-block bootstrap intervals, and TARP with
the existing 0.05 tolerance. The paper shows rank histograms alongside the R1–R3
numbers.

**Uses the VAC does not support.** These hold whatever the requirements say:
- stacking per-galaxy posteriors into population eigenvalue PDFs;
- absolute anisotropy distributions;
- treating redshift trends as tidal-field evolution (labels come from a fixed z=0.2 snapshot);
- claiming calibration on DESI itself.

## Where the requirements apply

1. **Budget sweep (supplementary to its frozen rule).** Holdback sets A and B, width
   correction of 1. This is the only stage evaluated on holdback rows rather than
   evaluation phases. R1–R5 are computed for every checkpoint, with conditioning-observable
   bins as above and 20-phase bootstrap intervals. A recipe is adopted if every seed
   meets R1–R5 on both sets; among those, the lowest mean maximum KS distance wins, and
   ties go to fewer updates. The frozen rule (maximum KS ≤ 0.010) is still evaluated
   and reported unchanged.
2. **Development.** The width correction is fitted on ph006. R1–R5 are evaluated on
   ph012 and ph013 for each candidate deployment (full encoder or fold deployment ×
   current or adopted estimator), the current production configuration included.
   These phases have already been seen, so this is development evidence, not confirmation.
3. **Sealed ph018/ph019.** One deployment is frozen beforehand, and both phases are opened
   once. "Meets the VAC science requirements" may be claimed only if R1–R5 hold on both
   sealed phases. No retuning afterwards.

## Disclosure

The author had already seen, on ph012/013 with the current seed-42 full-encoder
configuration, the class-fraction errors (≤ 1.61 pp), class calibration errors (≤ 0.016),
the λ3−λ2 mean bias (+0.0090 / +0.0096) and the λ3−λ2 bias across quartiles of the
encoder's λ1 prediction (range 0.0035 / 0.0053). The thresholds are taken from the
external anchors above, not tuned to those values, but they were written with
knowledge of them. The remaining coordinates and bins of R2 and R3 had not been examined.
