# CONTEXT.md — Illustris Live State Dashboard

**Last Modified:** 2026-12-26 (Paper II quenching).
Scientific results and their limitations are in `SCIENCE_LOG.md`. Operational receipts are in `RUN_LOG.md`.

---

## 1. Active Deliverables & Scope

- **Survey sampling.** P12 staged/joint tests are separate from the completed regional CFM stress test. [P12 plan](docs/handoff_p12_sampling_20261202.txt).

- **Shear.** Directional signal detected; direct P12-A ablation outstanding.

- **BGS mock selection.** Inputs: AbacusSummit SecondGen BGS CutSky v0.1 / DA2 Kibo AltMTL; truth at each galaxy's real-space position. Bright parent undersupplies high z; Jade ph006 DA2 replay has a high-z excess and mid-z deficit. [Inventory](docs/figures/cutsky_parent_nz_20261130/manifest.json).
- **Paper 2 — per-galaxy VAC for DR2 Loa BGS_BRIGHT.** The corrected v2 catalogue was produced and checked. Strict simulation-based calibration failed on both blind phases, and the shell-mean bias gate R3 failed on ph019. Retain v1 and disclose the high-redshift limitation with v2. Keep mass-complete Fig. 11 separate from the magnitude-selected SDSS comparison. Quenched fractions depend strongly on CIGALE labels.
- **Paper 3 (Separate / Experimental — Coherent 3D Field-Level Posterior via CFM):**
  - **Sampler claim:** Overlapping windows update one coarse and one conditional fine canvas per cap. Same-cell agreement is enforced, not a calibration result. Joint draws retain short-range filament association lost by independent resampling; held-out results do not show consistent superiority to a matched spatial rank template. See the [sampler interpretation](SCIENCE_LOG.md#2026-11-28--paper-iii-what-the-shared-canvas-sampler-guarantees).
  - Two-stage coarse + fine 3D Conditional Flow Matching over full survey caps ($0.01 \le z < 0.55$). Not a dependency for Paper 2.
  - **Current stage:** Frozen model scored on both blind phases (128 draws); better single-cell density, eigenvalue and class forecasts than the matched count baseline on each phase. Low-z density intervals remain cautious. The matched-rank spatial follow-up is complete. Current venue decision is an astronomy journal and a non-archival ML workshop.

---

## 2. Claim & Provenance Table

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Quenched fractions, CG_15 and CG_5 | fixed CG_15 masses and galaxy web | Loa both caps | [0.0434,0.1175] | [paired](docs/evidence/loa_quenching_20261226/paired.csv) |
| Residual shear R² v2 0.701/0.693 vs counts 0.086/0.079 | post-hoc matched, both caps | ph018/019 | [0.01,0.55) | $SCRATCH/abacus/shear_63360604/scores.json |
| Residual shear ΔR² +0.154/+0.157 | post-hoc trees, original vs scrambled | ph018/019 | [0.01,0.55) | $SCRATCH/abacus/shear_63364291/geometry.json |
| Density fair CRPS: training-like 0.223, equal-total 0.213, Loa-like 0.183 | matched regional sampling, 32 draws | Jade ph006 NGC interior | intervention [0.45,0.55) | [scores](docs/evidence/cfm_jade_ph006_ngc_scores32.json) |
| Macro λ₁ R², seed 42. Epoch 2: U-Net 0.5092, window 0.4562, large-kernel 0.4165. Epoch 3: U-Net 0.5666, window 0.5381 | Whole-phase development, equal phase and shell weights | ph006/012/013 | [0.01,0.55) | [scorecard](docs/evidence/p12/encoder_sweep_matched_20261129.json) (development_curves_20261130) |
| Assigned mock / catalogue counts: Loa 1.286, Matterhorn 1.110, Nevis 1.106 | assigned Bright, unweighted, same cap/sky mask 410405895931, pooled caps, catalogue-quality references | ph006 vs observed | [0.45,0.55) | [shells](docs/figures/jade_ph006_da2_20261130/shells.csv) |
| Bright parent / Loa counts in highest shell, v0 0.768, v0.1 0.704, archived v0.1 2.204, official v1 1.881 | observed-space parent r<19.5 / Loa quality25, pooled caps, identical NSIDE256 mask 410405895931, no extra native Y5 cut | ph000 and Loa | [0.45,0.55) | [shell counts](docs/figures/cutsky_parent_nz_20261130/shell_counts.csv) |
| Piat DA2 pre-assignment Bright counts cover Loa in every pooled bin of each tested phase. ph006 covers Loa, Matterhorn and Nevis separately in both caps. ph013 falls below pooled DR3 at 0.03≤z<0.04. | native Bright bit, RSDZ, same common mask, separate counts for each phase and reference | ph000/006/012/013 | [0.01,0.55), Δz=0.01 | [fine-bin checks](docs/figures/cutsky_parent_nz_20261130/fine_bin_checks.csv) |
| Loa v2 catalogue, 7,749,237 supported rows out of 7,813,715, 256 posterior draws per supported row | full catalogue FITS readback | Loa NGC/SGC | [0.01,0.55) | `$SCRATCH/graphweb_desi/catalogs/loa_v2_recovery_62254230/FULL_VAC_COMPLETE.json` |
| CFM fair CRPS improvement over matched count baseline, 19.3/23.6/20.7/27.1% for density and the three ordered tides | preregistered supported blind cells, both caps | ph018/019 | [0.01,0.55) | [blind readout](docs/evidence/lowz_cfm_blind_score_table.json) |
| Empirical CRPS of residual-rank CFM minus coherent CFM at one cell, −0.000072 / +0.000367 | frozen spatial follow-up, 16 equal-weight supported regions per phase, 20 matched members | ph018/019 | [0.01,0.55) | [spatial scores](docs/evidence/paper3_audit_20261128/all_phase_scores.csv) |

---

## 3. Frozen Contracts, Split Policy & Key Caveats

- **Shared phase policy (`configs/shared_phase_policy_20261027.json`):** Train `ph000–005, 007–011, 014–017, 020–024` (20); Dev/calibration `ph006, 012, 013` (3); Final test `ph018, 019` has been read out for both papers. Exclude both from tuning and from fresh confirmation claims.
- **Low-z bindings (`configs/lowz_retraining_binding_20261118.json`):** Supervision `0.01 ≤ z < 0.55`, positive-z context to `0.60`, matched-CIC selection/response, v2 own-galaxy `RA/DEC/Z_COSMO` labels (fixes legacy `HALO_INDEX` bug).
- **Material scientific caveats (carry into Paper 2 & 3):**
  1. All low-z CutSky labels currently derive from the **$z = 0.2$ Abacus snapshot** (not an evolving lightcone).
  2. Per-galaxy FMPE/NPE posteriors embed the Abacus training prior and are marginal, not spatially joint—do not stack them as population PDFs without hierarchical reweighting.
  3. T-Web is the potential Hessian ($R_7 = 7\ h^{-1}\mathrm{Mpc}$, $\lambda_{\mathrm{th}} = 0.2$), not V-Web velocity shear.

---

## 4. Next steps and blockers

1. **Mock selection.** ph006 Loa-era imaging/tile/AltMTL/HPmapcut comparison complete. Multiphase radial selection and spectroscopic success remain. Piat `forFA0.fits`–`forFA24.fits` are readable; private raw cutskies and official single-file v1 have distinct provenance. Producer links from targets to raw revisions remain outstanding.
2. **Loa/Paper 2.** Use the completed v2 product with its blind calibration limitations and the Abacus training prior documented. A future mock change needs new validation of the galaxy selection, positions, truth links and posterior transfer.
   Validate CIGALE sSFRs independently before interpreting high-mass trends.
   **Frozen P12-A sampling comparison:** All 29,921 cores written for 2,203,746 common rows, both caps, ph006/012/013. CPU scoring submitted: exact ID readback, matched/stale shell scores, and paired spatial-core bootstrap bands. Check phase completion receipts before claiming a result. [Protocol](configs/p12a_v2_sampling_replay_dec05.json).
3. **Paper 3.** Write with the frozen original; trained challenger not promoted. Blind mocks are primary validation; Loa (32 draws/cap) is an application. Jade improved under Loa-like sampling but undercovered; no general transfer claim. [Audit](docs/paper3_cfm_scientific_audit_20261128.md).

## Pending Ideas

- Test Fig. 11 sensitivity to CIGALE labels with its original mass cells and posterior weights.
- **Theory with Ofer & Krishna.** Compare volume-weighted tides and spectra to Gaussian predictions. [Pilot](docs/abacus_tidal_statistics_20261006.md) and `workflows/tidal_statistics/`. Keep separate from Paper 2. Observations need coherent fields or hierarchical reweighting.
- **Historical baselines & archival context:** See `docs/log_archive/CONTEXT_2026_pre_nov22.md` and `docs/log_archive/SCIENCE_LOG_2026_pre_nov.md`.
