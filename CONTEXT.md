# CONTEXT.md — Illustris Live State Dashboard

**Last Modified:** 2026-12-02 (survey sampling robustness and challenger handoffs).
Scientific results and their limitations are in `SCIENCE_LOG.md`. Operational receipts are in `RUN_LOG.md`.

---

## 1. Active Deliverables & Scope

- **Survey sampling.** P12-A and the coherent CFM expose observed counts to their encoders. Selection-induced bias is unmeasured. P12-A is the staged comparator. Jointly trained P12-B is the intended final per-galaxy model. Test both and the CFM on paired views. [CFM plan](docs/handoff_cfm_sampling_20261202.txt) · [P12 plan](docs/handoff_p12_sampling_20261202.txt).

- **Encoder comparison.** U-Net has four validated epochs, window attention three and large-kernel CNN two. LitePT-S and G-PATCH are training toward their first full-development validation. Compare matched learning curves through epoch 4 before interpreting the ranking.

- **Current focus — BGS mock selection.** Our phase galaxies come from DESI's pre-generated AbacusSummit SecondGen BGS CutSky v0.1. The observed training inputs come from the corresponding DA2 Kibo AltMTL products. We construct the matter T-Web labels at each galaxy’s real-space position and build the model inputs. The current Bright parent is already undersupplied at high redshift. A fresh chronological DA2 replay of Jade Piat’s ph006 targets retains a high-redshift Bright excess and undershoots the observed mid-redshift population. See the [parent inventory](docs/figures/cutsky_parent_nz_20261130/manifest.json).
- **Paper 2 — per-galaxy VAC for DR2 Loa BGS_BRIGHT.** The corrected v2 catalogue was produced and checked. Strict simulation-based calibration failed on both blind phases, and the shell-mean bias gate R3 failed on ph019. Retain v1 and disclose the high-redshift limitation with v2. The latest Loa quenching analysis finds a mass-dependent environmental contrast at fixed stellar mass. Details are in `SCIENCE_LOG.md`.
- **Paper 3 (Separate / Experimental — Coherent 3D Field-Level Posterior via CFM):**
  - **Sampler claim:** Overlapping windows update one coarse and one conditional fine canvas per cap. Same-cell agreement is enforced, not a calibration result. Joint draws retain short-range filament association lost by independent resampling; held-out results do not show consistent superiority to a matched spatial rank template. See the [sampler interpretation](SCIENCE_LOG.md#2026-11-28--paper-iii-what-the-shared-canvas-sampler-guarantees).
  - Two-stage coarse + fine 3D Conditional Flow Matching over full survey caps ($0.01 \le z < 0.55$). Not a dependency for Paper 2.
  - **Current stage:** Frozen model scored on both blind phases (128 draws); better single-cell density, eigenvalue and class forecasts than the matched count baseline on each phase. Low-z density intervals remain cautious. The matched-rank spatial follow-up is complete. Current venue decision is an astronomy journal and a non-archival ML workshop.

---

## 2. Claim & Provenance Table

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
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

1. **Mock selection.** ph006 has completed the Loa-era imaging, tile, AltMTL and HPmapcut comparison. Its radial selection still needs validation across phases and a redshift-dependent spectroscopic success model. Piat’s directory contains readable `forFA0.fits` through `forFA24.fits` with true and redshift-space positions, apparent magnitudes, halo IDs and target bits. The target files have July 14, 2026 modification dates. The private raw cutskies and the official single-file v1 release have distinct provenance. A producer record linking each target file to a raw revision remains outstanding.
2. **Loa/Paper 2.** Use the completed v2 product with its blind calibration limitations and the Abacus training prior documented. A future mock change needs new validation of the galaxy selection, positions, truth links and posterior transfer.
3. **Paper 3.** Frozen Loa: 32 draws/cap. [Audit](docs/paper3_cfm_scientific_audit_20261128.md). [Sampling challenger](docs/cfm_sampling_challenger_v1.md): paired CPU input pilot awaits approval.

## Pending Ideas

- **Candidate Theory Paper (with Ofer & Krishna):** Compare nonlinear volume-weighted Abacus ordered tidal-eigenvalue 1-point PDFs and auto/cross-power spectra against Gaussian predictions (Doroshkevich 1970; Lee & Shandarin 1998; Desjacques & Smith 2008). Existing pilot: `workflows/tidal_statistics/` & `docs/abacus_tidal_statistics_20261006.md` (`c000/ph000` $z=0.2$, $512^3$ integrated abs diff `0.428/0.343/0.355` vs `~0.001` Gaussian control). Keep cleanly separate from Paper 2 per-galaxy VAC; observational measurement requires coherent CFM fields or hierarchical reweighting, never stacked FMPE draws.
- **Historical baselines & archival context:** See `docs/log_archive/CONTEXT_2026_pre_nov22.md` and `docs/log_archive/SCIENCE_LOG_2026_pre_nov.md`.
