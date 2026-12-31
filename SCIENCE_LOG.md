# SCIENCE_LOG.md — Shared Science Log (Illustris ⇄ GraphWeb_DESI)

## 2026-12-31 — Orbital proxies, native host growth and DR1 BGS groups

metric | split_type | phase_set | z_range | artifact_id
---|---|---|---|---
Δ quenched pp: type + mass −1.135 ± 0.208; plus 3D radius −1.135 ± 0.207; plus growth instead −0.902 ± 0.224; both −0.903 ± 0.223 | 42,045 identical strict local rows, same target as halo null | dev 006/012/013 | supported [0.01,0.49) | docs/evidence/paper2_assembly/assembly_summary.csv
Δ quenched pp: observed −1.900 ± 0.124; type −0.771 ± 0.042; type + assigned mass −1.200 ± 0.062; plus projected radius −1.211 ± 0.060; plus speed −1.194 ± 0.062; observed minus orbit −0.705 ± 0.124 | identical 843,683 rows, spec, six group-blocked sky folds | Loa × BGS groups DR1 both caps | supported [0.01,0.49) | docs/evidence/paper2_assembly/groups_summary.csv
Δ quenched pp: close-neighbour prediction −0.871 ± 0.050 | same spec rows, folds and deletions | Loa × BGS groups DR1 | supported [0.01,0.49) | docs/evidence/paper2_assembly/near.csv

High minus low inferred shear, prior 242-cell target (luminosity, z, inferred density), CG15, 48 sky deletions. Exploratory. Using assembly_hosts.py, 69,148 development galaxy–host links via native periodic central x_L2com within 0.005 Mpc/h and cleaned mass tolerance 1e−5. Candidate satellites use prior raw central links with nearest matching periodic image within twice nominal R200m. No assumption of measured infall time for [statistically placed satellites](https://arxiv.org/pdf/2312.08792). assembly_test.py profiles the previous shear-blind fit adding ranks in phase, type and 0.1 dex host mass, neutral where missing: inward radius and/or N_mainprog(z=0.8)/N_total(z=0.2) (40,525 positive on strict rows). Host growth is not satellite accretion. Adding both shifts the prediction +0.232 ± 0.082 pp, away from Loa; same direction omitting each phase. Recent growth at z=0.5, high-resolution and fixed slopes in assembly_jk.csv. Not an exclusion of general assembly bias.

assembly_groups.py joins DR1 TARGETID (DESI spectrum, <1 arcsec and |Δz|/(1+z)<0.001); 913,718 matched, require spectroscopic central for spec. assembly_group_test.py fits held-out rates by luminosity and z, then type, assigned mass (0.4 dex), satellite projected separation/R200m and |Δv|/V200m, with 20 pseudo-observations from the previous level. Do not conflate radius with infall. Refit in each deletion. [Williams et al.](https://arxiv.org/abs/2610.20919) calibrate using quiescence-related information, so this is not a lensing measurement or independent halo truth. assembly_neighbours.py instead counts other Bright galaxies within projected comoving 1 Mpc/h and ±1000 km/s without using group predictors. All arms include luminosity and redshift. Spatial errors omit group systematics, selection and WebNet transfer. Residual is not evidence for direct shear causation. See assembly_plot.py and $SCRATCH/paper2_assembly_20261231/{comparison.pdf,links.csv,group_trace.csv,groups_jk.csv}.

## 2026-12-31 — How much of the shear contrast follows from halo demographics?

metric | split_type | phase_set | z_range | artifact_id
---|---|---|---|---
High minus low inferred shear, CG15 quenched fraction −2.223 ± 0.076 pp | strict common target, local thirds, 4,232,088 galaxies | Loa both caps | supported [0.01,0.49) | docs/evidence/paper2_halo_null/scores.csv strict local lum=0
Predicted Δ quenched, type −1.053 ± 0.254, type + mass −1.135 ± 0.208, SDSS shape −0.563 ± 0.102 pp | same target, local thirds, 42,045 identical mock galaxies | dev 006/012/013 both caps | supported [0.01,0.49) | same scores.csv, row hashes in audit.json
Observed minus type + mass −1.089 ± 0.221 pp; predicted/observed 0.510 ± 0.095 | matched target (not object pairs), local thirds, two independent sky jackknives | Loa and dev 006/012/013 | supported [0.01,0.49) | scores.csv and $SCRATCH/paper2_halo_null_20261231/contrast_jk.csv

Exploratory prediction of a known contrast. Same catalogue linkage, CG15 log sSFR < −11, brightness, inference and balancing as [halo comparison](workflows/paper_ii/halo_results.md). Reuse WebNet posterior mean density and shear; do not change tracer selection when assigning quenching. Fit without any shear labels: on full Bright samples profile a separate intercept per 0.5 mag × 0.04 redshift bin to match the Loa marginal rate; use mock weighted least squares over 603 overlapping density cells (Δd=0.2, ≥20 per catalogue) to fit a satellite logit offset and nonnegative central and satellite slopes in log host mass about 13. Type-only refits the offset without slopes. Density constrains aggregated rates; neither density nor shear enters an individual probability. External check uses [Zu & Mandelbaum Table 2](https://arxiv.org/pdf/1509.06758#page=10) halo red-fraction shapes with a free log hazard intercept per magnitude/redshift bin, not a direct sSFR calibration. Score expectations, not random binary labels, on the fixed 242-cell target. Refit and rerank deleting 48 regions per survey separately; add variances, keeping Loa calibration and contrast paired. Errors exclude model/selection transfer, support choice and halo occupation uncertainty.

On the primary key the fitted host prediction decomposes into −0.861 pp from changing satellite fraction, −0.043 from central masses and −0.231 from satellite masses. Allowing host mass after refitting changes the type-only prediction by just −0.082 ± 0.091 pp. Bright galaxies show the clearest shortfall. Using common physical cuts, wider support or omitting each development phase and refitting preserves the shortfall (checks.csv). A post-hoc linear program on those same mock rows permits −2.56 pp using two monotone mass curves constrained only by the mean rate, selected **using** shear; this is a feasibility bound, not an independent fit or evidence that those curves match density trends. The fitted models reproduce direction but not amplitude. This is neither a causal fraction nor rejection of all host explanations: aggregate density matching does not identify true central/satellite probabilities. Seek independent occupation, satellite history or group constraints. See workflows/paper_ii/halo_null*.py, halo_mix_bound.py and Scratch halo_null.pdf.

## 2026-12-31 — Conditional shear, luminosity and host demographics

metric | split_type | phase_set | z_range | artifact_id
---|---|---|---|---
Quenched high minus low: mass −2.186 pp, luminosity −2.250 pp, change −0.064 ± 0.074 pp | identical 2,247,685 CG15 rows, paired reranked sky deletions | Loa both caps | eligible [0.01,0.39) | paper2_halos_20261231/review/paired_loa.csv
Satellite high minus low: true −3.16 ± 0.40 pp, inferred −2.06 ± 0.47 pp | paired 59,655 rows, A/B | Abacus 006/012/013 pooled | eligible [0.01,0.55) | docs/evidence/paper2_halos_20261231/demographic_contrasts.csv
Substitute inferred density with true shear fixed: +2.23 ± 0.36 pp | same matched D−A | Abacus 006/012/013 pooled | eligible [0.01,0.55) | docs/evidence/paper2_halos_20261231/paired_inference.csv

The direction survives the change of observed control. In Abacus, changing satellite mix and lower satellite host masses both contribute. The central-only shift is small. Reconstructed density compresses the signal; satellite density residuals are negative on average. Phase-specific signs persist including the two previously opened checks. Comparison uses the v0.1 GAMA proxy, not identical passbands or stellar masses. Mock cells coarsened using development occupancy, prior calibration and snapshot caveats remain. [Assessment](workflows/paper_ii/halo_results.md). Test an independently calibrated halo-only null next; none fitted.

## 2026-12-26 — Loa quenching at fixed inferred density

metric | split_type | phase_set | z_range | artifact_id
---|---|---|---|---
Conditional high−low shear −2.20 ± 0.10 pp | matched CG15 thirds, 48 reranked deletions | Loa both caps | eligible [0.01,0.39) | paper2_tidal_quenching_202612/review/reranked.csv
Joint draw-weighted −1.59 ± 0.09 pp | conditional posterior membership, rebalanced | Loa both caps | eligible [0.01,0.39) | paper2_tidal_quenching_202612/review/A_draw_refit.csv
Log loss reductions 0.004927 then 0.000301 | same CG15 rows, spatial folds, density then shear | Loa both caps | eligible [0.01,0.39) | paper2_tidal_quenching_202612/review/A.csv

Marginal shear and matched shear trends have opposite signs. Both caps and alternative CIGALE labels retain the matched sign. Density-only Abacus controls produce small residuals: true-density scatter differs between shear thirds. These do not rule out density leakage, halo population or transfer effects. Not evidence of a causal role. Corrected the partial 0.1 dex bin issue by spanning eligible parent intervals. [Methods, limitations and evidence](workflows/paper_ii/tide_results.md).

## 2026-12-26 — WebNet mass-complete sensitivity and magnitude control

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Change in knot–void excess from [9,9.5) to [11,11.25): CG15 −17.7 ± 2.8 pp, CG5 −3.4 ± 4.4 pp; paired shift +14.3 ± 4.3 pp | same galaxies, CG15 mass cells, posterior weighting, common 48 sky deletions | Loa both caps | [0.03,0.05) | paper2_quenching_robustness_202612/differences.csv |
| [11.25,11.5) excess change: CG15 +7.0 ± 1.8 pp vs CG5 −1.6 ± 4.2 pp | same paired-label comparison | Loa both caps | [0.05,0.07) to [0.37,0.39) | paper2_quenching_robustness_202612/differences.csv |
| CG15 final sheet bin minus preceding −3.4 ± 8.2 pp | magnitude-selected, archived matched observed galaxy web, fixed match spatial deletions | Loa both caps | [0.0434,0.1175] | paper2_quenching_robustness_202612/sdss_tests.csv |

Original archival replay passed. Adding sheet and filament loses no fixed-bin CG15 cells. Strong common mass dependence and residual environmental association are supported; the strength and redshift trend are model-sensitive. Ratios are unstable with few star-forming voids. No within-sheet downturn established. Galaxy-density controls test an association, not matter-field calibration. See [analysis](workflows/paper_ii/quenching_results.md); paths relative to Scratch.

## 2026-12-17 — Neighbour azimuth control

Residual shear R² radial / scrambled / original 0.090/0.123/0.278 and 0.087/0.122/0.279 | post-hoc weighted matched trees, both caps | ph018/019 | [0.01,0.55) | `$SCRATCH/abacus/shear_63364291/geometry.json` and geometry.png. Fit on 20 × 20k training rows. Independent neighbour rotations around each query sightline preserve radii and line-of-sight components within mask. Original minus scrambled 95% paired core bootstrap intervals [0.143,0.167]/[0.143,0.170] (fixed variance, one scramble, within phase); similar interior. Density R² slightly lower with original directions (0.736/0.727 vs 0.755/0.742). Directional information exists beyond radial counts; this does not isolate frozen P12-A's mechanism.

## 2026-12-17 — P12-A v2 shear beyond scalar density

Residual shear R² P12-A vs three-aperture counts 0.701 vs 0.086 / 0.693 vs 0.079 | post-hoc selection-weighted matched eligible rows, both caps | ph018 (24,480) / ph019 (24,470) | [0.01,0.55) | `$SCRATCH/abacus/shear_63360604/scores.json`, code 2c874e3. Subtract training E[q|δ,shell,cap] separately at truth and inside each joint draw. Counts use 5,10,20 Mpc/h, survey covariates and no self; no explicit aperture-edge volume correction. Different architecture and supervision; no claim of mechanism, orientation recovery or Loa calibration. Secondary check: subtract weighted means separately from true q and predicted mean q in up to 50 equal-count true-density bins per cap/shell (min 15 rows); within-bin R² 0.679 / 0.686, lowest to highest shell 0.711→0.340 / 0.709→0.311. Previously opened phases, not fresh confirmation.

## 2026-12-06 — Frozen P12-A sampling comparison population fixed

Common retained supported galaxies | repeated within-parent thinning, development, both caps | ph006/012/013 | [0.01,0.55) | `$SCRATCH/abacus/p12a_cpu_census_62753301/CENSUS_COMPLETE.json` (SHA-256 124f24acd82e15427912491ed8b5e58b57146f1660b2a2ee1172ffd156df7ae4). The four registered shells contain 1,565,255 / 611,480 / 24,091 / 2,920 rows; the joint population spans 29,921 phase/cap cores. This is the common-query estimand, not the full parent catalogue. Neither this census nor the CPU parity pilot measures bias. Evaluate the matched and stale expectations separately using the registered protocol; preserve pre-existing absolute-calibration failures.

## 2026-12-04 — Paper 3: frozen original CFM under Loa-like radial sampling

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Density bias / fair CRPS / 90% coverage / mean width: training-like −0.122 / 0.223 / 83.1% / 0.963; Loa radial shape at training total −0.102 / 0.213 / 82.8% / 0.975; Loa-like −0.037 / 0.183 / 84.8% / 0.962 | Paired regional stress test, 8,027 identical cells, fixed truth, one thinning seed (27183), 32 matched noise draws; original seed-17 EMA | Jade ph006 NGC interior | sampling intervention [0.45,0.55); outside unchanged | [complete scores and cell hash](docs/evidence/cfm_jade_ph006_ngc_scores32.json) |

Loa-like sampling improved fair CRPS for all three ordered tides as well as density. The equal-total control improved CRPS less; radial shape matters even at fixed count. Density coverage did not improve by widening its intervals. Nominal 90% tidal coverages were 81.6%, 84.3% and 83.0% under Loa-like sampling. These intervals undercovered in this region. The three views change sampling within one parent, not galaxy formation, tracer bias or cosmology. Neither the cells nor the draws are independent phases. This is a window test, not cap-wide calibration or a perfectly Loa-like mock.

Decision: write Paper 3 with the frozen original. On unthinned development mocks the trained challenger gained pooled coverage but worsened fair CRPS for density and all three tides (ph006/012/013, [0.01,0.55), paired development receipt: `$SCRATCH/abacus/e2e_field_v3/cfm_challenger_calibration_62603783/PAIRED.json`). Do not promote it. Use the [blind mock results](docs/evidence/lowz_cfm_blind_score_table.json) as primary validation and Loa as an application. Additional regions, caps and independent phases would be needed for a general sampling-transfer claim, not to begin writing.

## Corrected CFM checkpoint comparison on development phases (2026-12-03)

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| EMA fixed-noise objective, coarse (7680/15360/18240/20480): 0.452859/0.448118/0.447071/0.446377. Fine with true coarse conditioning (7680/11520/13440/15360): 0.077578/0.075634/0.075184/0.074917. | Original-view development, 16 domains per phase, both caps, four matched flow times, whole-window objectives | ph006/012/013 | registered science [0.01,0.55), windows include context | `$SCRATCH/abacus/cfm_plateau/62499226/COMPLETE.json` |

Each successive checkpoint improved on each phase. Final gains are small but consistent. Retain the terminal checkpoints for end-to-end evaluation. This diagnostic measures the factor objectives; density/tidal calibration requires a sampled-coarse ensemble.

## 2026-12-02 — P12-B parent-only first segment shows continued development loss improvement

Flow-matching loss (row-weighted within cap, equal-cap mean) | fixed held-out parent-view queries in two populated cores | ph006 SGC/NGC | corrected catalogue [0.01,0.55) | /pscratch/sd/d/dkololgi/abacus/p12b_parent_TGUqO8FZ/loss_probe_final.log. For identical 5,357 queries and 16 matched noise/time seeds, mean loss at 0 / 4,600 / 90,200 training patches was 7.0361 / 3.5505 / 3.3238. Both caps improved between early and final weights. Calibration and phase-wide skill remain open.

## 2026-12-02 — CFM sampling-challenger implementation passes real-input engineering gate

Paired parent/thinned input replay passed on ph000/ph006 in both caps, including parent native-count parity and development expected-count parity; ph000 uses selection excluding ph000. Full-sized ph000 boundary inputs were separately prepared with OOF response in each cap. The actual coarse velocity and fine endpoint networks each completed a gradient/optimizer/EMA update, followed by an observation-conditioned sampled coarse-to-fine draw. Both returned finite positive density and passed the decoder's float64 coarse-mass closure guard. These are **one-update, NFE=2 engineering checks**, not trained or calibrated posteriors, and they do not establish sampling robustness. Depth references were provisional ph000-patch medians; full-panel production preparation and the final training-only reference remain outstanding. No baseline, exterior or tidal operator changed. Evidence: `/pscratch/sd/d/dkololgi/abacus/cfm_sampling_step1_v2/62433125/SMOKE_COMPLETE.json`; paired replay receipts under `/pscratch/sd/d/dkololgi/abacus/sampling_views_v1/62433125/`. Code snapshot bb96ec9; subsequent 96ff002 adds the complete-panel, observation-only depth-reference fitter and tests but was not used by the smoke run.

## 2026-12-02 — P12 sampling real-data loader and full-network smoke gates passed

The real-data gate reproduced parent CIC counts and retained identical TARGETIDs, truth, shell labels, weights, point positions and support across ten views on one populated core per cap of ph000 (omit_ph000 contract) and ph006 (full contract). All 76 parent/known/stale-response records completed. This checks both contract routes and geometry, not all-phase/all-shell scientific performance. Shared CFM tracer memberships were reused rather than regenerated.

The full-size two-channel U-Net and posterior completed a bounded GPU check on the saved ph000 NGC patch. Joint updates changed encoder weights; frozen-control updates left them unchanged. For both arms, restarting the saved optimizer/model state reproduced uninterrupted weights exactly after the second update. Maximum allocated CUDA tensor memory was 5,033,220,608 bytes for this patch, not a worst-case campaign bound. [Receipts](docs/evidence/p12/sampling_step1_checks_20261202.json). No production fit, calibration result or sampling-robustness claim. Staged OOF/posterior wiring has synthetic assembly/fit/restart evidence, not newly trained 20-fold encoders.

## 2026-12-02 — Staged sampling-robust P12-A posterior wiring

Implemented [OOF export, assembly and posterior fit](workflows/sbi/p12_sampling_oof_v1.py). Exports require the checkpoint and training-only transforms from the encoder omitting the exported phase. Production assembly requires all 20 training phases and all ten paired views; partial assemblies are marked pilot-only. Views must preserve identical TARGETIDs within each core; duplicate rows and in-sample summaries fail closed. The staged posterior consumes physical ordered-coordinate predictions (renormalized with training OOF statistics), with depth confined to residual scale. Independently trained latent coordinate systems are not pooled. P12-B remains the separate latent-conditioned joint arm.

The shared-view/P12 loader now joins tracer identities by TARGETID instead of assuming common catalogue row order. A bounded real-data gate is prepared for both caps of ph000 under omit_ph000 and ph006 under the full contract. Eleven synthetic tests pass, including real small U-Net gradient flow, staged assembly/fit and exact CPU resumed weights. Actual-catalogue replay, GPU checks, convergence and calibration remain unverified. No new scientific scores or released-model changes.

## 2026-12-02 — P12 sampling challenger implementation checkpoint (not a trained model)

Added separately versioned [configuration](configs/p12_sampling_challengers_v1.json), [loader](workflows/sbi/p12_sampling_loader_v1.py), [model](workflows/sbi/p12_sampling_model_v1.py) and [training entry point](workflows/sbi/p12_sampling_train_v1.py). The new entry point resolves the hash-bound corrected full/omitted-phase contracts rather than using the historical P12-B pilot's hardcoded phases. Scoring retains four shells `[.01,.25,.35,.45,.55]`; the shared CFM/P12 thinning strata are a separate selection-operation definition, not a fifth validation shell. Targets remain ordered-softplus coordinates of per-galaxy real-space R7 tides.

Proposed structural inputs are supported contrast from equally smoothed observed and selection-expected counts (6 Mpc input kernel, distinct from 7 Mpc/h truth smoothing), plus support. Known inclusion probabilities modify the radial intensity before projection through the existing matched-CIC response basis. The loader refuses a parent deposition mismatch or a change in supported cells. Expected depth enters only a fixed monotone residual scale, not the encoder, location or flow velocity. This does not remove recoverable sampling information in contrast fluctuations; nonlinear ordered decoding can still change physical means. Neither invariance nor calibration has been demonstrated.

Two-channel supervised initialization is new, not a silently repurposed three-channel released checkpoint. Joint P12-B and its frozen-encoder control share that initialization and posterior objective; the joint runtime requires gradients and an actual encoder weight change. The staged P12-A comparator still requires omitted-phase encoder summaries and posterior/export wiring. Synthetic tests exercise a small actual U-Net, response algebra, ordered decoding, paired draws and optimizer-state restart; they do not validate the real catalogue loader or GPU restart. Existing releases and checkpoints remain unchanged. No scientific performance or promotion claim.

## 2026-12-02 — CFM challenger log-residual parameterization (code only)

The proposed positive physical-space convex residual mixture can exclude valid positive targets when its structural location is positive and its gain is below one. Before any scientific fitting, versioned the implementation as an affine **log-residual** CFM: contrast/validity-only structural and flow branches, explicit expected depth restricted to a bounded residual gain, natural log coarse targets and block-centred log fine targets. Positive block-softmax decoding retains coarse mass; no baseline checkpoints, normalizer, release or jobs changed. Physical means can change after nonlinear decoding even with identical structural location; restriction of direct count inputs is not proof of sampling invariance. Shared residual canvases give a single output per covered cell, not a demonstrated joint posterior. [Implementation](workflows/sbi/cfm_sampling_model_v2.py), [training interface](workflows/sbi/cfm_sampling_train_v2.py), [updated protocol](docs/cfm_sampling_challenger_v1.md). Real-data preparation and allocated smoke checks remain pending. No retraining or robustness result.

## 2026-12-02 — CFM within-parent sampling experiment registered before scoring

Freeze the parent window centres as well as masks and scoring cells: the production cap sampler otherwise derives windows in part from occupied galaxy tiles, so thinning could alter the modelled volume. Distinguish an input-response intervention from posterior bias; test nonlinear physical means, widths and retention of structure. [Protocol, gates and route](docs/cfm_sampling_challenger_v1.md); [shared P12/CFM view recipe](configs/shared_sampling_views_20261202_v1.json). Synthetic checks only; no measured robustness, training, or promotion.

## 2026-12-02 — Survey abundance in the P12 and coherent CFM inference paths

The frozen P12-A voxel encoder reads deposited counts, exposure and a log count-to-expectation ratio. The Paper 3 coherent CFM local and wide inputs both carry observed and expected counts and a contrast channel. Wide pooling sums count mass. Log compression preserves abundance information. A coarse density shift can propagate into fine draws through coarse-mass conservation. The audit establishes architectural access to abundance. Its contribution to posterior bias remains unmeasured. The P12-B representation pilot uses a U-Net encoder; bind the intended second per-galaxy checkpoint before interpreting that track. See [P12 prediction](workflows/sbi/p12a_blind_v2_predict.py), [contrast](workflows/abacus_tweb/p12a_matched_field_adapter.py), [P12-B pilot](configs/p12b_unet_representation_v1.json), [CFM conditions](workflows/sbi/e2e_coupled_condition_products.py) and [CFM release](configs/lowz_cfm_confirmation_release_v1.json).

Decision: train separately versioned selection-robust challengers against frozen baselines. Keep local overdensity informative and allow sparse observations to increase uncertainty. Test the design with paired uniform/radial thinnings, equal total abundance with different radial profiles, known versus stale response, and fixed truth and evaluation rows/cells. Score original-view skill, bias and calibration together. Jade ph006 is a separate parent-transfer check. Each challenger needs its own promotion evidence. [CFM handoff](docs/handoff_cfm_sampling_20261202.txt) · [P12 handoff](docs/handoff_p12_sampling_20261202.txt).

Scope clarification (2026-12-02): the three retraining tracks are staged P12-A, jointly trained P12-B and the coherent Paper 3 CFM. The intended final per-galaxy estimator is P12-B, with the encoder and conditional posterior head optimized together. P12-A provides the staged comparator. Loa v1 and v2 are historical P12-A configurations. Production promotion of P12-B depends on its own calibration and selection-robustness evidence.

## 2026-11-30 — Jade ph006 through chronological DA2 fibre assignment

Fresh replay from Piat’s 26,131,030 pre-assignment targets, retaining the faint competitors, checking DR9 imaging at target coordinates, applying the DA2 bright tiles, chronological ledger updates, hardware and sky-map vetoes. Compared on the previous random-supported mask using unweighted surface density. The parent-count result was recovered exactly in both caps in all 54 bins. High-redshift Bright supply survives the replay in both caps. The mid-redshift mock density falls below Loa and lies further below both DR3 catalogues. A global Loa quality draw is only a sensitivity check. One phase cannot establish phase scatter. The same DA2 replay was compared to each observed reference.

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Assigned mock / Loa, Matterhorn, Nevis counts: 1.286, 1.110, 1.106 | assigned Bright + ZWARN=0, same NSIDE256 mask 410405895931, pooled caps, observed catalogue quality | ph006 vs observed | [0.45,0.55) | [shell counts](docs/figures/jade_ph006_da2_20261130/shells.csv) |
| Assigned mock / Loa, Matterhorn, Nevis counts: 0.953, 0.807, 0.804 | same selection and mask, pooled caps | ph006 vs observed | [0.20,0.30) | [shell counts](docs/figures/jade_ph006_da2_20261130/shells.csv) |

[Run provenance and selections](docs/figures/jade_ph006_da2_20261130/manifest.json) · [Cap-resolved surface density and ratios](docs/figures/jade_ph006_da2_20261130/nz.png).

## 2026-11-30 — Provenance of the staged mock and multi-phase observed samples

The historical ph000 staging scripts derive from the DESI LSS mock tools. A direct diff against the local desihub/LSS checkout at c3ad180 confirms that the catalogue builder carries true and redshift-space redshifts, halo keys, masses and photometry through the joins. The historical observing recipe also made choices that affect row selection. It used four-pass fibre assignment and a draw from Loa spectroscopic-quality marginals before the magnitude-limited export. The current multi-phase ph006 observation receipt instead identifies the released DA2 Kibo AltMTL full HPmapcut catalogue as its input and records the exact ID/sky/RSD join. The staged recipe alone supplies no measurement of its effect on the radial distribution relative to chronological AltMTL.

Evidence: `workflows/abacus_tweb/secondgen_mocks/ph000/scripts/upstream_mkCat_SecondGen_amtl.py` (FORFA_BRIGHT_TAGALONG), `workflows/abacus_tweb/secondgen_mocks/ph000/scripts/run_path1_fiberassign.sh`, `workflows/abacus_tweb/secondgen_mocks/ph000/scripts/inject_loa_spec_from_zall.py`, and `$SCRATCH/abacus/e2e_field_v3/coupled_20phase_20261027_v1/observations/ph006/OBSERVED_COMPLETE.json`.

## 2026-11-30 — Piat DA2 target-file provenance and phase inputs

The current multi-phase workflow reads pre-generated DESI SecondGen CutSky BGS v0.1 galaxy catalogues and corresponding DA2 Kibo AltMTL observed catalogues. The project computes the tidal field and per-galaxy truth at RA/DEC/Z_COSMO and builds the inference inputs. See `workflows/abacus_tweb/validate_galaxy_position_mapping.py`, `workflows/abacus_tweb/secondgen_mocks/ph000/scripts/run_path1_prepare.sh` and the ph006 `OBSERVED_COMPLETE.json` under `$SCRATCH/abacus/e2e_field_v3/coupled_20phase_20261027_v1/observations/`.

All 25 numbered target tables in `/global/cfs/cdirs/desi/users/jpiat/DA2/mocks/abacus/` are readable. The ph000 and ph006 FITS extensions are named TARGETS and contain RSDZ, TRUEZ, magnitudes, halo IDs, targeting bits and priorities. A forFA file supplies targets to fibre assignment. The four-phase pre-assignment counts and limits are in `docs/figures/cutsky_parent_nz_20261130/fine_bin_checks.csv`. The producer directory `/global/cfs/cdirs/desi/users/jpiat/abacus_mocks/cutsky/z0.200/AbacusSummit_base_c000/` lists combined v0 and v1 cutsky files across ph000–024. Those raw files are unavailable for content verification under the current account. Their mapping to the readable DA2 target files remains unconfirmed.

Filesystem modification dates (Pacific time): the official SecondGen ph000 v0, v0.1 and v1 files date to 2023-10-16, 2024-02-01 and 2024-11-27 respectively. Piat’s separately stored combined producer v1 files date to 2026-06-21 through 2026-06-25 and combined v0 files to 2026-06-29. All 25 DA2 forFA files date to 2026-07-14. The sampled target FITS headers have no DATE or generation history, and stat supplies no file birth time. The exact generator run dates are unverified.

## 2026-11-30 — [code] Loa v2 environmental quenching at fixed stellar mass: flat in redshift, declining with mass

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Knot−void quenched-fraction excess (log sSFR<−11, P(class)-weighted, 0.05-dex matching inside each slice, adjacent Δz=0.02 bins where the slice is complete, 48-region jackknife): log M★ 9.5–10: 20.6–22.8 pp (z<0.09); 10.5–10.75: 11–16 pp (z<0.19); 10.75–11: 9–12 pp (0.03–0.23); 11–11.25: 4–9 pp (0.03–0.31); 11.25–11.5: 1.5–8.4 pp, rising with z (0.05–0.39) | Loa v2 × Zou CIGALE CG15 | Loa DR2 BGS_BRIGHT | [0.01,0.39) by slice | GraphWeb dbc9e3b `docs/figures/loa_v2_ssfr_v2/SSFR_ENV_V2.json` |
| Knot−void excess pooled above each Δz=0.05 bin's mass limit, raw vs mass-matched: 20.8→18.3 (0.01–0.05), 15.0→12.8 (0.10–0.15), 10.1→8.1 (0.20–0.25), 8.5→7.3 (0.30–0.35) pp; knot−void mean log M★ difference 0.03–0.07 dex | same | same | [0.01,0.55) | same |

Within a fixed mass slice the knot excess is roughly constant with redshift (the 11.25–11.5 slice rises and is not interpreted), and it falls steeply with mass. The decline in the earlier excess-vs-z curve (2b28405) is therefore the rising completeness floor selecting more massive galaxies, not evolution. Mass matching removes 1–2.5 pp of the raw contrast at low z, where quenched fraction rises steeply with mass. Plots now use adjacent bins only. Descriptive; P-weighted contrasts are attenuated.

## 2026-11-29 — [code] Loa v2: quenched fraction rises void→wall→filament→knot at fixed mass in every narrow redshift bin

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Mass-matched quenched-fraction excess over void (log sSFR<−11, CIGALE CG15, P(class)-weighted, each Δz=0.02 bin above its own 95% mass limit; 48-region jackknife): knot 15–18 pp at 0.04≤z<0.12, falling to 7.6–8.5 pp at 0.24–0.42; filament 9.6–11.5 → 5.2–5.7 pp; wall 3.3–4.7 → 2.3–3.0 pp. All positive in every bin with ≥3,000 rows | Loa v2 × Zou CIGALE join, 7,276,160 usable supported rows | Loa DR2 BGS_BRIGHT | [0.01,0.49) | GraphWeb `docs/figures/loa_v2_ssfr/SSFR_ENV.json` (GraphWeb 4851d9a) |
| At fixed log M★≈10.9: knot−void 0.12 (0.09–0.11), 0.10 (0.15–0.17), 0.11 (0.21–0.23) | same | same | narrow bins | same |

Pozzetti-style limits (r<19.5 extinction-corrected, faintest 20%, 95th percentile) agree with the historical z≥0.15 limits to ≤0.03 dex. The decline of the mass-matched excess with redshift mostly reflects the rising mass floor (quenched fractions near saturation at log M★≳11.3); at fixed mass the knot excess is roughly constant. P(class) weighting attenuates contrasts because knot probabilities are diffuse (blind knot recall ~0.5), so these are conservative. Descriptive; no catalogue change; P-weighted sums are not hierarchical population estimates.

## 2026-11-29 — [code] Weaker, tilted Loa v2 colour–mass bimodality is a sample/colour-frame effect, not the environment model

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Median observed g−r of CIGALE-quiescent galaxies (log sSFR<−11): 0.81 at z=0.02, 1.25 at 0.20, 1.54 at 0.30, 1.85 at 0.50; median log M★ 8.5 → 11.35 over the same range. Quiescent red-sequence slope d(g−r)/dlog M★ (10.3–11.5) in the plotted slices 0.01–0.15/0.15–0.25/0.25–0.35/0.35–0.45: 0.05/0.14/0.27/0.43 | Loa v2 × Zou CIGALE CG15 join, supported rows, observed (not k-corrected) g−r | Loa DR2 BGS_BRIGHT | [0.01,0.55) | `$SCRATCH/graphweb_desi/outputs/loa_v2_colour_diag/COLOUR_DIAG.json`, `colour_diag.png` |
| Old-slide sample reproduced with P12-A v2 probabilities (0.01≤z<0.05, log M★≥9, linear scale): clear bimodality, flat red sequence at g−r≈0.8–0.9; P-weighted red fraction (g−r>0.75) void/wall/filament/knot 0.33/0.40/0.49/0.55 | same join | Loa | [0.01,0.05) | same |

The legacy GAT slide used a nearby mass-complete sample where observed and rest-frame colours nearly coincide. The Loa v2 panels combine wide redshift slices in a flux-limited sample with observed-frame colours: the red sequence moves ~1 mag redder from z≈0 to 0.5, and within a slice heavier galaxies sit at higher z, so the ridge smears and tilts more steeply in each higher slice. Log colour scaling further flattens the peaks. Astra's same-galaxy comparison at 0.01≤z<0.06 (`loa_v2_cigale_62261394/gat_pair.png`) already showed P12-A v2 and the GAT giving nearly the same colour distributions by environment. Use rest-frame colour or CIGALE sSFR, narrow redshift bins or volume-limited samples, and linear density scales for environment comparisons. Diagnostic only; catalogue unchanged.

## 2026-11-29 — [code] Blind knot→filament confusion is the expected behaviour of calibrated knot probabilities, not a pipeline fault

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| v2 argmax knot recall / precision: 0.461/0.679 (ph018), 0.479/0.717 (ph019); recall/precision a perfectly calibrated model with the same probabilities would give: 0.479/0.706, 0.489/0.710. True knots labelled filament: 48.8% / 47.0%. Mean P(knot) 0.057/0.058 vs true fraction 0.057/0.060; 10-bin reliability within ~0.05 in every bin | sealed blind rows, frozen v2 draws, natural weights, no refit | ph018 / ph019 | [0.01,0.55) | `$SCRATCH/abacus/p12a_knot_diag/KNOT_DIAG.json` |
| Knot recall by true λ1, [0.2,0.25)/[0.25,0.3)/[0.3,0.4)/[0.4,0.6)/≥0.6: 0.25/0.38/0.46/0.61/0.70 (ph018), 0.29/0.41/0.49/0.60/0.65 (ph019); 41% of true knots have λ1<0.3. Median posterior λ1 SD for true knots 0.19. Encoder λ1 slope on truth 0.68; truth slope on encoder 1.00. Recall by shell falls 0.48–0.50 → 0.31–0.34 from [0.01,0.25) to [0.45,0.55) | same | same | [0.01,0.55) | same |

The probabilities are right and the hard labels are not the product. Knot membership depends only on λ1 > 0.2, the least well-constrained eigenvalue: the encoder returns an unbiased conditional mean (slope 1.00) that is strongly shrunk relative to truth (0.68), so true knots, most of which lie just above the threshold, are predicted at λ1 ≈ 0.14–0.20. With galaxies below the boundary outnumbering those above and filaments outnumbering knots ~4.6:1, the most probable class for an ambiguous galaxy is filament. Argmax therefore predicts only 0.64–0.66 of the true knot count; P(knot) > 0.3 would match the count (1.08–1.12) at completeness 0.63–0.65, purity 0.57–0.60 (descriptive on blind rows; any adopted threshold must be chosen on development rows). Class-reweighting the estimator would trade calibration for recall. The historical TNG GAT is not comparable: random stratified node split within one TNG300 z=0 box (transductive, spatially interleaved labels), class-weighted cross-entropy, and a different T-Web grid, no survey selection or redshift-space distortions. Increasing knot recall at fixed purity requires more information about λ1 (Astra's latent probe gains away from, not at, the boundary); a retrained model could not reuse ph018/019 as unseen.

## 2026-11-29 — Extra frozen encoder features contain knot information, but not consistently at the boundary

Full encoder only; identical probes fit on ph006 and tested separately on ph012 and ph013, uniform initial sample of 250,000 rows per phase over 0.01≤z<0.55, restricted to true knots and filaments. In the predicted λ1<0 bin, adding the 32 features to the three predicted eigenvalues raised held-phase ROC AUC from 0.677 to 0.758 (ph012) and 0.696 to 0.767 (ph013). Gains were inconsistent and below 0.01 in magnitude in the two bins spanning 0.15–0.25. This tests conditional ranking in finite-width bins, not probability calibration, fold deployment or performance of a retrained posterior. Evidence: docs/evidence/p12/dev_latent_62261394/dev_latent.csv and dev_latent.png.

## 2026-11-29 — V2 knot misses and CIGALE-only observational cross-check

Among true knots on ph012/013 (25k development rows each, 0.01–0.55, natural weights), 47.35/48.28% are missed by both the encoder threshold and the posterior mode, against 50.64/52.53% total posterior misses. This locates lost recall mainly before FMPE, not the source of global SBC failure. See docs/evidence/p12/v2_development_knot_trace.csv.

On Loa v2, in two disjoint historical Bright selections (0.15–0.20, 0.20–0.30), probability-weighted knot minus void mean observed g−r is +0.0321/+0.0298 mag and quenched fraction is +10.2/+7.1 percentage points, after joint mass/redshift cell matching. Only Zou table fluxes and CG15 fitted mass/SFR; no rest-frame or additional foreground correction. Descriptive only; no new uncertainty intervals or calibration claim. GraphWeb docs/figures/loa_v2_cigale/properties.json.

## 2026-11-29 — P12-A v2 Loa catalogue produced

The corrected model was applied to Loa over 0.01 ≤ z < 0.55. Of 7,813,715 rows, 7,749,237 have 256 joint posterior draws; 64,478 are retained without posteriors. All-row FITS readback passed, with draw-derived summaries checked for 2,048 galaxies. The receipt in `$SCRATCH/graphweb_desi/catalogs/loa_v2_recovery_62254230/FULL_VAC_COMPLETE.json` records paired cap/redshift differences from v1. This verifies deployment, not calibration: strict SBC failed on both blind mocks, with a coherent high-redshift offset on ph019.

## 2026-11-29 — Loa v2 catalogue worker name collision

The quantile loop rebound the encoder-module alias to an array after the first supported core. This invalidated completion of the original v2 inference, not the field inputs, frozen weights or blind readout. GraphWeb 91386bb separates the names and adds a real two-supported-core regression gate. No change to the estimator or calibration claim.

## 2026-11-29 — Produce Loa v2 with the blind result disclosed

User decision: apply the paired-test v2 configuration unchanged to Loa and retain v1. This does not revise the absolute blind promotion rule: SBC failed both phases, R3 failed ph019, and the post-hoc sparse high-z finding is a warning rather than a recalibration. No fit or model selection on Loa. The Loa fold generator uses the fixed domain key 0x4c4f41 and the same core geometry, seed prefix, fold order and epoch-4 fold-specific transforms as the blind evaluation.

## 2026-11-29 — [code] Post-readout diagnostic: the ph019 R3 failure is confined to z 0.45–0.55 and shared by v1

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Per-shell mean posterior-mean bias, v2 (shells [0.01,0.25)/[0.25,0.35)/[0.35,0.45)/[0.45,0.55)). λ1: −0.0035/+0.0016/+0.0001/−0.0171; λ2: −0.0009/+0.0021/+0.0001/−0.0222; λ3: +0.0012/+0.0014/+0.0017/−0.0228. v1 shell-3: −0.0176/−0.0217/−0.0146. ph018 v2 shell spans ≤0.0069 | sealed blind rows (24,470 eligible; 1,206 in shell 3), frozen v1/v2 draws, no refit | ph019 | [0.01,0.55) | 62190393 readout; `$SCRATCH/abacus/p12a_blind_shell_diag/SHELL_DIAG.json` |
| Shell-3 fold-encoder trace residual (encoder − truth) across 20 training phases: mean +0.036, SD 0.013, range +0.015 to +0.064; shell-3 truth trace mean 0.942, SD 0.011. Blind shell 3: ph018 encoder +0.033, truth 0.940; ph019 encoder −0.025, truth 0.990 | full-phase out-of-fold summaries (≤400k rows per shell) vs blind 25k subsamples | 20 training phases; ph018/019 | [0.45,0.55) | `.../PHASE_SCATTER.json` |

Diagnostic only; the registered blind verdict (v2 fails R3 on ph019 and the strict SBC gate on both phases) stands. The estimator has learned to remove the encoder's typical high-z overprediction (about +0.036 in the trace). In ph019's highest shell the truth is unusually dense and the encoder does not overpredict, so that correction overshoots: all three eigenvalues are low by about 0.02 together. v1 shows the same pattern, so it is not introduced by the v2 changes. Shells below z=0.45 agree to within ±0.004 on both blind phases (descriptive, post hoc, not a pass). Against full-phase scatter, ph019 is ~4σ, but the blind shell-3 sample is ~1,200 spatially correlated rows, so the effective deviation is roughly 2–3σ; consistent with simulation-to-simulation variance at the sparse far edge, not established as such. VAC implication: at z≥0.45 (already quality bit 2) per-galaxy posteriors can share a coherent offset of order 0.02 across a large volume, which matters for comparisons across redshift that include that shell.

## 2026-11-28 — Pre-opening correction and paired v1 reference

Before preparing blind rows or reading sealed data, corrected the five-shell sampling error in aa04174 to the four P12-A training/development shells [0.01,0.25,0.35,0.45,0.55). The erroneous split at 0.15 would change stratified sampling and R3, and place the highest shell outside the four-label coverage gate. Core ownership and the deterministic fold for a given core are unchanged. Register v1 current/full with its original ph006 width as a paired reference on exactly the same rows. Freeze both models' predictions on both phases before truth access. Comparative improvement and satisfying the absolute v2 promotion criteria are separate claims; no threshold change.

## 2026-11-28 — Corrected P12-A independent confirmation freeze

Before reading either sealed truth set, aa04174 locked cos150 seed 42, 20 fold-encoder bindings, the deterministic per-core rule, ph006 width scale 1.0013011472195785, the sampling procedure and unchanged development gates for ph018/019. R3's shell bootstrap is descriptive only; the original limit remains binding. Both prediction sets must be frozen before either truth join. No calibration result yet.

## 2026-11-28 — [code] Development 2×2: annealed estimator with fold deployment is the candidate; R3 shell failures are within noise

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Tempered KS distance λ1/incr12/incr23 (ph012; ph013). current+full: 0.0115/0.0157/0.0498; 0.0064/0.0173/0.0520. current+fold: 0.0113/0.0375/0.0190; 0.0108/0.0402/0.0206. cos150+full: 0.0113/0.0252/0.0372; 0.0076/0.0264/0.0402. **cos150+fold: 0.0107/0.0084/0.0124; 0.0102/0.0066/0.0087** | whole-phase development, locked rows (25k per phase), seed 42, τ refitted on ph006 per configuration | ph012 / ph013 | [0.01,0.55) | 62176975, `$SCRATCH/abacus/p12a_dev_deploy_9205ab6/DEPLOYMENT_RESULT.json` |
| cos150+fold: locked gate passes all five on ph013; ph012 passes marginal/shell/mean/TARP, fails SBC (KS p 0.0065/0.059/0.00095). Mean ranks within 0.003 of 0.5. R1 class-fraction bias ≤0.48 pp, calibration error ≤0.007; R2 bias ≤0.0015 | same | same | [0.01,0.55) | same |
| R3 (cos150+fold): fails only on redshift shells, ph012 λ1 span 0.0094 (limit 0.0092), ph013 λ3−λ2 0.0087 (limit 0.0084). Core-cluster bootstrap null of equal shell means: median span 0.004–0.0055, 95th percentile 0.0088–0.0126 | same, 2,000 resamples over 48-voxel cores | same | [0.01,0.55) | `.../SHELL_SPAN_NOISE.json` (diagnostic, not registered) |

Registered 2×2 per `docs/p12a_science_calibration_requirements_20261128.md`. Fold deployment assigns each (phase, core) one of the 20 cross-fit encoders by a seeded rule fixed in source before draws. Fold-context parity against the earlier matched run was exact (0.0); current+full replayed the locked development draws exactly (max |Δ| 0) and τ 1.0369. Encoder gap23 bias: full +0.0055/+0.0060/+0.0054, fold −0.0012/−0.0009/−0.0017 (ph006/012/013).

Both fixes are needed and they compound: fold deployment removes the encoder gap shift, and annealing removes the estimator's incr12 mismatch, which fold deployment alone exposes (0.038–0.040). The current estimator's R3 failure (λ1 across encoder-λ3 quartiles, 0.0106–0.0128 in both phases and both deployments) is consistent across phases and therefore real; cos150 removes it. The cos150+fold R3 misses fall on different coordinates in the two phases, are driven by the highest-z shell (~1,400 rows, sign flips between phases), and lie inside the null 95% range. As registered, no configuration meets R1–R5 on development, and the locked gate remains failed (ph012 SBC). R3 is a point-estimate threshold without a noise allowance; at this row count its shell grouping cannot separate a 0.2-class-step shift from sampling noise. Any change to its evaluation must be registered before the sealed phases are opened and disclosed as made after this readout.

## 2026-11-28 — [code] FMPE rank-shape failure traced to terminal-weight noise; annealed recipe selected

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Max KS distance over increment coordinates, sets A/B. Baseline seeds 42/43: 0.042/0.037 and 0.014/0.012. Constant-LR raw weights at 64/150/300 epochs, three seeds: 0.010–0.036. Cosine-to-zero or EMA 0.999, any budget, every seed: 0.0073–0.0097. Selected cos150 raw, seeds 42/43/44: 0.0076/0.0089, 0.0078/0.0087, 0.0078/0.0085 | FMPE internal holdback, two disjoint 25k-row sets, width correction 1 | 20 training phases | [0.01,0.55) | 62163190, `$SCRATCH/abacus/p12a_fmpe_sweep_20261128_095646/SWEEP_RESULT.json` |
| Registered R1–R5 science requirements met by all three seeds, both sets, for every cosine or EMA configuration. Baseline s42 fails R3 on both sets; s43 fails R3 on B. Selected recipe: worst class-fraction bias 0.25 pp, worst class calibration error 0.009, worst λ3−λ2 span across bins 0.0073 (limit 0.0084) | same | same | [0.01,0.55) | 62165363, `.../REQUIREMENTS_RESULT.json` |

The frozen KS rule and the registered requirements (`docs/p12a_science_calibration_requirements_20261128.md`, committed 7c83cca before any sweep readout) both select a 150-epoch cosine-to-zero schedule with terminal weights. Under a constant learning rate, longer training did not help reliably, and the failing coordinate changed with seed and budget. Learning-rate annealing or weight averaging removed the mismatch at every budget, with slightly better energy score and R². The cause was therefore noise in the final weights. Training length was not the cause, and neither was selection on a noisy flow-matching validation loss. The posterior gap overprediction seen in-distribution disappears, with mean ranks within 0.002 of 0.5. These are in-distribution holdback results, and the holdback now served for recipe selection. On development, the separate full-encoder gap shift is untouched and must be tested with the new estimator before any deployment choice. No development, sealed or observational data were used. Scripts: `workflows/sbi/lowz_fmpe_budget_sweep.{py,sh}`, `workflows/sbi/lowz_fmpe_requirements.py`.

## 2026-11-28 — [code] Corrected P12-A FMPE fails rank shape even in distribution

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Tempered KS distance λ1/incr12/incr23, seed 42: 0.0087/0.0405/0.0178; seed 43: 0.0087/0.0139/0.0178 | FMPE internal 10% early-stopping holdback, 25,000 rows, cross-fit encoder contexts | 20 training phases | [0.01,0.55) | 62162439, `$SCRATCH/abacus/p12a_holdback_ceiling_20261128_093816/CEILING_COMPLETE.json` |
| Same statistic, seed 42: 0.0115/0.0157/0.0498 and 0.0064/0.0173/0.0520; seed 43: 0.0092/0.0257/0.0499 and 0.0110/0.0243/0.0521 | whole-phase development, full encoder, 25,000 rows each | ph012 / ph013 | [0.01,0.55) | same file; recomputed exactly from `p12a_dev_6ade76a` draws |

Both seeds fail the locked SBC-shape gate on their own holdback (critical KS distance about 0.010 at n=25,000), while marginal, shell, mean and TARP gates pass. Holdback incr23 mean ranks are 0.489/0.495 (20-phase bootstrap intervals exclude 0.5). Raw gap means replayed the attribution record to 2e-12. Recorded development p-values replayed exactly. The development-only excess in incr23 (about 0.050 versus 0.018) matches the full-encoder gap shift. Removing that shift by fold deployment or more encoder training would therefore leave incr23 near 0.018, still failing. Seed 42 incr12 is worse in distribution than on development (0.041, mean rank 0.523), unlike seed 43, so FMPE fits vary by seed. Both seeds early-stopped at epoch 43 (about 18.9k updates at batch 4096). The holdback selected those checkpoints, so this ceiling is optimistic. Remaining gate lever: FMPE training, not the encoder. No model change, development sampling or sealed access. Script: `workflows/sbi/lowz_fmpe_holdback_ceiling.py`.

Earlier context, row sets not matched: historical z≥0.15 P12-A also failed SBC shape (`p10_multiphase/p12a_base_response_v1/fmpe_seed42/P12A_COMPLETE.json`). Fold encoders have 1,315,844 updates against the full encoder's 1,385,456 under the same trainer, seed and schedule, yet show near-zero gap bias, so encoder update count alone does not explain the full-encoder shift. Per-galaxy fold-to-fold gap SD is about 18% of the posterior gap SD on matched ph012/013 rows.

## 2026-11-28 — Paper III: what the shared-canvas sampler guarantees

A draw is one possible smoothed matter field conditional on the observed galaxies under the mock-trained model. Local networks propose updates; the sampler advances one state per cap. At each Heun evaluation, windows read crops of that state and their proposed velocities are averaged wherever they overlap. The coarse stage is sampled first; all fine windows use the corresponding crops of that same coarse draw, with fresh fine noise and a positive decoder preserving coarse-block mass. This is not averaging independently drawn final maps.

The historical frozen-weight Loa overlap test (two adjacent windows per cap, four draws per variant; not the low-z blind evaluation) isolated shared noise from shared evolution: identical physical initial noise followed by independent evolution gave same-cell density RMS discrepancies of 0.0520 NGC and 0.0601 SGC in units of mean density; sharing the state at each step gave zero in both by construction. [Experiment and receipts](docs/e2e_global_coherence_feasibility_20261001.md). The [exact Gaussian block sampler](docs/e2e_exact_block_sampler_results_20261009.md) was a separate testbed that updated blocks conditional on the rest of a known field distribution. It is neither the production sampler nor a proof of its correctness.

The scientific benefit is that filament association can be measured on each plausible map. Shuffling Boolean filament draws independently cell by cell preserved filament probabilities but lost short-range association on development mocks. This tests joint sampling against independence; it does not isolate the effect of sharing state at every integration step. A stronger control preserving cell marginals with training-region spatial ranks largely closed the gap, with opposite score orderings on the two held-out phases at one-cell separation. Report seam consistency, single-cell mock calibration, and regional predictive skill separately. None establishes full-field or DESI calibration, or priority for a new general sampler. [Spatial audit, scores, and current venue decision](docs/paper3_cfm_scientific_audit_20261128.md).

## 2026-11-28 — Produce the corrected P12-A Loa catalogue independently of P12-B

Use the unchanged golden-tested epoch-4 encoder, seed-42 FMPE and ph006 width correction for the full Loa science-range census. Retain unsupported TARGETIDs with null posteriors. Record failed development SBC, absence of independent blind validation and high-redshift selection caution in the product; do not imply that producing or publishing probabilities demonstrates their calibration. P12-B representation and joint-training ablations are a separate research question.

## 2026-11-28 — Corrected P12-A applied to a bounded Loa sample

Deployment parity passed: 128 ph006 contexts × 256 archived standardized posterior draws; independently rebuilt low-z ph012 patch channels and seven-column contexts passed in both caps (74 SGC, 54 NGC; maximum context discrepancy 1.95e−6). Loa: 20 selected core/shell/edge strata, 2,210 unique galaxies, 2,195 supported posteriors (510 below z=0.15); 15 flagged without posterior. Finite ordered quantiles and normalized four-class probabilities passed row-level checks. GraphWeb evidence: docs/evidence/p12a_lowz_pilot_62157045/{pilot.json,pilot.png}. Selected cores are not representative, Loa has no truth, and these checks do not resolve the development SBC failure. P12-A blind phases remain sealed.

## 2026-11-28 — Separate corrected Loa deployment from historical replay

The historical GraphWeb Loa canary selected context at z≥0.10 and assigned target shells only at z≥0.15, using the earlier selection manifest. It cannot test deployment of the corrected [0.01,0.55) P12-A. GraphWeb commit ed373de adds a separate corrected, target-free observer path and requires explicit historical replay on the old CLI. The internal pilot requires matched posterior draws on ph006 and independently reconstructed patch/encoder/context parity on ph012 before opening Loa. Neither gate establishes calibration on DESI or authorizes release; no new blind mock is needed.

## 2026-11-28 — Epoch budget and Loa decision boundary

Macro R² λ1 | whole-phase corrected development, full seed-42 encoder | ph006/012/013 | [0.01,0.55) | `$SCRATCH/abacus/p12a_lowz_full_seed42_61548250/full/unet/seed_42/epoch_history.jsonl`: 0.4351, 0.5092, 0.5666, 0.5825 at epochs 1–4. Epoch 4 ended with learning rate zero. This is evidence of improving point prediction, not evidence that extending training will repair posterior calibration. The current recommendation distinguishes an internal, parity-gated deployment pilot from science release; neither Loa data nor sealed mock truth are to select a training epoch.

## 2026-11-28 — Epoch-1 replay rules out a purely late onset of the corrected gap bias

Natural-weighted predicted minus true λ3−λ2 | matched development rows, 4,096 galaxies/phase | ph012/ph013 | 0.01 ≤ z < 0.55 | `docs/evidence/p12/epoch_parity_20261128/{ph012,ph013}.json`. Recovered epoch-1 full encoder (step 346364) +0.04389/+0.04082; terminal epoch 4 +0.00625/+0.00638. Paired changes −0.03763/−0.03445, both 95% spatial-block intervals exclude zero. Not evidence of monotonicity or that longer training removes residual bias. Same directory: validation hexbin parity PNGs, including seed-42 FMPE posterior mean, and previously opened historical ph001 test PNG (old model, 50,000 rows, 0.15–0.55). Old encoder: 20 × 84,446 updates; corrected: 4 × 346,364. No new blind opening.

## 2026-11-28 — Learned weights, not inference transforms, drive full/fold gap shift

Natural-weighted full-minus-fold mean physical λ3−λ2 | matched 4,096 development galaxies per phase, full vs omitted-ph000/010/024 | ph012/ph013 | 0.01 ≤ z < 0.55 | `docs/evidence/p12/development_20261128/swaps_{ph012,ph013}.json`. All 16 mixtures of weights, input normalization, selection and output scaling scored per comparison. Native gap predictions reproduced bitwise. Full-minus-fold shift +0.00606 to +0.00764. Weight-only effect +0.00606 to +0.00767 holding fold transforms fixed. Averaging over swap orders, weights explain 100.02–100.66% (minor counteracting transforms); all six block-bootstrap weight intervals exclude zero. Inference-time attribution only, not a training-history or layer-level attribution. No release or model changes.

## 2026-11-28 — Full encoder shifts the mean physical gap upward on identical galaxies

Metric: natural-weighted mean predicted minus true λ3−λ2 | matched development rows (4,096 per phase) | ph012/ph013 | 0.01 ≤ z < 0.55 | `docs/evidence/p12/development_20261128/matched_encoders.json`. Full +0.00625/+0.00638; omitted-ph000 −0.00052/−0.00126; omitted-ph010 +0.00019/−0.00047; omitted-ph024 −0.00101/−0.00036. All six fold-minus-full paired 95% spatial-block intervals exclude zero. Full predictions replay exactly. Holds galaxies fixed, not weights versus fold-specific transforms; three tested folds do not represent all possible fits. No posterior or Loa run.

## 2026-11-28 — Attribution of positive gap residual

Population-weighted mean physical gap error (prediction minus truth) | same galaxies within split | historical ph006 development, 50k rows at z=0.15–0.55: encoder −0.001435, posterior +0.000866. Corrected z=0.01–0.55, 25k matched rows per split: encoder −0.001251 on internal 20-phase OOF FMPE holdback, +0.006015/+0.005401 on full-encoder ph012/013. Calibrated seed 42 adds +0.003682/+0.003535/+0.003648 respectively. Seed 43 adds +0.002121/+0.001922/+0.002082. The transfer increase is predominantly in the encoder output; mock phase and encoder identity are confounded. Historical row set is not matched to corrected. Evidence: `docs/evidence/p12/development_20261128/attribution.json`. No model changes or blind opening.

## 2026-11-28 — Corrected posterior eigengap rank replay

Across 25,000 matched galaxies per reporting phase (ph012/ph013, corrected 0.01 ≤ z < 0.55), both FMPE seeds overpredict the population-weighted mean physical gap λ3−λ2. For seed 42 the excess is 0.00955/0.00905, against true means 0.26861/0.26727. Seed 42 randomized mean gap ranks are 0.4663/0.4654; both 128-Mpc spatial-block bootstrap intervals exclude 0.5. The shift predates scalar width calibration and appears in every redshift bin. Joint TARP curves replay the saved results. This diagnoses a conditional posterior mismatch, not its training-level cause. No change to the model or production gate. Evidence: `docs/evidence/p12/development_20261128/rank_diagnosis.json`, `sbc.png`, `tarp.png`.

## 2026-11-28 — Corrected P12-A development gate did not clear

Whole-phase split: width calibrated on ph006 only, evaluation ph012 and ph013 (25,000 matched rows each, 256 draws per row, corrected 0.01 ≤ z < 0.55). Primary seed 42 met physical marginal/shell coverage, mean accuracy and TARP criteria on both phases but failed the increment-coordinate rank-shape test on both. Replication seed 43 also failed marginal coverage on both. The legacy continuous-uniform KS diagnostic on discrete, spatially dependent ranks is not a calibrated significance test; preserve the recorded failure, do not tune to the reporting phases. Both FMPE candidates used internal training-row early stopping rather than fixed-budget terminal weights. No blind access or release. Evidence: `docs/evidence/p12/development_20261128/seed{42,43}.json`.

## 2026-11-28 — Corrected 20-phase P12-A posterior training sample

Both corrected FMPE estimators finished 63 epochs and reloaded their best (epoch 43) weights. Each used a 90/10 row split internal to the OOF training sample, for checkpoint selection only. Seeds 42 and 43 are not yet calibrated or ranked on independent phases. Checkpoints and receipts: `seed_{42,43}/` under the sample directory below.

The corrected P12-A posterior training sample passed assembly: 100,000 supported galaxies per omitted phase, 2,000,000 total, including 466,146 with z<0.15. Each seven-feature row uses an encoder trained without its phase; joins checked parent identity, truth, redshift, cap, shell and support provenance. Development and sealed phases are excluded. Receipt: `$SCRATCH/abacus/p12a_oof_fmpe_20261128_f036ce3/P12A_DATASET_READY.json`; training sample SHA-256 e1068aedda9da943cc58442d7deb5515b3028632e0860d6ed49ba995bada380e. This establishes the training sample, not posterior calibration.

## 2026-11-28 — Paper III marginal-preserving dependence control and held-out follow-up

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Empirical CRPS(residual-rank CFM) minus CRPS(coherent CFM), one-cell within-region filament covariance: +0.000937 / +0.000082 / +0.000175 | matched 20-member development, 16 equal-weight supported regions per phase, both caps | ph006/012/013 | [0.01,0.55) | 62142490, docs/evidence/paper3_audit_20261128/all_phase_scores.csv |
| Same paired difference: −0.000072 / +0.000367 | frozen Paper III held-out spatial follow-up, 16 equal-weight supported regions per phase, 20 members | ph018/019 | [0.01,0.55) | 62142570, docs/evidence/paper3_audit_20261128/all_phase_scores.csv |

The original development statistic vectors replayed. Independent cellwise shuffling preserves filament marginals and loses short-lag skill. Transferring the filament-margin ranks of 20 training residual fields to intact CFM tuples recovers much of that skill. The ph018 one-cell ordering changes across fixed subsets. Ph019 favors coherent CFM throughout. These phases had previously been scored for Paper III marginals. Decision: astronomy methods journal plus non-archival ML workshop. [Audit, figure and calibration diagnostics](docs/paper3_cfm_scientific_audit_20261128.md).

## 2026-11-27 — Spatial dependence adds predictive skill but not uniform coverage

Equal-region fair CRPS for connected filament-indicator covariance | registered supported development pairs (16 per phase, both caps; 32 draws) | ph006/012/013 | [0.01,0.55) | spatial_venue_62121276. CFM beat cellwise draw shuffling and training-region correlated residuals at all three Cartesian lags (1,2,4 fine cells) on each phase. Shuffled 5th–95th intervals missed truth in all 48 regions at lags 1 and 2. CFM one-cell interval coverage 14/16,14/16,10/16. At observation-selected concentrations the mean truth-to-draw and draw-to-draw peak distances agreed within 0.22 Mpc/h per phase; median-draw peak heights averaged below truth on each phase. Descriptive, not fresh confirmation or proof of peak calibration. Reproduce tables with workflows/sbi/read_spatial_venue.py on the Scratch output under abacus/e2e_field_v3.

## Blind local power and localization, 2026-11-27

Median pair-level draw/truth density power in the finest measured band was 0.983/0.939 but normalized cross-power was 0.664/0.627. Matched supported blind windows | ph018/019 | [0.01,0.55) | blind_local_power_62103650. No broad power deficit; not full-cap joint calibration. Tables and paths: docs/paper3_blind_field_handoff.md.

## 2026-11-27 — Blind CFM filament and knot localization

At matched supported 3D cells across both caps and 32 draws, true filaments received mean wall probabilities 0.402/0.390 and true knots filament probabilities 0.439/0.447 (ph018/ph019). These are draw probabilities, not majority-label errors. True vs inferred filament fractions were 10.28/10.26% and 10.76/10.85%; knots 0.80/1.06% and 0.90/1.09%. Density errors conditional on true filaments and knots were negative in both phases. Localization uncertainty and reduced contrast at true peaks are present in mocks, without requiring projection or Loa domain shift; this does not identify a training failure or rule out additional domain shift.

## 2026-11-27 — Corrected P12-A development sample assembled

200,000 supported, shell-stratified galaxies each from ph006/012/013 have
verified parent identity, ordered mock truth, full-encoder predictions and
seven finite conditioning inputs. Of 600,000 sampled rows, 139,478 have
0.01 ≤ z < 0.15. Sampling weights and phase indices are stored. Whole-phase
separation is available; the historical spatial calibration split remains
unqualified. Assign calibration and reporting roles before fitting.
Evidence: `$SCRATCH/abacus/p12a_development_table_62094904/DEVELOPMENT_TABLE_COMPLETE.json`.

## 2026-11-26 — Legacy split distance blocked corrected P12-A export

Development export 61930825 reached the response assembly after checking
ph006 parent identity. Corrected assignments lack the historical conservative
fold-boundary distance. This diagnostic is unused by the posterior reader,
which samples physical support distance separately from random overlays.
Revision baf0ace omits the absent diagnostic for shared-phase contracts.
Recovery validation pending; no change to encoder weights or physical inputs.

> **Scope:** Durable scientific results, negative results, bug discoveries, and methodological decisions **only** (newest first). Live state lives in `CONTEXT.md` (≤ 8 KB, overwritten); Slurm submissions, queue telemetry, tmux owners, and routine receipts go in `RUN_LOG.md`. Pre-November 2026 entries are archived verbatim in `docs/log_archive/SCIENCE_LOG_2026_pre_nov.md`.

## 2026-11-24 — Corrected P12-A OOF selection adapter passed smoke export

The historical summary exporter expected a rotation-keyed selection curve;
corrected low-z products store per-cap binned densities. The adapter now reads
the matched-CIC selection schema, checks bin support and Mpc^-3 units, and
preserves cap ordering (0 SGC, 1 NGC). A fresh 19-phase encoder omitting ph000
passed 256 training updates; its first nonempty ph000 core exported 981 rows
with finite 32-dimensional latents, base predictions, ordered truth, redshift
and selection density. Evidence: `$SCRATCH/abacus/lowz_oof_probe_61925898/SMOKE_ONLY_ph000.npz`.
This validates the interface only; it does not complete any production OOF
encoder, establish calibration, or authorize use of this smoke shard for FMPE.
Production exports must use fixed-budget terminal weights.

## 2026-11-24 — Real Loa input transfer on three common mock footprints

Both cap responses passed training-only selection, development parity and
factor-four conservation. Loa has 7,813,715 selected BGS_BRIGHT rows at
0.01 ≤ z < 0.55 and 7,835,655 in the wider model context. Across ph006/012/013
on matched pixels, Loa/mock counts range from 1.024–1.035 NGC and
0.917–0.962 SGC below z=0.15, but 1.876–1.918 NGC and 1.963–2.047 SGC
at 0.45 ≤ z < 0.55. This confirms the high-z mismatch, not its cause or
DESI calibration. No refit, thinning or posterior sampling.
See `docs/figures/lowz_loa_transfer_61911856/counts.json` for all counts.

## 2026-11-24 — Frozen Paper 3 CFM confirmed against full-box truth

On ph018/019 the CFM reduced single-cell fair CRPS by 19.3/23.6/20.7/27.1%
relative to the training-only smoothed-count ridge and resampled residuals
(density/ascending eigenvalues). Both phases improved independently, as did
fair Brier for each web class. Cell-weighted over 230,962 supported locations
in both caps, 0.01 ≤ z < 0.55. Empirical 5th–95th coverage was
87.83/86.93/86.21/85.22%; the separate 27/33 rank interval covered
84.89/83.99/83.16/82.05%. Low-z density rank coverage was 86.23%
(54,522 cells). No refit or post-blind corrections. These two mock phases
confirm marginal predictive skill, not joint uncertainty or DESI coverage.
The table, plots and frozen-score receipt are indexed in
`docs/paper3_lowz_cfm_development.md` and `docs/evidence/lowz_cfm_blind_score_table.json`.

## 2026-11-24 — Matching blind single-cell reference predictions frozen

The training-only smoothed-count ridge and joint residual bank yielded 32
pointwise draws per supported cell of the registered pairs. Development
first-shell interval widths replayed (ph006_NGC_s0_interior_00); holdout
support matched the CFM core support cell-by-cell. Cell counts (NGC, SGC)
were ph018 (56031, 53113) and ph019 (62201, 59617), 230962 total in
0.01 ≤ z < 0.55. This reference is not a spatial posterior. No refit,
holdout truth access or scoring. The reference receipt binds all four data
files to the CFM prediction index, geometry, fit, and training residual bank:
`lowz_cfm_blind_confirmation_v1/matched_reference_v1/BASELINE_FROZEN.json`
under the campaign Scratch root; SHA-256
`beadad0e7baffa11696156810d009501bac3f754a6cea126e9387b6fb2dc7998`.

## 2026-11-24 — Complete blind CFM predictions indexed

All 128 draws (32 per phase/cap, ph018/019 NGC/SGC) passed the density
and tide receipt checks. Maximum relative mass error 5.10e-16; maximum
absolute trace residual 1.48e-13. These are numerical checks, not blind
calibration. The index in `docs/evidence/lowz_blind_cfm_prediction_index.json`
binds the receipts and compute-time payload hashes. Sizes checked without
bulk rehash. Keep truth closed pending the matched baseline freeze.

## 2026-11-23 — First blind CFM density-to-tides predictions passed numerical checks

ph018 draw 0 passed on both caps (NGC 1585 windows, SGC 815). The maximum
relative coarse-cell mass errors were 4.43e-16 and 4.48e-16 respectively;
maximum absolute tidal trace residuals were 1.22e-13 and 9.88e-14.
The release, geometry, input response, checkpoint, normalizer and exterior
prior bindings matched the receipts. Evidence: `lowz_cfm_blind_confirmation_v1/ph018/{NGC,SGC}/predictions/draw_000/{density,tides}/COMPLETE.json`
under the campaign Scratch root. These two draws count toward the 128;
they are not blind accuracy or coverage measurements. Matter truth remains closed.

## 2026-11-23 — Blind CFM geometry frozen before predictions

The geometry adapter reproduced the full 16-pair ph006 panel exactly.
Observation/random support then fixed 16 region pairs each for ph018 and
ph019, eight per cap, one per shell/support stratum. Two pairs per cap
and phase have midpoints below z=0.15. These are midpoint counts, not
scored voxel counts. All four response-receipt hashes matched. Artifact:
`$SCRATCH/abacus/e2e_field_v3/lowz_cfm_blind_confirmation_v1/GEOMETRY_FROZEN.json`.
No holdout matter truth, predictions or calibration scores entered registration.

## 2026-11-23 — Both Paper 3 confirmation phases have verified observation inputs

The four native and factor-four cap responses for ph018 and ph019 passed
the frozen development-window parity check, exact angular replay and count
conservation checks. Supported BGS_BRIGHT source rows at 0.01 ≤ z < 0.15:
ph018 NGC 1,713,232; ph018 SGC 692,642; ph019 NGC 1,686,768; ph019 SGC
692,086. These are catalogue rows in the input, not independent replicates
or counts of scored cells. The largest relative change across the four caps
in either total counts or random-expected counts after coarsening was
3.44e-10. Evidence: the four `RESPONSE_COMPLETE.json` receipts under
`$SCRATCH/abacus/e2e_field_v3/lowz_cfm_blind_confirmation_v1/{ph018,ph019}/{NGC,SGC}/`;
each binds the frozen release, observation and angular payloads, selection,
and two output hashes. The interrupted file was not used. No matter truth
was read and no posterior predictions were generated. Geometry registration
and observation-only prediction remain prerequisites to any blind score.

## 2026-11-23 — Paper 3 blind confirmation authorized; no test outcomes yet

The user released ph018 and ph019 for one test of the frozen seed-17 **CFM**.
The release does not change the shared training split or open either phase
for Paper 2 model selection. Register observation/random-derived geometry;
freeze the CFM and matched baseline predictions before reading matter truth.
32 draws per cap per phase, 128 total. No retuning, DESI inference, or phase
replacement. The two phases, not the draws or cells, are the independent units.
The corrected native and factor-four response products must first be built:
an older observed catalogue or angular map is not by itself a CFM-ready input.
Release: `configs/lowz_cfm_confirmation_release_v1.json`; it binds the existing
development freeze without overwriting it. Authorization is not a calibration result.

## 2026-11-23 — CFM matched observation benchmark and draw diagnostics (Paper 3)

| Metric | Split type | Phase/sky set | z range | Artifact |
|---|---|---|---|---|
| CFM fair CRPS skill over training-only smoothed counts: 16.8% density, 22.0%, 20.3%, 26.1% ascending eigenvalues | development, 344,302 supported registered cells, cell weighting | ph006/012/013, NGC+SGC | [0.01,0.55) | `lowz_finish_scorecard_61848915/SCORECARD.json` |
| Empirical 5–95 percentile coverage CFM .869/.850/.855/.847, reference .857/.865/.853/.857; CFM narrower in all four fields | same | same | [0.01,0.55) | `lowz_count_reference_61848915/MATCHED_PERCENTILE90.json` |
| Regional shear-spread error −0.97/−0.96/−1.32 posterior SD; 24/32, 25/32, 14/32 cores covered | development, historical full-core geometry, not supported-voxel metric | ph006/012/013 respectively, both caps | registered science pairs, not a per-voxel z cut | `lowz_finish_scorecard_61848915/SCORECARD.json` |
| Highest local k-bin median pair draw/truth power 1.22/1.22/1.11 | development, supported paired cores, not whole-cap P(k) | same phase order | [0.01,0.55) | `lowz_dev_density_shapes_61848915/SHAPES.json` |

Artifacts under Scratch `abacus/e2e_field_v3/`. Benchmark fitted on 20
training phases with phase-held-out residuals; per-cell benchmark is not a
coherent density-to-tides generator. Phase is the replication unit. No DESI
inference or mock retraining. Formulas, limitations and paired figure links:
`docs/paper3_lowz_cfm_development.md`.

Closure: mean signed bias in posterior SD, original / matched true-density
control / remainder, is +.161/+.107/+.054 for λ1 and −.143/−.087/−.056 for λ3
(development, supported registered cells, ph006/012/013 both caps, [0.01,0.55),
`lowz_dev_oracle_density_v1/CLOSURE_READOUT.json`). For regional shear spread
on the historical 96 cores it is −1.084/−.723/−.361 SD. True density replaces
finite model cells only; same frozen exterior, no true exterior. One exterior
seed per phase/cap; combined operator/exterior diagnostic, not a correction.

## 2026-11-22 — CFM individual-draw contrast and mock-to-Loa input check

For 48 registered core pairs (ph006/012/013, both caps, supported cells,
0.01≤z<0.55), the median across pairs of median-draw/truth spatial SD is
0.983; the corresponding 95th-minus-5th percentile ratio is 0.996. These
are local contrast checks, not recovered phases of Fourier modes or evidence
for joint calibration. Individual draws, truth, mean and SD are shown on
matched slices. Original calibration replayed exactly; no new CFM draws.

On common NSIDE256 cap/PHOTSYS random-supported pixels, Loa v2.1 quality25
BGS_BRIGHT / actual ph006 Kibo-v1 observed CFM mock counts in five shells
(.01,.15,.25,.35,.45,.55) are SGC 0.962/1.031/1.086/1.277/1.964
and NGC 1.030/1.027/1.113/1.274/1.918. One phase and one random per
release: not a selection correction, equivalence test, nor DESI calibration.
Do not treat adding low-z tracers as resolving high-z population mismatch.
Keep a matched-observation transfer gate distinct from sealed mock tests.
See `docs/paper3_lowz_cfm_development.md` for the keyed metrics and receipts.

## 2026-11-22 — coherent development CFM: marginal coverage versus regional reliability

Evidence A: `$SCRATCH/abacus/e2e_field_v3/lowz_calibration_61647276/CALIBRATION.json`.
32 independent sampler seeds per cap/phase, observation-only conditioning;
full-box truth for scoring. Central order-statistic interval (3rd to 30th
draw) has nominal coverage 27/33. Values ordered as density, λ1, λ2, λ3.

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Coverage 83.95%, 81.86%, 82.33%, 81.48%; mean widths 0.6109, 0.2367, 0.2512, 0.2933 | development, supported registered cells, cell-weighted, both caps | ph006/012/013 | [0.01,0.55) | A |
| Coverage 87.01%, 83.52%, 85.29%, 84.41%; 81,783 scored cells | same development cell weighting | ph006/012/013 | [0.01,0.15) | A |
| Fair CRPS 0.1196, 0.0474, 0.0508, 0.0620 | development, supported registered cells, cell-weighted, both caps | ph006/012/013 | [0.01,0.55) | A |

Regional density TARP at nominal 0.80 (reference width 0.25): 0.866 for
two-core means, 0.762 for eight subregions; at width 1.0: 0.847 and 0.792.
Among 248 cells assigned knot probability ≥0.8, mean prediction 0.900,
true knot frequency 0.802. These are descriptive findings across three
independent mock phases, not 344,302 independent trials. Not a full-field
calibration proof or a comparison against a matched baseline.

## 2026-11-22 — corrected encoder comparison and transformer continuation

Freeze the seed-42 window-attention epoch-1 and P12-A epoch-4 validation
scorecards in docs/evidence/p12/lowz_encoder_epoch1_window_attention.json
and lowz_encoder_epoch4_p12a.json. These cover all three physical eigenvalues,
three development phases and four shells. At epoch 1 U-Net leads on macro
lambda1 R² (0.435058 vs 0.381385); do not rank its epoch 4 against epoch 1.

Approved continuation 61786757 submitted on one 80 GB A100, 32 CPUs,
desi_g/shared, 24h, Scratch, no requeue. Pending priority at submission.
Resume in the original 61664810 output using pinned 71307f5, from the
epoch-2 pause at cursor 300912 / 346364, step 647276; no preflight replay.
Do not count historical graph job 61662008 (p10_multiphase/training_contract)
in the corrected z=0.01–0.55 table. Corrected host-cone job is 61685645.
At user request, historical job 61662008 was cancelled; Slurm accounting
confirmed CANCELLED after 04:51:39. Its products are excluded. Corrected
jobs 61685645 and 61786757 remained pending and were not modified.

## 2026-11-20 — first corrected host-cone G-PATCH production segment submitted

Slurm accepted **61685645** (initial state PENDING/Priority; no start
estimate). Launcher `8893f77` stages the benchmarked trainer `449c60d`,
explicitly calls `main(host_cone=True)`, and checks both the eight-patch
equivalence and 256-update/24-group timing receipts plus five data bindings.
Fresh seed 42 on corrected z=0.01–0.55 data; four-epoch learning-rate
schedule with only this first segment approved. One A100 (40/80 GB eligible),
32 CPUs, desi_g/shared (Slurm gpu_shared), Scratch, 24 hours; Requeue=0.
Checkpoints every 256 updates. No automatic retry, dependency, or second
segment. Log: `$SCRATCH/abacus/gpatch-lowz-s42-61685645.log`. Output root
on start: `$SCRATCH/abacus/lowz_gpatch_s42_61685645`. At the measured
rate the first segment is expected to cover ~14% of an epoch, not produce
an epoch validation score. Submission does not establish optimizer progress.

At submission, P12-A epoch 3 was running (>186k/346,364 updates); epoch 4
was waiting on it. Current corrected full-development reference is epoch 2
(λ1/λ2/λ3 macro R² 0.509229/0.567746/0.577865). Corrected large-kernel,
shifted-window and LitePT jobs remain queued. No matched multi-encoder
ranking yet; do not count historical graph runs or technical benchmarks.

## 2026-11-20 — exact host cone passes matched benchmark; prefer for next G-PATCH fit

Tmux-owned job `61683377` completed 0:0 in 14m13s and released its 80 GB
A100. Two ph000 training patches and six ph006/012/013 development groups
passed the real-data topology, feature and ownership checks before timing.
Maximum absolute difference in frozen-checkpoint scored predictions was
2.98e-7. Same seed, 256 completed updates; the registered 64→256 interval
took 339.59s vs 475.60s (0.5654 vs 0.4037 updates/s). **1.40× throughput,
28.6% less training time**, faster in all twelve matched 16-update windows.
At 346,364 updates/epoch this projects to 170.2 vs 238.3 single-A100 hours
before validation, not an observed full epoch. Single benchmark per variant,
not interleaved; cache and device effects are not isolated.

Same 24 validation groups, cores, row/node counts and 217,200 scored
galaxies against the baseline. Calls took 158.70s vs 217.39s (1.37×);
retained 72.52% of sampled directed edges. Slurm sampled 9,686 MiB GPU
(baseline 10,746 MiB), while host RSS remained ~56.1 GiB for both;
the cone run includes its additional oracle. No full-panel validation
cost, trained-model R² or ranking is established. Use the host cone for
the next **separately approved** production segment, with these bindings;
the previously prepared canonical-only launcher is not that configuration.
No production job was submitted. Full receipts:
`docs/evidence/p12/lowz_gpatch_host_cone_61683377.json` and
`docs/evidence/p12/lowz_gpatch_gpu_gate_61675946.json`.

## 2026-11-20 — matched G-PATCH host-cone benchmark allocated

User selected the one-hour host-cone benchmark, not production. Interactive
job `61683377` on `nid200304` is owned by tmux `lowz_host_cone_1120` on
`login16` (one 80 GB A100, 32 CPUs, desi_g/shared_interactive, Scratch).
Zero existing interactive slots were occupied before launch. The wrapper
ran with `--run 449c60da50e1d567aa8f007400c3fa1ee4391d35 --host-cone`;
base GPU receipt hash and corrected loader bindings passed before launch.
Scratch evidence: `$SCRATCH/abacus/lowz_gpatch_gpu_61683377/`. Read the real
patch gate before the 256-update/24-group timing comparison. No automatic
retry or production handoff; the allocation exits when the step ends.

## 2026-11-20 — first-segment launcher for the passed G-PATCH configuration

Prepared but not submitted: `workflows/abacus_tweb/lowz_gpatch_first_segment.slurm`.
The fresh seed-42 run pins receiver-streamed trainer `6b126dc` and the
canonical host extractor from diagnostic 61675946, not the optional host
cone. It preserves the four-epoch schedule and 256-update checkpoint
cadence in a new job-specific Scratch directory. A 24-hour single-GPU
segment may end with a budget pause, not an epoch score: accept exit 75
only alongside a nonempty checkpoint and internally consistent pause
receipt. No dependency chain, automatic retry or requeue. Shell syntax
and the read-only `--check` passed against the six hashed live receipts/data
bindings; no production workload has run by virtue of this check.

## 2026-11-20 — qualify the optional G-PATCH host extractor before pricing it

The corrected GPU diagnostic now accepts an explicit `--host-cone` mode;
the default remains the full canonical CPU extractor. The mode first verifies
the exact 61675946 baseline receipt and frozen 256-update checkpoint. On two
training cores (opposite caps, ph000) and six development groups (one per
phase/cap, largest non-stress group from the original timing panel), require
identical node IDs, features, ownership masks, ordered directed IDs,
endpoints and attributes on the independently reconstructed three-hop
receiver set. Require the frozen network's owned-row predictions to agree
in FP32 (rtol 2e-4, atol 3e-5). Only then time the same 256 seed-42
updates and 24 full/stress sample groups; reject changes to grouping, core
IDs, row/node counts, epoch length, or timing window before reporting speed
ratios. This compares total runtime including CPU loading; cache order and
single-run variability still apply. Stochastic optimization is not expected
to be bitwise identical between extractors. Three focused single-thread CPU
tests, Python syntax, and shell syntax passed. No real-patch result, speedup
claim, compute submission or change to the production configuration here.

## 2026-11-20 — corrected receiver-streamed G-PATCH GPU diagnostic passed

Job 61675946 completed 0:0 in 18m07s (single 80 GB A100, revision
`6b126dc`, canonical CPU extractor). All 256 optimizer updates completed;
checkpoint cursor/optimizer schedule checked and file SHA-256 independently
rechecked: 6f67ae9e3e632ae0fe3c438ee707c8f4801f347e59c673f20aadaadee7c835cf.
Updates 64→256 took 475.60s (0.40370 updates/s). Applied to 346,364 updates,
the short-window projection is **238.3 A100-hours per epoch before
validation**. Four epochs would be ~953 training-only hours at that rate;
24h buys ~34.9k updates, ~10% of an epoch. Dense patches vary greatly;
these are budget estimates, not a convergence prediction or a commitment.

All 24 sampled development groups passed independent P12-A parent-row
identity, finite output, shape and uniqueness checks (four per phase/cap
including all six max-owned stress groups). Total 217,200 owned rows;
largest patch 89,317,234 directed edges. The sampled inference calls summed
to 217.39s; deliberately nonrandom group selection is not a full validation
timing or an R² estimate. All 21,876,905 rows must still be scored for ranking.
PyTorch peaks: 4.51 GiB training, 5.48 GiB including inference; Slurm
sampled 10,746 MiB device and 58,796,972 KiB host (~56.1 GiB). Either
40 or 80 GB is reasonable for a bounded segment; full-panel memory fit is
not guaranteed. No production job or automatic continuation authorized by
this diagnostic. Full receipt: `docs/evidence/p12/lowz_gpatch_gpu_gate_61675946.json`.

## 2026-11-20 — exact host-side G-PATCH cone prototype (not the running configuration)

Receiver-streaming job 61675946 passed the former 47,196,542-edge failure
and recorded 144 updates with a cumulative 4,841,787,392 B PyTorch peak.
Sampled host RSS reached 49,702,100 KiB. The existing CPU extractor still
collects incident IDs for every four-hop node, looks up endpoint pairs,
tests membership, and duplicates all induced edge attributes in both
directions before the GPU discards irrelevant messages.

An **optional**, unbound extractor in `lowz_graph_host_cone.py` uses the
bidirectional two-pass dependency instead: retain node features through
distance four and all incoming edges at receivers through distance three.
It queries incidence only through distance three and gathers directed
IDs/attributes in blocks, preserving the canonical forward-then-reverse
order and reverse-feature convention. Only the declared owned outputs
are equivalent; outer-halo node outputs are not scientific readouts.
No neighbor sampling. On a small branched graph with a fourth-shell
lateral edge and an isolated scored node, two CPU tests passed for node
and directed-edge identities, edge attributes, both owned scores and all
parameter/input gradients (dropout off; removed edge gradients zero);
mixed caps rejected. Real mock equivalence, timing, memory and stochastic
training behavior have **not** been measured for this variant. It is not
enabled in the running test or selected for production.

## 2026-11-20 — corrected G-PATCH: 47.2M-edge failure and receiver-streamed repair

Job `61675084` failed (1:0, 5m59s). The corrected replay passed the
20,906,438-edge patch and 16 completed optimizer updates, then hit a
110,789-node/47,196,542-directed-edge patch. The concatenation of all
weighted edges requested 14.07 GiB with 13.83 GiB free on the 80 GB A100.
The first repair had checkpointed internal activations but still constructed
a patch-wide E×80 tensor. The 64→256 timing interval and all validation
groups are absent. Do not infer R² or an epoch cost from this failure.
Source/log: aedd3c7, `$SCRATCH/abacus/lowz_gpatch_gpu_61675084/probe.log`.

For dense patches the new corrected-only path sorts directed edges into
complete receiver neighborhoods. Each group computes its own exact
incoming attention normalization and contributes to both endpoint sums.
It recomputes first-layer edge states with the same dropout seed where
needed by layer two; it does not store patch-wide edge latents. The required
receiver sets are traced backward from the declared output rows, including
the incoming normalization neighbors of outgoing messages. No neighbor
sampling, change to supervised rows, gradient accumulation across optimizer
steps, or modification to the historical graph or live grid trainers.
Rows not requested from the partial readout are marked NaN. The graph
index and raw features still scale with patch size; compute-node time,
host memory and end-to-end GPU fit remain unverified.

Six one-thread CPU tests passed: reference outputs and parameter/input
gradients on partial and complete readouts; receiver closure when degree
exceeds chunk size; checkpointed dropout replay versus uncheckpointed
streaming; and an operator trace detecting patch-wide edge latents in
forward/backward (none on the tested graph). The diagnostic now preserves
16-update timings and CUDA high-water marks even on later failure.
The previous job released its allocation; no automatic retry or production.

After separate approval, Slurm allocated the receiver-streaming diagnostic:
`61675946` on `nid200301`, tmux `lowz_gp_stream_1120`, one 80 GB A100,
32 CPUs, desi_g/shared_interactive, Scratch, one hour. CPU gate and input
hashes passed before launch. Wrapper `lowz_gpatch_gpu_step.sh --run
6b126dc329474f6c80035bc3821b20fddee93b13`; artifacts under
`$SCRATCH/abacus/lowz_gpatch_gpu_61675946/`. No retries or production.

## 2026-11-20 — dense corrected G-PATCH activation OOM; bounded-activation repair

Job `61673881` failed (1:0, 2m53s). It was an **80 GB** A100. Before
the first 16-update log, the training forward requested a 6.94 GiB concatenation
of edge/sender/receiver activations; PyTorch already held 71.06 GiB and
the device reported 3.61 GiB free. No 256-update checkpoint, measured rate,
validation group, or R². See `$SCRATCH/abacus/lowz_gpatch_gpu_61673881/probe.log`.
No automatic retry. Reducing validation group size would not fix this training failure.

The corrected graph wrapper now uses the original network up to 65,536
directed edges, then chunks edge MLPs and attention logits and checkpoints
edge computations and message passes. Receiver softmax and both node sums
are still global across the patch. No change in graph, selected galaxies,
parameter shapes, objective, or supervised core per optimizer step.
In three small CPU tests, FP64 outputs and input/parameter gradients agreed
with the original in evaluation and dropout-free training (rtol 1e-9,
atol 1e-11). With dropout active, chunked checkpoint versus uncheckpointed
chunked training reproduced gradients and RNG state. Chunking does **not**
promise the original monolithic dropout realization. These tests do not
establish GPU memory fit or throughput. A new diagnostic needs approval.
For interpretation of future inference timing: the full panel uses
4,318 / 4,326 / 4,348 four-core groups in ph006/012/013; the diagnostic
oversamples dense groups and is not a random validation-time sample.

FP32 CPU mechanism check at repair `aedd3c7`: seeded (42) 64-node,
769-directed-edge random graph, full 80-channel/8-head/two-pass models,
dropout off, chunk width forced to 64 to exercise 13 chunks. The maximum
absolute prediction difference was 1.34e-7; over 136 input and parameter
gradient tensors it was 1.49e-8 (squared-output mean loss). Autograd
saved-tensor hooks around forward, deduplicating backing storage and
excluding parameters/inputs, saw 8,982,480 bytes for the original and
553,600 bytes for the repaired model (16.2× less). This measures tensors
retained for backward, **not** transient peak allocation, the GPU allocator,
or a bound for a real patch; the fresh GPU gate is still required.

After separate human approval the repaired diagnostic started: job
`61675084` on `nid200256`, tmux `lowz_gp_repair_1120`, single 80 GB
A100, 32 CPUs, desi_g/shared_interactive, one-hour cap, no automatic
retry. The step rechecked the view and transform and invokes
`lowz_gpatch_gpu_step.sh --run aedd3c76884e7d58946fbd2b5a6f1054ccd0327e`.
Log and measurements: `$SCRATCH/abacus/lowz_gpatch_gpu_61675084/`.
Allocation verified; no test result or production fit implied.

## 2026-11-20 — corrected G-PATCH loader passed; GPU diagnostic started

CPU job `61668072` completed (0:0). The read-only launch gate passed for
the corrected 23-phase view: both cap probes per phase, the exact 20-phase
training-only normalization set, and the view and transform file hashes.
Receipt: `$SCRATCH/abacus/lowz_graph_adapters_61668072/GRAPH_LOADER_CHECKED.json`.
The parent Delaunay boundary audit finds 536/485/498 supervised galaxies
directly adjacent to excluded parent rows in ph006/012/013: 1,519 of
21,876,905 development galaxies. This is a geometry diagnostic, not leakage
of validation labels or a measured effect on R².

The conditional one-hour diagnostic was allocated as `61673881` on
`nid200269`, one A100, 32 CPUs, desi_g/shared_interactive, tmux session
`lowz_gpatch_gate_1120`, wrapper revision `c84a4fca`. Output root:
`$SCRATCH/abacus/lowz_gpatch_gpu_61673881`. Scope: 256 matched training
updates and 24 sampled validation groups; no full-panel score or production
launch follows automatically. The allocation start alone is not a test pass.

## 2026-11-20 — conditional corrected G-PATCH GPU handoff

`workflows/abacus_tweb/lowz_gpatch_gpu_step.sh --check` is a read-only
pre-allocation gate: require 61668072 COMPLETED 0:0, the 23 expected
visible phases, transformed patches in both caps of each phase, the exact
training-only fit set, and matching graph/transform receipt hashes.
`--run <revision>` stages a detached source checkout and executes just the
256-update / 24-group diagnostic in the approved GPU step. Shell syntax
passed; the live pre-allocation check correctly refused the nonterminal
CPU job. This is not a positive loader pass or a GPU launch receipt.

## 2026-11-20 — which P12-A epochs can support the full matched scorecard

Epoch 1 completed all three development phases, but the original full
per-phase/per-shell/per-eigenvalue JSON is not in the production run
directory: best_validation_report.json is now epoch 2. The epoch-1 history
does preserve the primary λ1 macro (0.4350582585) and its four phase-averaged
shell scores (0.508111, 0.482167, 0.459674, 0.290280). These are usable
for a like-for-like primary-score comparison; they cannot reconstruct the
36 detailed scores. Do not fill the missing cells with best-epoch values.
The original pre-validation epoch-1 checkpoint still matches migration.json:
SHA256 6ceb15b449e0751757dfecff082af98becb7093f1c96e90d0aaac56e98bd5231,
cursor/step 346364. It permits an isolated validation-only replay should
the full epoch-1 panel become necessary. No replay is required for the
full epoch-2 comparison: live report hash 8ab9a5816146a9b13da20d638a57ef09da85d04711ae7182839b7a19bfba4b0c
matches `docs/evidence/p12/lowz_encoder_epoch2_p12a.json`.

## 2026-11-20 — measured reason to retain 80 GB for historical G-PATCH

Historical ph006 validation + 500 resumed updates (61659392.0) used
48,356 MiB peak GPU memory in Slurm. Its epoch-3 report records a cumulative
45,276,058,112 allocated CUDA bytes and a largest validation group of
8,551,158 directed edges. Both exceed-40-GB memory readings concern the
historical run, not a measurement on the corrected contracts. Leave
61662008's existing 80 GB constraint intact; no scheduler change.

The approved corrected GPU preflight still evaluates eight real groups
per development phase (four per cap). Within that count, include each
cap's largest group by owned row count and its final partial group where
present. An independent enumeration using only P12-A ownership metadata
confirmed that all six maxima are included (SGC/NGC: ph006 37,659/38,198;
ph012 26,510/35,403; ph013 27,749/49,520). Row counts are not upper bounds
on four-hop edges or VRAM. Record training throughput before inference and
record actual device capacity and per-group peak allocation; a successful
training-only timing receipt is not a pass of the grouped validation gate.

## 2026-11-20 — first corrected LitePT production segment submitted

After explicit acceptance of stochastic rather than numerically identical
restarts: job **61671100**, fresh seed 42, measured trainer fc0b407,
launcher/readout 1d198c7, 4-epoch cosine schedule. Slurm confirms a single
40/80 GB A100, 32 CPUs, desi_g/shared, Scratch, 24 h maximum and no
requeue. Initially pending for priority. No previous technical weights
were imported, no follow-on job authorized. Separately approved: one
one-hour conditional G-PATCH GPU check, only after CPU 61668072 completes
successfully and its full transformed-loader receipt verifies. No corrected
G-PATCH GPU allocation or held-out R² at this check.

## 2026-11-20 — measured GPU cost at matched P12-A scorecard epochs

For the cost-vs-R² comparison use actual allocation elapsed time, not
the epoch-history invocation timer: epoch 1's history was written by the
validation-only recovery process. Slurm allocation rows (one A100 each):
61548250 43,332 s, including the failed original validation attempt;
61581030 6,163 s, successful validation at the same 346,364 updates;
61581047 47,368 s, epoch 2 train + validation. Thus the λ1 shell/phase
macro R² points are 0.435058 at 13.749 cumulative allocated A100-h and
0.509229 at 26.906 h (13.158 h incremental). Excludes queue time,
preflights, CPU data preparation and the ongoing epoch 3; includes startup,
validation, and the actual recovery cost. These are allocation costs, not
kernel-active GPU times or retrospective best-epoch comparisons.

Grid probe 61659884 ran all three 64-update tests in **one** 225 s Slurm
step. Run-manifest to canary-marker UTC deltas are 17.39 s reference,
12.61 s large kernel, 10.46 s window attention, including checkpoint I/O
but excluding per-arm setup before manifest creation. Fixed test order,
cache effects and absence of a full validation pass preclude treating
these intervals as per-epoch cost or evidence one architecture is faster.

## 2026-11-20 — corrected low-z graph unions complete in all 23 visible phases

CPU 61664731 completed 0:0 in 52m27s. Independently rechecked the phase
set against the authoritative 20 training + 3 development assignments, all
23 phase manifest hashes against their receipts, context counts, 14.78 Mpc
radius, and addition of retained Delaunay and radius-only pair counts.
Totals: 168,851,467 context nodes and 7,507,944,999 undirected pairs summed
over phase-local graphs; context nodes are not the supervised evaluation
row count. No sealed phases. Scratch `abacus/lowz_graph_unions_61664731/ALL_UNIONS_READY.json`,
SHA256 8514f7f16bd2eb93059b33e8f00f43dd8fe942fd04f024f214851be6f818edd5.
The downstream job 61668072 can now build and validate patch indices and
training-only normalization; this union receipt is not an encoder score.

## 2026-11-20 — retain full per-epoch point-model reports for matched ranking

The G-PATCH overlay links the same base readiness marker, target transform
and phase contracts as P12-A, so a distinct graph feature transform does
not require weakening the scorecard's row/split checks. The original
trainer only retained a detailed report when the selection score improved;
the history row alone cannot reconstruct all 36 phase/shell/eigenvalue
scores for a non-best epoch. New G-PATCH and LitePT production entrypoints
now archive the existing full report at each completed development evaluation.
No change to training, selection, the sealed split, or running/queued jobs.
The reader prefers that exact epoch's archive and still cross-checks it
against the completed epoch history. Two focused tests passed. Replaying
the real P12-A epoch-2 report through the archive and reader reproduced
all 36 scores and the frozen macro triple exactly, without new inference.

## 2026-11-20 — native LitePT shared-checkpoint replay and epoch cost

GPU job 61668057 completed 0:0, 9m33s. At update 40 both cold processes
received the identical checkpoint (SHA 5e33b9c2a5b9c0a4e0de68467672ab8b9b9f499a92df3b6dd5de7d834ac43e9a).
All three reached update 48 with identical Torch CPU/CUDA RNG states,
scheduler, shell-row counts, and first resumed loss. Final update losses
(warm/B/C) were 2.082227/2.084267/2.084149. The strict model/optimizer
replay gate **failed**, even cold vs cold; this rules out a discrepancy
unique to the warm-vs-resume boundary, but does not establish that resuming
has no effect on R². No specific kernel has been identified as the cause.
Receipt: `abacus/lowz_litept_fork_61668057/FORK_DIAGNOSTIC_COMPLETE.json`.

384 native training updates took 218.434 s (1.758/s); the matched 346,364
updates project to 54.7 A100-hours/epoch **before validation**. Max allocated
tensor memory at update 512 was 16,569,569,792 bytes. The staged first-segment
launcher uses the measured source fc0b407 and the original 4-epoch LR
schedule; it starts clean, not from a diagnostic fork, and authorizes no
continuation by itself. A single 24-hour segment is not expected to produce
an epoch score. Interpret any accepted continuation as stochastic.

## 2026-11-20 — widen grid GPU eligibility; preserve LitePT voxel identities

The first 64 matched core updates of the two grid variants covered an
80³ patch (equal to the largest spatial patch across train/development).
Peak allocated tensor memory was 2,139,496,448 bytes for large-kernel CNN
and 1,559,075,328 bytes for window attention. The largest supervised
population in those updates was 20,495 vs 28,816 over the whole contract;
this is headroom evidence, not a 40 GB whole-run guarantee. With explicit
approval both still-pending jobs (61664814 / 61664810 respectively) were
changed in place to gpu&a100. Slurm verified original IDs and submit times,
one GPU/32 CPUs each, desi_g/shared, 24 hours, Scratch, Requeue=0. Prefer
40/80 GB eligibility for future A100 requests unless memory warrants 80 GB.

LitePT voxel packing now sorts occupied integer keys instead of sorting
three-column rows and sums features in input order using indexed bins.
The reference test compares coordinates, occupied-voxel count, grid order,
averaged features, and every galaxy's inverse index for float32/64, repeat
points, negative coordinates, and half/whole-Mpc cells. All arrays agreed
exactly. A single-thread, synthetic 20k-point microbenchmark took 3.58 ms vs
28.48 ms for the old packer (best of three two-call pairs). This is a CPU
preprocessing measurement only: no change to the pinned LitePT run, no
end-to-end GPU speedup or held-out score claimed.

## 2026-11-20 — graph qualification batch queued; LitePT common-checkpoint timing launched

G-PATCH adapter/normalization batch 61668072 (desi/regular, six-hour cap)
is held behind afterok:61664731 and pins c3b9712. The upstream union job
has verified 15/23 visible phases at this check. Native LitePT probe
61668057 started on nid200376 in a tmux-owned one-hour window, diagnostic
731f5d4 against original trainer fc0b407. Neither job is a production
encoder fit. Future G-PATCH GPU preflight entrypoint prices the actual first
256 matched updates and checks physical row ownership for eight grouped
validation samples in each development phase, without computing subset R².
Group-identity and final partial-group smoke checks passed; GPU not submitted.

## 2026-11-20 — corrected ph002 graph passes independent patch extraction

CPU 61666488 completed 0:0 in 13m26s (step MaxRSS 7,776,624 KiB).
The checked phase contains 329,057,667 undirected edges. SGC core 2808:
74 P12-A loss galaxies, 2,230 context nodes, 31,064 directed messages.
NGC core 12349: 452 loss galaxies, 7,049 nodes, 161,356 messages.
In each case a separate four-scan traversal of the source pairs recovered
the identical node set and induced edge IDs, and loss rows matched the
corrected P12-A core exactly. The 4.2 GiB index reuses the radius files
in place. Receipt `abacus/lowz_patch_diagnostic_61666488/ph002/PATCH_GEOMETRY_READY.json`;
union SHA a032c6ad0446bb122a127dd517f057745a9a081c1d52024a3dbf78f615ed4ea9
independently rechecked. This proves two real patches, not all-phase
qualification, training-only normalization, or an encoder validation score.

## 2026-11-20 — stage visible-phase graph campaign and bound claim about inputs

`lowz_graph_campaign.sh` requires a complete 23-union receipt and passing
ph002 patch oracle before scaling. It builds the remaining adapters, fits
training-only features, binds the immutable P12-A core contracts, then
checks transformed CPU inputs for both caps on every visible phase. It
also records how many in-context nodes have direct parent-Delaunay edges
to excluded rows: filtering a parent triangulation is not a new
context-only triangulation. Same held-out galaxies and split do not mean
identical engineered inputs: score the encoder pipelines as actually run.
No full graph campaign or training result implied by this launcher.

## 2026-11-20 — isolate checkpoint boundary from independent-start drift in LitePT

New diagnostic starts from the existing uninterrupted step 32 and pins its
original trainer and native kernels. Capture step 40 while continuing to
48; compare it with two cold resumes from the byte-identical step-40 file
at the same path, including optimizer, model, RNG, sampler and accumulator
differences. Record warm/cold separately from cold/cold, with unchanged
1e-5/1e-7 tolerance. A timed 384-update interval (128–512) excludes startup
and validation and informs a production budget. Total 496 updates counted
including duplicate continuations. Not a held-out measurement or a retry
of the previous failed independent-start comparison.

## 2026-11-20 — corrected G-PATCH normalization and isolated trainer view prepared

`lowz_graph_normalize.py` samples 100,000 nodes and canonical edges per
training phase and cap (20 phases only), fits the historical seven-feature
Box-Cox / edge transforms anew, and uses the corrected P12-A observed
redshift-bin selection for feature eight. No held-out phases used for fit;
development is application only; no sealed phase is opened. Outside the
supported radial bins the selection curve itself is zero before the log
floor. Geometry uses phase-local observational parent-graph metrics,
not tidal labels. `lowz_gpatch_train.py` binds a separate Scratch graph
view to the exact corrected core, target, and split files and uses the
unchanged Arm-A objective and complete-phase scorer. Future CSR builds
fill RAM before one sequential Scratch write; the running pilot is unchanged.
Five focused tests passed (including a small synthetic transform fit).
No real 20-phase transform fit, G-PATCH optimizer update or R² yet.

## 2026-11-20 — LitePT fixed-input repeat diagnostic and graph pilot receipts

GPU 61666487 completed 0:0 in 44s. For the four ph002 cores (69/1/7/4
supervised galaxies), both modes gave identical repeated predictions, zero
gradient elements outside rtol 1e-5 / atol 1e-7, and worst absolute gradient
differences 4.66e-8 (native) vs 4.10e-8 (deterministic attention). No
optimizer update. This is not evidence of deterministic multi-step training
or that FlashAttention caused the earlier divergence. Source and raw records:
`abacus/lowz_repeat_diagnostic_61666487/REPEAT_DIAGNOSTIC_COMPLETE.json`.
CPU patch pilot 61666488 started on nid200175; independent four-hop audit
required before scaling up.

## 2026-11-20 — freeze two independent point-model diagnostic steps

One-hour CPU ph002 CSR/closure audit and 30-minute A100 native versus
deterministic-attention repeat probe, source 2a1aa99. Private Scratch
outputs; distinct receipts for complete measurements vs scientific success.
Neither task updates model parameters or authorizes a training launch.

## 2026-11-20 — LitePT matched-loop numerical gate failed before restart

61665541 FAILED 1:0 in 4m54s. Both trajectories processed 32 updates
(second split at 16); comparison did not pass. Step-1 objectives and
gradient norms match; step-2 preclip norms differ (3.94482994 vs
3.94480443). At step 16 the objectives are 4.99367952 vs 4.96163607,
already before resume. At step 32 the first checked discrepant weight
tensor had max absolute difference 0.0148534. Neither independent-run
determinism nor restart equivalence is established; do not relax the gate
or promote to production. Logs in `abacus/lowz_litept_matched_61665541`.
New fixed-input, fixed-weight, buffer- and RNG-restored gradient probe
isolates within-process repeatability and compares the upstream default
to explicit deterministic FlashAttention backward. This is a candidate
mechanism, not an attribution; no optimizer updates or retry submitted.

## 2026-11-20 — corrected graph patch-index pilot prepared

`lowz_graph_patch_index.py` indexes the filtered parent Delaunay table and
the existing two corrected radius-only files with one incident-edge CSR.
Keeping the radius tables in place avoids a second ~7.2 GiB copy on ph002.
The pilot compares both cap patches against a separate four-scan traversal
that never reads the CSR, checks the induced edges and P12-A loss rows,
and emits no readiness marker on failure. Synthetic disconnected/cyclic
multi-table test passed; real catalogue execution still required.
Raw parent-geometry features are not fitted or training-ready.

## 2026-11-20 — freeze a common epoch-2 comparison point before best-report turnover

The corrected P12-A checkpoint at update 692728, seed 42, scored all
21,876,905 authoritative rows on ph006/012/013. Equal-weight mean across
the 12 phase-shell cells: R² 0.509229 / 0.567746 / 0.577865 for λ1/2/3.
Full per-cell scores, counts, epoch-order, source-report and data hashes:
`docs/evidence/p12/lowz_encoder_epoch2_p12a.json`. The scorecard reader
checks the complete-phase scorer's reports and rejects unmatched epochs,
row counts, and evaluation bindings. One reference score is not a ranking.

## 2026-11-20 — matched LitePT-S adapter; corrected grid and CPU submissions

CPU batch 61664731 started; pending 61662009 and 61662012 were cancelled
with zero elapsed time. Replacements: large-kernel 61664814, shifted-window
61664810, from the original 64-update checkpoints, launcher 6f862c8.
The LitePT-S training entry uses the unchanged P12-A phase/core sampler,
weights, target scaler, optimizer, schedule and complete-phase validation;
only observation packing and the encoder differ. Private LitePT Python
resolves the old factorial module's astronomy imports via read-only fallback
to cosmic_env. Registered technical comparison: 32 uninterrupted vs 16+16,
weights and optimizer rtol 1e-5 / atol 1e-7. Tmux-owned interactive
request 61665541 (one 80 GB A100, up to one hour, no retries), launcher
fc0b407; pending for resources at submission check. No held-out LitePT score.

## 2026-11-20 — corrected grid snapshot and remaining phase-union build

Confirmed that the two grid jobs' original sparse checkout at 71307f5 omits
the relative split-policy file required by TRAINING_LOADER_READY. Adding
`configs` to the checkout restores the exact bound file: both preflight
source contracts verify and the actual loader opens the 20/3 split. No
change to model source, checkpoints, or data. New serial CPU batch launcher
reuses the verified ph002 product and builds the other 22 visible unions
from the tested pilot; it only emits the aggregate receipt after verifying
all 23 component manifest hashes. Sealed phases are excluded.

## 2026-11-20 — native LitePT-S eight-update GPU preflight passed

61662989 completed 0:0 in 2m48s including isolated dependency install.
LITEPT_PREFLIGHT_PASS.json verifies eight unique ph002 training cores, 954
authoritative galaxy rows, finite losses and gradient norms, and peak torch
allocation 3,556,175,360 bytes on the sampled patches only. Used upstream
PyTorch PointROPE fallback on GPU with FlashAttention and spconv; no pretrained
segmentation weights. Scratch environment and receipts under
`abacus/lowz_litept_preflight_61662989`. No held-out scores, convergence,
production checkpoint, full-epoch throughput or all-core memory bound implied.

## 2026-11-20 — corrected ph002 graph-union gate passed

61662908 completed 0:0 in 2m33s (step MaxRSS 29904108 KiB). Independent
manifest SHA-256 matches CORRECTED_UNION_READY. In ph002, 7,369,722 context
galaxies give 56,176,778 context Delaunay pairs plus 272,880,889 new radius
pairs = 329,057,667 union pairs across the two disconnected caps. This
validates the one-phase geometry/union rebuild, not yet an exact patch
adapter, fitted transform, G-PATCH training checkpoint or validation R2.

## 2026-11-20 — corrected ph002 graph and official LitePT-S preflights launched

CPU 61662908 rebuilds the corrected ph002 union against lowz_points_61662493;
initial geometry checks passed. GPU 61662989 provisions a private Scratch venv
then attempts eight ph002 updates with official LitePT-S. Two independent
two-hour interactive windows, no resubmission. Launcher 708e609. Terminal
gates: `abacus/lowz_graph_union_61662908/CORRECTED_UNION_READY.json` and
`abacus/lowz_litept_preflight_61662989/LITEPT_PREFLIGHT_PASS.json`.
Launch is not a validation result or a held-out R2 measurement.

## 2026-11-20 — corrected point index passes matched-parent gate; neither point model trained yet

CPU job 61662493 completed 0:0 in 4m08s: Scratch
`abacus/lowz_points_61662493/INDEX_READY.json`, all 20 training and 3 development
phases. Exact development parent sets match P12-A: 7,261,727 / 7,339,923 /
7,275,255 (006/012/013), including 7,102,471 below z=0.15. All authoritative
parents unique per phase, cap checked, 12 neighborhood extractions per phase;
sealed 018/019 not read. Old ph006 union has 6,248,640 context nodes vs new
7,329,765. Rebuild corrected radius union and exact graph adapter; do not reuse
old context or normalization. Official prs-eth/LitePT source pinned at
436d04801c8151faebe66a1b2d368a9711e7e6aa. Regression wrapper uses inverse
voxel mapping and P12-A observation channels; sparse environment/GPU checks
pending. No model comparison or validation scores from point-index success.

## 2026-11-20 — three encoder production segments submitted

Launcher 53ee521: historical G-PATCH 61662008, corrected low-z large-kernel
CNN 61662009, corrected low-z window attention 61662012. Each requests one
80 GB A100, 32 CPUs, desi_g/shared, Scratch, 24 hours, no requeue or retry.
All three pending for priority at launch check; no production scores yet.
P12-A reference job 61581049 was running and was not modified.

## 2026-11-20 — G-PATCH replay and three grid smoke tests passed; production segments prepared

61659392 replayed ph006 macro lambda1 R2 0.469858376801 vs archived
0.469858376968; saved historical epoch 4 cursor 500 / global step 253838.
61659884 reached update 64 for each corrected low-z grid arm, with no
validation or ranking. Separate jobs preserve both preflight outputs.
encoder_production_segment.sh resumes from verified full optimizer, RNG and
scheduler states, with exact trainer source digests. The historical segment
ends no later than update 400000 (cosine minimum), not a convergence claim.
Any continuation beyond that point needs a separately identified nonzero
LR schedule. Both fresh grid challenger runs follow the registered four-epoch
seed-42 schedule against the existing P12-A reference; rank on matched
completed epochs, not on partial traces. First batch segments only; no
automatic retry. This entry is preparation evidence, not a launch receipt.

## 2026-11-20 — encoder comparison: historical restart and corrected grid challengers

Job 61659392: one-hour historical seed-42 G-PATCH preflight, original
37bef3a source and five training phases; replay ph006 epoch 3, then 500
epoch-4 updates. Separate Scratch output gpatch_restart_61659392. Do not
interpret launch as success or as a corrected low-z graph fit.

Grid challenger entrypoint p12a_encoder_sweep.py leaves active trainer
sources untouched. Reference, added large-kernel depthwise residual blocks,
and shifted-window attention bottleneck: matched BRIGHT inputs, loss, point
head, seed and sampler. Reduced-width CPU odd-shape forward/backward and
finite eval checks passed. Design inspirations: MedNeXt (arXiv:2303.09975),
Swin UNETR (2201.01266), DarkAI (2501.12621); these are controlled
ablations, not pretrained reproductions. LitePT (CVPR 2026) is a point
challenger pending corrected point-contract audit. No science ranking yet.
First GPU grid gate: 64 identical updates per arm, throughput/memory only;
for ranking require all three dev phases, equal-shell lambda1 R2, all
eigenvalues and shell scores, matched update and GPU-hour curves, and
replicated finalist seeds. No access to sealed evaluation truth.

## 2026-11-20 — P12-A encoder comparison: local CPU probe, not a production ranking

P10 historical re-read: at epoch 3 / 253,338 updates, ph006 four-shell
lambda1 R2 is 0.39758 for arm_a_r0_v1/unet and 0.46986 for
g_schedule_canary_lr2e4_v1/graph (G ahead in each shell). The schedules
differ; the 0.57310 U result is epoch 20, not the age-matched comparator.
The inductive G ceiling was not measured. No transductive results admitted.

Historical shell cross-check from the two `epoch_history.jsonl` files:
at identical epoch-3 order and step, G minus U on ph006 is +0.041206,
+0.053011, +0.070261, +0.124652 in increasing redshift. The largest
gap is in z=0.45–0.55 (0.341635 vs 0.216984); it accounts for 43% of
the summed four-shell improvement, but G improved in all four. U first
reached those respective G epoch-3 scores at epochs 6, 4, 6, 5. This
is evidence about early learning on the old five-phase training set,
not a convergence ranking: graph and U-Net used initial LRs 0.0002 and
0.002 and different schedules. These values exclude z<0.15.

Single-thread local-stencil probe on corrected p12a_lowz_20261029_v1
training_contract_v1. Sample 32 distinct eligible cores per phase, up to 40
unique assigned parents/core uniformly (numpy default_rng(4700+phase));
round authoritative fractional index, exclude 2-cell grid borders. Predict
physical lambda1 from a flattened 5^3 log1p(counts) cube, mean apodized
exposure over cube, and parent redshift. StandardScaler fitted on train
only. Train ph002/003/004/005 (1038/883/634/984); dev ph006/012/013
(712/864/840). Equal-weight R2 over 3 phases x 4 shells, not pooled:
ridge(alpha=100) 0.11732; ExtraTrees(24 trees, depth 9, min leaf 5,
seed 17) 0.14444; tiny Conv3d(1->8->8, valid 3^3, SiLU), plus the two
scalar features through a 16-unit SiLU head, 0.27714/0.21670 (seeds
17/42, standardized train target, AdamW .002, shuffled batch 128,
10 epochs). These inputs omit the production selection correction; this is
a spatial versus tabular micro-test, not a comparison to the production
encoder, a GNN replay, or evidence of a ceiling. No sealed phase opened.

## 2026-11-20 — approved development calibration ensemble submitted (not scored)

32 coherent draws separately for each cap of ph006/012/013. Reuse both
ph006 draw-zero fields. Gate 61646642 (SGC replay + new draw one) checks
supported-cell density and ordered eigenvalue replay and nontrivial change.
After both succeed: 61646793/61646799 run NGC/SGC draw zero for ph012/013;
after all four succeed: 61646846/61646847 supply remaining NGC/SGC draws.
61647276 depends on both large arrays; checks all 192 unique field/tide
receipts and hashes before scoring. No retries; ph018/019 remain sealed.
Sources: 5ed6c27, bae4ecc, 2033573. Output on success:
/pscratch/sd/d/dkololgi/abacus/e2e_field_v3/lowz_calibration_61647276/CALIBRATION.json
and six cap/phase map panels. Total maximum 472.90 additional A100-hours
including gate and readout, below approved 480. Draws use 64 evaluations
per stage, sampled coarse and fresh fine noise; indexed conditioned exterior.
Cell- and observed-count-weighted marginal ranks, order-statistic coverage,
width, bias, fair CRPS, class reliability, fair Brier and class-fraction ranks;
joint density TARP and fair energy on supported core/subregion means.
These subregions are not the historical extended patch blocks. Scores apply
to registered supported locations in coherent fields, not every cap voxel;
three phases are the replication units. No baseline improvement or calibration
claim from queue state. Synthetic direct fair-CRPS and rank-count checks passed.

## 2026-11-20 — ph006 coherent draw-zero visual audit; ensemble calibration pending

Recovery 61610899 completed 0:0 in 2:57:22. NGC draw-zero class agreement
63.79% (60,617 supported scored cells), 75.68% below z=0.15 (13,945 cells);
SGC 66.39%/73.18%. Draw-zero density RMSE NGC/SGC 0.3819/0.3652.
Matched fixed central slices of all 16 registered pairs inspected;
docs/figures/lowz_ph006_draw_zero/{NGC,SGC}.png. Same mask, redshift cut,
density scale, and threshold 0.2 for truth and draw. Visible location and
class differences cannot establish underdispersion or joint calibration.
Historical CFM diagnostics included finite-draw marginal ranks/intervals,
fair CRPS, random-reference TARP for registered regional vectors, joint
energy scores, class-frequency reliability/fair Brier, randomized discrete
fraction ranks, cell vs galaxy weighting and exterior/operator controls.
Use phases as replicates; correlated selected cases are not textbook iid SBC.
No new posterior draws or scheduler submissions in this audit.

## 2026-11-19 — ph006 SGC scored; NGC-only recovery pending

The user relaxed job 61582948 to either A100 memory size. The allocation
ended FAILED (1:0) after 3:31:33 on nid001832. The 20-phase, 2,560-patch
exterior prior was fitted and frozen before inference; PRIOR.json SHA-256
1d1a2d8a6f21b13ff6336e95e0b59da4fec734481033cb3d4a3638810db1782f.
The SGC draw completed density, free-space tides and full-box scoring in
~92 minutes. Receipt: /pscratch/sd/d/dkololgi/abacus/e2e_field_v3/lowz_cap_draw_61582948/SGC/SCORES.json.
At 53,845 supported registered cells over 0.01 <= z < 0.55, density RMSE
was 0.3652 and T-web class agreement 66.39%; for the 13,316 cells below
0.15 these were 0.2273 and 73.18%. One draw, one cap: not posterior
coverage, a full-sky evaluation, or a measured ensemble budget.

NGC failed during fine integration on the 40 GB A100; no NGC density
checkpoint survived. Authorized recovery 61610899 uses the same verified
ph006_draw_source_JwpP1b snapshot and frozen prior. Its submitted batch
script omits the prior-fit command, loops over NGC only (density, tides,
score), requests gpu&a100&hbm80g, 32 logical CPUs, desi_g/shared, Scratch,
4 hours, no requeue. Status at this entry: PENDING, elapsed zero. Do not
rerun SGC or launch the ensemble before checking NGC scores and accounting.

## 2026-11-19 — ph006 one-draw-per-cap boundary run submitted, not scored

Job 61582948: one shared 80 GB A100, 32 logical CPUs, desi_g/shared,
Scratch, six hours total, no requeue. Fixed helper snapshot
/pscratch/sd/d/dkololgi/abacus/ph006_draw_source_JwpP1b with
coarse_source_61551798 production imports. Fit the frozen three-scale
log-density prior on 20 training phases only; use one identical prior for
SGC and NGC. One coherent observation-conditioned draw per cap, 64 model
evaluations per stage. Preserve finite density cells; 32-cell conditioned
exterior, free-space cuboid tidal operator, no additional R7 smoothing.
Score the uncorrected cell-average tidal operator against periodic full-box
truth at supported registered cores, retaining low-z rows. This is not the
subcell-corrected readout or a calibration ensemble. Last check: pending.
Verify both SCORES.json files, density/tide receipts, job log and accounting
before making any result or cost claim. No ensemble authorized.

## 2026-11-19 — Corrected CFM shared-canvas engineering check, both caps

Shared 80 GB A100 job 61582135 (nid200257) completed both steps 0:0 and
released after 2:55. Frozen coarse_source_61551798 production imports; new
lowz_canvas_check.py and lowz_canvas_extent_check.py. No truth read. Receipts
under /pscratch/sd/d/dkololgi/abacus/e2e_field_v3/lowz_canvas_check_61582135.
On ph006 NGC/SGC the trained EMA one-window coarse and endpoint outputs
equal the patch references at 8 NFE. Two-window decoded density overlaps
agree exactly over 215040/218880 cells; max relative block-mass errors
3.86e-16/4.02e-16 (upper bounds). Occupied galaxy tiles over [0.01,0.55)
plus registered cores give 7195 windows across ph006/012/013, both caps.
Timing on actual cap extents with eight active windows at four evaluations
per stage: 2.50 s combined per cap; peak allocated CUDA tensors 2.96/2.48
GiB, not the full observation cache. Sequential one-draw extrapolation at
64 evaluations per stage: ~10 A100-h per draw over six caps, ~640 A100-h
for 64 draws, excluding preparation, streamed IO, tides and scoring. No
full-cap ensemble generated, no calibration claim and no final-phase reads.

## 2026-11-19 — P12-A epoch-gated recovery windows

Cancelled 61577997 while PENDING (zero elapsed). Epoch 1 validation allocation
61581030, tmux p12a-epoch1-validation on login16, 4h shared_interactive.
Resume is restricted to epoch-1 cursor 346364; no epoch-1 optimizer updates.
On successful validation, checkpoint epoch 2 cursor zero before returning.
Epochs 2/3/4: shared batch 61581047/61581049/61581051 respectively, 14h
each, afterok chain plus per-epoch history/checkpoint guards; no requeues.
The 46 GPU-hour cap is cumulative across the four allocations. Submission
records scheduling, not a validation result.

Result: validation job 61581030 completed 0:0 in 1:42:43, at the original
step 346364. All authoritative rows were scored with zero patch failures:
ph006 7,261,727 (shell-macro lambda1 R² 0.4418), ph012 7,339,923 (0.4340),
ph013 7,275,255 (0.4294). Equal-phase mean 0.4351. Epoch 2 resumed without
repeating epoch 1; at 23:36 GMT job 61581047 had logged 178,161/346,364
epoch-2 updates. Epochs 3 and 4 remained dependency-pending.

## 2026-11-19 — Combined low-z seed-17 CFM: three-patch solver pilot complete

Both production EMA checkpoints verified; observed local/wide inputs only,
independent coarse/fine noise per draw, matched seeds across solver levels.
Job 61580056 on nid200257 completed 0:0 in 4:08 and released. Receipts:
Scratch e2e_field_v3/lowz_patch_pilot_61580056 under abacus; runner
workflows/sbi/lowz_patch_solver_pilot.py with coarse_source_61551798 imports.
One patch per development phase (006 low-z boundary, 012 low-z interior,
013 high-z interior), local+wide free-space tides with unit exterior applied
equally to draws and scoring truth. Max relative block mass error 4.41e-16
(upper bound). With matched noise, density mean absolute change fell from
0.030–0.038 to 0.014–0.0174 across successive solver doublings. At 16 coarse
steps/32 fine NFE, 4 to 8 draws shifted density coverage by 16–19 percentage
points. No calibrated coverage, baseline comparison, supported-voxel low-z
result or full-cap claim. At 32 coarse steps/64 fine NFE measured 4.95 s/draw
including local tides: 48 domains x 64 draws projects to 4.22 A100-h before
baseline and run overhead. Full run not launched; final phases sealed.

## 2026-11-19 — P12-A corrected whole-phase validation recovery

61548250 completed all 346,364 epoch-1 optimizer updates, then failed in the
legacy spatial diagnostic. Corrected assignments deliberately have fold=-1
and no internal superblock/boundary metadata. Only for the bound whole-phase
schema, mark these diagnostics unavailable and label shells from the bound P1
redshift contract. Preserve exact parent coverage and equal-phase scoring.
14 focused tests passed. Full-encoder recovery 61577997 submitted; original
checkpoint SHA256 6ceb15b449e0751757dfecff082af98becb7093f1c96e90d0aaac56e98bd5231.
One-time source migration retains the original artifact and all optimizer/RNG
state. Validation must cover ph006/012/013 before epoch 2; submission is not
evidence that this gate has passed. No omitted-phase fits or sealed-phase reads.

## 2026-11-19 — Combined low-z CFM: fine fit complete, coarse fit outstanding

Seed-17 fine endpoint job 61534556 completed 32 epochs / 15,360 updates.
That fit alone is not the observation-to-density model. The historical wide
coarse velocity trainer binds an older release and a 13-phase schedule.
For the corrected data, 20 training condition manifests each list 128
distinct paired domains. New entry point: workflows/sbi/lowz_coarse_fit.py.
It binds the fine run and normalizer, starts the coarse weights fresh, and
includes a train-address observation-only coarse-to-fine interface check.
The proposed primary coarse checkpoint follows historical epoch 16 on a
32-epoch learning-rate schedule (20,480 low-z updates at batch two).
GPU preflight 61551766 completed 0:0 in 80 seconds: 24 training steps,
then an observation-only sampled coarse-to-fine draw on ph000 yielding a
finite positive 96x64x64 density patch. Scratch receipt:
abacus/e2e_field_v3/lowz_coarse_preflight_61551766/PREFLIGHT.json.
Steps 2–24 averaged 1.03 s/update (~5.85 A100-hours projected for 20,480
updates, excluding startup/IO variation). Fresh seed-17 coarse production
job 61551798 submitted on one shared A100 with an eight-hour cap and no
requeue. Source archive SHA256:
4b8853ae4823747eb9208d33696e3b24f0a9e8885d080693a57ac5454cd18dc3.
The preflight checkpoint is disposable. Verify COARSE_FIT_COMPLETE.json
and both checkpoint hashes before evaluation handoff; no calibration claim.

Closeout: job 61551798 completed 0:0 in 2:11:38, all 20,480 updates.
The production observation-only coarse-to-fine interface check passed.
Both LATEST.pt hashes matched COARSE_FIT_COMPLETE.json under Scratch
abacus/e2e_field_v3/lowz_coarse_velocity_seed17_v1. The fine checkpoint
is in its sibling lowz_unet_endpoint_20261118_seed17 directory. Training
is complete; this interface check alone does not establish calibration.

## 2026-11-18 — Repository handoff: Bind low-z training runs and integrate ordered encoder prefetch

Group the bound input manifest, disposable profiling and restart checks, the 960-domain CFM launcher and the ordered-prefetch P12-A trainer and budget. Production submissions: CFM 61534556, P12-A 61535300; both jobs’ live constraints were relaxed to either A100 memory size. Submission does not establish convergence or posterior calibration.

## 2026-11-18 — Repository handoff: Record low-z campaign execution, recovery and verification

Group the resource and continuation plans, point-selection checks, bounded recovery workers, progress monitoring and final preparation receipts. Historical job-specific commands are provenance, not instructions to relaunch.

## 2026-11-18 — Repository handoff: Prepare low-redshift CFM targets, survey response and loaders

Group the coupled data configuration, survey selection and response construction, geometry caching, target and normalization checks, whole-field loader changes and phase qualification evidence.

## 2026-11-18 — Repository handoff: Prepare low-redshift P12-A response and encoder contracts

Group the observed-redshift contracts, galaxy identity and matched-response adapters, conservative host checks, cross-fit preparation, tests and encoder-input evidence. This is input qualification, not posterior calibration.

## 2026-11-18 — Repository handoff: Version shared-phase migration, galaxy truth and reuse audits

Group the phase registry and migration policy with the galaxy-position truth changes, reuse inventories, preparation scripts, interrupted-run evidence and loader checks for the shared 20/3/2 split.

## 2026-11-18 — Repository handoff: Preserve campaign science record and link GraphWeb handoff

Restore the accumulated October–November campaign record and durable context to version control. GraphWeb_DESI commit e2df159 groups Loa density, tidal, cube and structure diagnostics; these are presentation and sensitivity checks, not a new calibrated VAC. GraphWeb_DESI commit 0ceafe7 records the upstream low-z handoff without adopting new checkpoints or changing observational defaults.

## 2026-11-18 — P12-A integrated ordered prefetch passes mid-epoch restart

On the full low-z contract, tmux-owned A100 job 61534946 compared 24
uninterrupted updates with 11 updates followed by a fresh-process resume
to 24. Loss traces and all compared training state (including weights,
optimizer, scheduler, RNG and cursor) matched exactly. Job completed 0:0
in 3:09. Evidence: Scratch `abacus/p12a_restart_61534946/PASS.json`.
This establishes short mid-epoch restart parity, not convergence or
epoch-boundary parity. No P12-A production fit submitted. Proposed
four-epoch encoder budget: `docs/p12a_prefetch_budget_20261118.md`.

## 2026-11-18 — P12-A ordered one-core lookahead cuts measured update time

Tmux-owned single-A100 profile 61534658 completed 0:0 (93 s allocated).
Four paired blocks alternated run order. Across ph000/008/017, each arm
timed 96 updates after warm-up; per-step losses and final weight hashes
matched exactly in all four pairs. Baseline 0.23290 s/core; one-worker
ordered CPU preparation 0.13179 s/core (1.77x). Prefetch was faster in
both orderings, but second-pass reads benefit from warm data. Revised
update-only estimate: 12.68 A100-h/full encoder epoch, 253.59 A100-h
per full+20 OOF common epoch (223–294 across the four block rates).
Not a full epoch, pipeline integration, or production restart test;
no P12-A fit launched. Source: workflows/sbi/p12a_ordered_profile.py;
paired timings, addresses, losses and hashes: Scratch
abacus/p12a_ordered_profile_61534658/RESULT.json.

## 2026-11-18 — First low-z fine CFM production fit submitted

Explicit approval: one seed-17 3D U-Net clean endpoint, 32 epochs, 1 A100
(80 GB), 32 CPUs, desi_g/shared, Scratch, 3 hours, no requeue or retries.
Job 61534556 submitted, last observed pending priority; not a finished fit.
New lowz_unet_fit launcher streams two domains per update, checks 48 unique
training domains per phase across 20 phases, profiles 40 training spectra,
and writes to a fresh lowz_unet_endpoint_20261118_seed17 directory.
Focused actual-panel and spectral-mean tests passed. Historical loader untouched.
No P12-A GPU resources included. Its full+20 OOF contracts require exactly
20 times the full-only core updates per common epoch. Potential overlap of
HDF5 reads/CPU preparation with GPU work is unmeasured; do not weaken the
held-out design or spend the full multi-fit budget without a decision.

## 2026-11-18 — Low-z single-A100 disposable preflight; no production launch

User approved one hour via tmux; 61534050 on nid200301 completed 0:0 in
80 seconds allocated. Receipts: /pscratch/sd/d/dkololgi/abacus/lowz_gpu_preflight_61534050/
(cfm.json, p12.json, halo48.json). Both one-update checkpoint replays had
zero parameter difference. Training update estimates, not end-to-end timings:
P12 24 timed ph000 cores, 0.29236 s/core, 1.46 GiB peak allocated; 346364
full-fit cores or 6927280 cores across full + 20 omitted-phase fits per common
epoch (28.13 or 562.57 A100-hours respectively). Five halo-48 inference-only
patches 0.44–0.64 s; no summary file writes timed. Fine U-Net clean endpoint:
48 timed uncached two-domain batches, 0.41090 s/update, 2.79 GiB peak;
480 steps/epoch or 1.75 A100-hours per seed for 32 epochs excluding overhead.
These estimates exclude validation, production checkpoint/export I/O, sampling,
coarse-model and posterior fits. Short checks did not validate native full-run
resume. Whole-field pilot launch path still assumes 624 domains, 640 cache limit,
and 26 spectral samples rather than 40 for 20 phases. Adapt and test before
production; no scientific fit, authorization for production, or calibration claim.

## 2026-11-18 — Retraining inputs bound; U-Net clean endpoint first

User selected the low-z encoder contracts and the 3D U-Net clean-endpoint
fine CFM. New binding: configs/lowz_retraining_binding_20261118.json. Preserve
the October preparation plan for provenance; do not use its old dataset as a
runtime default. GPU scope/cost pending approval; neither fit launched.

## 2026-11-18 — Low-z retraining inputs verified; no model fit

Supersedes the November 2 launch status. Job 60684956 completed the outstanding
CFM products, train-only normalization, 23 whole-field finalizations and real
loader checks. On November 18 we checked the per-phase audit, wide-target and
finalization receipts for the 20 training and three development phases. The
loader receipt passes for all 23, with 960 training domains and no final-test
payload opened. Its hashes match the current CFM config, contract module,
whole-field loader, check implementation and normalization receipt.

P12-A: all 21 encoder contract receipt hashes (full + 20 leave-one-phase-out)
match the preparation manifest; 84 actual-loader checks, no sealed phase opened.
These checks establish input readiness, not posterior calibration, model
performance or GPU launch authority. No full scratch-array rehash was performed.
See the [verified handoff](docs/lowz_preparation_checkpoint_20261029.md).

## 2026-11-02 — CFM final preparation continuation launched

60533554 and its step completed 0:0 after 3h29m, pausing for budget before
ph012_whole_targets. 21/23 phases have paired/wide products; ph012 paired
products/audit/wide observations are complete, ph013 preparation remains.
Training-only normalization, all-phase whole-field finalization and loader
checks remain; no training-readiness claim. User explicitly approved another
one-node desi/interactive CPU window, 64-CPU steps, Scratch, up to four hours,
with no training or automatic failed-stage retries and release when done.
60684956 on nid200036 is launched from tmux cfm-finish-20261102 on login34.
Log: /pscratch/sd/d/dkololgi/abacus/lowz_continuation_60684956/cfm.log.
Six focused allowance/resume/cleanup tests passed. Historical stage receipts
and failed P12 host diagnostic are preserved. This is the fifth recorded
completion allocation; the new allowance admits no sixth allocation.


---
*Entries from 2026-10-30 and earlier (20,900+ lines) are archived verbatim in `docs/log_archive/SCIENCE_LOG_2026_pre_nov.md`.*

## 2026-11-29 — Matched encoder sweep readout from saved development products

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Epoch 1, seed 42, macro λ₁ R². P12-A U-Net 0.4351, window attention 0.3814, large-kernel CNN 0.3164 | Whole-phase development, equal phase/shell weighting | ph006/012/013 | [0.01,0.55) | `docs/evidence/p12/encoder_sweep_matched_20261129.json`, epoch1_grid + epoch1_reference_lambda1 |
| Epoch 2, seed 42, macro R² for λ₁/λ₂/λ₃. P12-A U-Net 0.5092/0.5677/0.5779, window 0.4562/0.5368/0.5405 | Whole-phase development, equal phase/shell weighting | ph006/012/013 | [0.01,0.55) | Same file, epoch2_grid |
| After 2,048 updates, seed 42, equal-phase mean λ₁/λ₂/λ₃ R². Host-cone G-PATCH 0.5082/0.5894/0.5944, LitePT-S 0.3943/0.2489/0.1849 | Lowest shell of registered 24-group development diagnostic, identical parent rows per phase, 215,334 rows | ph006/012/013 | [0.01,0.25) | Same file, point_panel |

The point-model diagnostic covers deliberately selected development groups and has a different sampling and optimization budget from the full-phase results. Each comparison used existing validation outputs. The scorecard records scorer, row or assignment bindings and checkpoint provenance.

The five-encoder comparison adds three grid fits to the same point-model readout. All five seed-42 checkpoints reached update 2,048 using the same epoch ordering. Grid inference reproduced each phase’s frozen parent-ID digest.

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Equal-phase λ₁/λ₂/λ₃ R². U-Net 0.4502/0.6214/0.6212, window attention 0.4420/0.6258/0.6274, large-kernel CNN 0.4349/0.6087/0.6089, G-PATCH 0.5082/0.5894/0.5944, LitePT-S 0.3943/0.2489/0.1849 | Seed 42 at update 2,048, lowest shell of the 24-group development diagnostic, 215,334 matched rows | ph006/012/013 | [0.01,0.25) | `docs/evidence/p12/encoder_sweep_matched_20261129.json#five_encoder_panel`, 62266913.0 + 61916473 |

G-PATCH leads on λ₁ in this early low-redshift panel. Window attention has the highest λ₂ and λ₃ point estimates, close to the U-Net. Full-development grid evidence above favors the U-Net at epoch 2.

## 2026-11-30 — The ASTRA ph000 Bright cutsky also underpopulates the high-redshift tail

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Unweighted Bright counts, both caps. Loa 137,300, our Kibo post-FA 70,603, Valeria v0 pre-FA 103,788 and DA3 AltMTL post-FA 90,777. Matterhorn full 159,079 and Nevis test full 159,567 under Loa's quality cuts. Matterhorn Bright clustering 160,074. | same NSIDE256 cap/PHOTSYS pixels supported by all random maps, observed-space redshift, area 13,978.38 deg² | ph000 and DESI | [0.45,0.55) | docs/figures/astra_bgs_nz_20261130/counts.json, footprint 410405895931 |
| After normalizing Valeria’s post-FA Bright counts to each observed sample in the reference shell, the mock has 57.8% of the Loa tail, 59.0% of the Matterhorn full tail and 59.0% of the Nevis full tail | same pixels and selections, ratio of high-shell to reference-shell counts | ph000 and DESI | [0.45,0.55) relative to [0.15,0.25) | docs/figures/astra_bgs_nz_20261130/shell_counts.csv |

The cubic box has a Cartesian z coordinate at snapshot redshift 0.200. The radial test uses Valeria’s Y5 redshift-space cutsky and the corresponding post-AltMTL catalogue. Bright membership was recovered by TARGETID from the fibre-assignment input. Its target bit agreed with R_MAG_APP < 19.5 for every input row. The Bright count already falls short before assignment. This one-phase count comparison leaves the origin of the population difference open. The evidence directory includes the n(z) figure and ten-row primary-catalogue traces for the box, cutsky and assigned galaxies.

## 2026-11-30 — Why the two ph000 Bright tails differ

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Valeria v0 / project v0.1 raw Bright count ratio 0.985 in the reference shell and 1.091 in the tail. Final count ratio 1.178 and 1.286 respectively. Post/pre count retention, Valeria versus project, 84.5% versus 70.7% in the reference shell and 87.5% versus 74.3% in the tail. | observed redshift, unweighted, identical common cap/PHOTSYS pixels, raw IN_Y5 and r<19.5, corresponding final Bright catalogues | ph000 | [0.15,0.25) and [0.45,0.55) | docs/figures/astra_bgs_nz_20261130/shell_counts.csv, mask 410405895931 |

The observing/catalogue stages give Valeria’s mock a higher count across both shells. The additional relative advantage towards high redshift comes from the parent version. A bounded primary-catalogue match on central galaxies at identical FILE_NUM, HALO_INDEX, RA and DEC confirms that apparent magnitudes can move across 19.5 in either direction at fixed cosmological redshift. Five examples from each direction are in docs/figures/astra_bgs_nz_20261130/parent_version_trace.csv. Their selection illustrates crossings and does not estimate their prevalence. The split between targeting masks, tile history, fibre assignment and final selection is unresolved for ph000.

## 2026-11-30 — [code] Valeria's common box is the official BGS v0 mock; CutSky v1 overshoots the Loa tail

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| `vtorresg/astra-mocks-kp/data/cubicbox/BGS_box_ph000.fits` equals `SecondGenMocks/AbacusSummit/CubicBox/BGS/v0/z0.200/.../BGS_box_ph000.fits`: 232,249,800 rows, same 12 columns, 2,002 random rows and a 200k contiguous block bit-identical; only header differs (SRCDIR = the v0 path) | whole box | ph000 | snapshot z=0.200 | this entry (fitsio row comparison) |
| Bright tail fraction N[0.45,0.55)/N[0.15,0.25): CutSky v0 0.0275, v0.1 0.0248, v1 0.0623 vs Loa 0.0494 → 0.557 / 0.502 / 1.263 of Loa; Matterhorn full 0.0483 (0.979 of Loa) | pre-FA raw cutsky, observed Z, R_MAG_APP<19.5; v0/v0.1 IN_Y5!=0, v1 whole table (full sky, no footprint flags); DESI on the common-pixel mask 410405895931. Shape ratio only — footprints differ | ph000 and DESI | [0.45,0.55) relative to [0.15,0.25) | docs/figures/astra_bgs_nz_20261130/cutsky_versions.json (sha 978d9796bf5e), nz_shape_versions.png |
| Mean m−M−DM(Z) of r<19.5 galaxies at z≈0.1 / 0.5: v0 −0.116 / +0.283, v0.1 −0.104 / +0.257, v1 −0.268 / −0.023 | same selections; h-scaled DM, Ωm=0.3138 | ph000 | 0.10–0.11, 0.50–0.51 | same json, ke_mean; v1_trace.csv (10 high-z rows) |

The common cubic box is therefore not an independent mock: both Valeria's cutsky (v0) and ours (v0.1) come from the same AbacusSummit BGS HOD chain, and both lose the tail (shape/Loa 0.82/0.79 at 0.35–0.45, 0.59/0.55 at 0.45–0.50). The z=0.2 box alone cannot show an n(z) problem; the deficit is set by the cutsky magnitude mapping. The later CutSky v1 (Nov 2024, z0.200, 74.7M rows, full sky, r≤20.2) agrees with Loa's shape to z≈0.4 and then overshoots by ~25–35%, with ~0.3 mag smaller m−M−DM at z≈0.5. Galaxies of fixed M_r therefore appear brighter at high z. This points to the k+e/LF-evolution model rather than the halo field, but mean m−M−DM mixes k-correction, evolution and colour mix, so the cause is not isolated. v1 has no Y5/fibre-assigned products here. DR choice does not move the result: Matterhorn and Nevis full Bright share Loa's n(z) shape to within ~2% below z=0.53 (flat ×1.17 amplitude on common pixels), so the deficit is a mock property. Nevis 0.2 now has BGS full and nonKP BGS_BRIGHT-20.7 files. Scripts: astra_nz_cutsky_versions_20261130 on scratch, copied to the evidence directory.

## 2026-11-30 — Bright parent supply across the full VAC range and four DA2 targeting phases

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Pre-assignment r<19.5 count / Loa at high z for v0, v0.1, original archived v0.1 and v1 respectively 0.768, 0.704, 2.204 and 1.881. All ten alternative HOD samples in each active v0 and v0.1 release retain the high-shell deficit. Official v1 surpasses Loa, Matterhorn and Nevis in all 54 pooled bins, with shortages in a few nearby SGC bins. | Unweighted observed-space counts, identical NSIDE256 cap/PHOTSYS pixels from the November transfer screen. Apply the common sky mask to every full parent, with no extra native Y5 flag. | ph000 | [0.45,0.55) and 0.01-wide bins over [0.01,0.55) | docs/figures/cutsky_parent_nz_20261130/shell_counts.csv and fine_bin_checks.csv, mask 410405895931 |
| The Piat DA2 forFA Bright bit agrees with r<19.5 for every row tested. All four phases supply the pooled Loa count in every fine bin. ph006 supplies all three observed references in every bin of each cap. ph013 falls slightly below pooled DR3 at 0.03≤z<0.04. | Same pixels, native pre-assignment target bits and RSDZ, independently counted per phase | ph000/006/012/013 | [0.01,0.55), bins of 0.01 | same mask and fine_bin_checks.csv |
| Holi BGS v2 observed / Loa, pooled: 1.081, 1.037, 1.040, 1.032, 1.016 in the five broad shells. In the two bins below 0.03 the ratios are 2.780 and 1.841. | Mock ZWARN0 Bright vs Loa quality25, common pixels intersected with Holi full-target occupancy | Holi mock0 and Loa | [0.01,0.55) | docs/figures/cutsky_parent_nz_20261130/holi_observed.json |

The official v1 cutsky and the accessible Piat DA2 targeting series address the missing high-z supply. Their actual observing-stage transfer and spatial population fidelity remain unvalidated. The DA2 directory lists 25 forFA files. The two overlapping North/South producer files have separate selection provenance. Source inputs and example primary rows are in manifest.json and primary_row_trace.csv alongside the tables.

## 2026-11-30 — Epoch-matched encoder learning curves

| metric | split_type | phase_set | z_range | artifact_id |
|---|---|---|---|---|
| Macro λ₁ R², seed 42. Epoch 2: U-Net 0.5092, window 0.4562, large-kernel 0.4165. Epoch 3: U-Net 0.5666, window 0.5381 | Whole-phase development, equal phase and shell weights | ph006/012/013 | [0.01,0.55) | [scorecard](docs/evidence/p12/encoder_sweep_matched_20261129.json) (development_curves_20261130) |

The window model narrowed its λ₁ gap to the U-Net between epochs 2 and 3. The point encoders have yet to complete their first whole-phase validation. The early low-redshift panel is a separate diagnostic.

## 2026-12-02 — LitePT-S inference normalization

The epoch-1 seed-42 checkpoint trained one patch at a time. Switching its 13 backbone BatchNorm layers from running moments to current-patch moments recovered predictive signal with weights held fixed. The implementation matched the isolated intervention exactly on a disjoint set of development patches with the forward RNG paired per core. Singleton layers retain their stored moments. Training and checkpoint keys are preserved.

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Macro physical R² (λ₁, λ₂, λ₃), equal shell and phase weights. Running moments (−0.1061, −0.0642, −0.0418), patch moments (0.2105, 0.2759, 0.2567) | Paired disjoint development confirmation sample, 192,563 galaxies | ph006/012/013 | [0.01,0.55) | [litept_patch_normalization_20261202, confirmation](docs/evidence/p12/litept_patch_normalization_20261202.json) |

Full-development scoring and convergence remain open. The pinned training job uses the original evaluation rule, including for best-checkpoint selection.

## 2026-12-05 — Frozen P12-A v2 runs on CPU under the registered sampling interventions

Maximum absolute CPU vs archived GPU encoder difference | same parent rows, development replay (two SGC rows and one NGC row) | ph006 | corrected [0.01,0.55) contract, not a shell-wide measurement | /pscratch/sd/d/dkololgi/abacus/p12a_cpu_view_62698398/PILOT_COMPLETE.json. Differences were 2.54e-7 or less in SGC and 4.77e-7 or less in NGC, below 2e-6. Readback verified 109 SGC and one NGC common query across all 19 arms per cap, with finite ordered posterior draws and the intended survey covariate changes. This is encoder numerical parity and posterior pipeline integrity, not draw-by-draw GPU posterior parity or evidence for sampling robustness. No change to VACv2.

## 2026-12-09 — Paper II Loa slice and cell-centre support audit

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| 1,764 Bright parent entries with a recorded redshift, 1,749 quality-selected, 1,668 with posteriors. All 81 withheld rows have angular support at the target and lack it at the enclosing cell centre. | Exact original NGC slice, RA [130,150), Dec [-9,-8), unit weights, sorted TARGETID SHA-256 72e4e465c65c2be62ba450050bf56ea80666f3d02d592311d7eb18ecdc87a203 | Loa v2 | [0.10,0.25) | [Parent and random counts](docs/figures/paper_ii_20261209/old_slice_ra.csv), [catalogue row trace](docs/figures/paper_ii_20261209/old_slice_rows.csv) |
| Exact replay of archived centre support across each active parent census. The frozen adopted-fold development draw samples contain zero target-inside, centre-outside cases in each phase. | Active parent census and its separately identified locked development draw subset, both caps, reported within phase | ph006, ph012, ph013 separately | [0.01,0.55) | [Parent counts](docs/figures/paper_ii_20261209/mock_support_population.json), [draw membership](docs/figures/paper_ii_20261209/development_edges.json) |

The original strip contains 43 distinct unrounded redshifts in [0.155,0.156). The neighbouring northern degree contains 74 distinct redshifts in that interval. Angular coverage differs between the strips, and the physical origin of the feature remains unresolved. Measuring posterior performance for excluded edge galaxies requires frozen inference on the discrepant parent IDs with matched mock truth and supported controls. [Audit and ten-row trace](docs/figures/paper_ii_20261209/boundary_review.tex).

## Paper II physical posterior ranks on the frozen blind rows

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Ten-bin total-variation distance from the discrete rank reference in percentage points, ordered λ1, λ2, λ3, gap21, gap32: 0.93, 1.19, 1.38, 1.26, 1.26 | frozen truth-eligible v2, 24,480 unit-weight rows | ph018 | [0.01,0.55) | [readout and row hash](docs/figures/paper_ii_physical_ranks/readout.json) |
| Same metric and ordering: 1.01, 0.76, 0.94, 1.20, 1.07 | frozen truth-eligible v2, 24,470 unit-weight rows | ph019 | [0.01,0.55) | [readout and row hash](docs/figures/paper_ii_physical_ranks/readout.json) |

Direct physical decoding reproduced all individual archived λ1 and transformed-gap ranks. The uppermost first-gap bin changes from excess to deficit across the skies. All three physical ranks lie closer to uniform than both gap ranks only in ph019. The first 10,000 eligible galaxies per phase recover the archived TARP curves. [Per-bin frequencies](docs/figures/paper_ii_physical_ranks/rank_values.csv) and [pointwise cap-stratified spatial bootstrap limits](docs/figures/paper_ii_physical_ranks/tarp_values.csv).

## 2026-12-10 — Joint frozen encoder output in three matched skies

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Sliced Wasserstein distance (0.0364, 0.0350, 0.0040, pair order at right) | supported observed rows, Loa-population standardisation in three-way common sampling cells, primary bins | Loa–ph018, Loa–ph019, ph018–ph019 | [0.01, 0.25) | [paired comparison and balance](docs/figures/paper_ii_encoder_overlap/overlap.csv) |
| Sliced Wasserstein distance (0.0248, 0.0256, 0.0075, pair order at right) | supported observed rows, Loa-population standardisation in three-way common sampling cells, primary bins | Loa–ph018, Loa–ph019, ph018–ph019 | [0.25, 0.35) | [paired comparison and balance](docs/figures/paper_ii_encoder_overlap/overlap.csv) |
| Sliced Wasserstein distance (0.0367, 0.0367, 0.0058, pair order at right) | supported observed rows, Loa-population standardisation in three-way common sampling cells, primary bins | Loa–ph018, Loa–ph019, ph018–ph019 | [0.35, 0.45) | [paired comparison and balance](docs/figures/paper_ii_encoder_overlap/overlap.csv) |
| Sliced Wasserstein distance (0.0283, 0.0290, 0.0195, pair order at right) | supported observed rows, Loa-population standardisation in three-way common sampling cells, primary bins | Loa–ph018, Loa–ph019, ph018–ph019 | [0.45, 0.55) | [paired comparison and balance](docs/figures/paper_ii_encoder_overlap/overlap.csv) |

Below z=0.45 the two Loa distances exceed the mock-pair reference under both matching choices, with larger mean second and third encoder eigenvalues in Loa. In the outer shell tighter matching retains 18.2 per cent of Loa and the Loa–ph019 distance is comparable to the mock-pair value. One pair supplies a descriptive reference. These comparisons do not establish the galaxy–matter relation in DESI.

## 2026-12-17 — Posterior atlas sign correction

Weighted posterior mean minus truth, negative for all three ordered eigenvalues | eligible held-out rows, both caps | ph019 | [0.45,0.55) | [posterior.json, ph019.bias final row](docs/figures/paper2_posterior_shear_figures_20261217/posterior.json). The companion text for atlas Figure 2b reverses the sign. The frozen replay agrees with the archived shell diagnostic. [Source bindings and comparison keys](docs/figures/paper2_posterior_shear_figures_20261217/manifest.json).

## 2026-12-21 — Paper II knot–void quenching efficiency

Standardised excess and efficiency | observed supported mass-complete Zou CIGALE bins | Loa v2 both caps | [0.01,0.55), varying eligibility | [measurements](docs/figures/paper2_quenching_efficiency_202612/measurements.csv). Form the ratio after averaging both fractions over common fine-cell counts. [Replay](docs/figures/paper2_quenching_efficiency_202612/reproduction.csv) recovers all 72 Figure 11 points and errors. In the [15 comparable redshift bins](docs/figures/paper2_quenching_efficiency_202612/mass_endpoints.csv) the highest available mass slice has lower excess and higher central efficiency than the lowest. At fixed log mass [11.25,11.50) the rising excess with redshift has no sustained counterpart in efficiency. Sparse star-forming void weights weaken the first two bins. These are descriptive contrasts with bin-specific spatial regions, without a causal or cross-bin significance interpretation.

## 2026-12-26 — Paper II comparison with Nandi & Pandey, Figure 5

Keep the [mass-complete analysis](docs/figures/paper2_quenching_efficiency_202612/measurements.csv) as the Paper II reference. The following exploratory comparison targets the [SDSS Figure 5](https://arxiv.org/abs/2507.18614) selection. Its galaxy-density Hessian at 8 Mpc with a zero threshold is distinct from the frozen posterior-weighted Loa estimator.

| metric | split_type | phase_set | z_range | artifact_id |
| --- | --- | --- | --- | --- |
| Magnitude-cut survival in log mass [10,10.25), 239/42343 quenched and 3766/87518 star forming | before mass matching, FastSpecFit luminosity, CG_15 labels | Loa both caps | [0.0434,0.1175] | [selection](docs/evidence/loa_quenching_20261226/magnitude_selection.csv) |
| Sheet quenched fraction at log mass 11.117, CG_15 1548/1919 and CG_5 987/1919 | same targets, CG_15 mass bins and galaxy web, change sSFR labels only | Loa both caps | [0.0434,0.1175] | [paired](docs/evidence/loa_quenching_20261226/paired.csv) |
| Highest displayed bin CG_15 quenched counts, sheets 16/18, filaments 19/21, clusters 19/19 | independent photometric selection, matched galaxy web | Loa both caps | [0.0434,0.1175] | [primary](docs/evidence/loa_quenching_20261226/numbers.csv) |

The magnitude cut preferentially selects star-forming low-mass galaxies. The first adaptation used FastSpecFit for luminosity, colour and spectral break, with Zou CG_15 masses and SFRs. Rebinning and removing FastSpecFit did not recover the SDSS high-mass sheet downturn. The replacement used extinction-corrected g,r and GAMA K-corrections. SDSS FSPS properties, u-r, spectral break and Petrosian concentration cuts are not replicated. Approximate edges come from ten plotted centres. The [digitised](docs/evidence/loa_quenching_20261226/fig5_approx.csv) filament fraction at 11.117 is 0.551, correcting the chat transcription of the next bin's 0.578.

Changing only the sSFR labels shifts fractions substantially. Reselecting and rebuilding the web with CG_5 changes the population and leaves only five galaxies in the highest bin. Do not select the estimator by agreement with SDSS. Validate low SFRs independently and repeat the paired check on the original Figure 11 population before attributing the result to environmental physics. Beta intervals condition on one match and rematches reuse galaxies.
