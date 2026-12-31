# RUN_LOG.md — Operational & Slurm Receipt Ledger

2026-12-31: 64273254 nid200006 desi/interactive 64 CPUs 2h limit; all nine srun steps 0:0, released 00:06:56. Code fe4cc58/c0e4b97; cosmic_env, 24 CPUs/step. $SCRATCH/paper2_assembly_20261231: comparison.pdf SHA256 1e5263458c9345960094c8094ff60596fc952e87e77f0cba1e1b8a96b9e4471b, spec sample TARGETIDs sorted by k,q little-endian i8 SHA256 aacee4bd97050357b0a1ec7ecca354afd8355c1db9eab901f87a1e4a2aa93525. Graphify invocation blocked by egress review; scoped local inspection, index refresh deferred.

2026-12-31: 64272356 nid200091 desi/interactive CPU 64 CPUs 1h max, released 00:02:42 exit 0:0. Code bb94af9/e395e61. Step .0 caught CSV rounding at exact physical q cuts; reconstructed pooled quantiles, verified archive, .1 halo_null.py, .2 halo_null_figure.py and .3 halo_null_checks.py passed 0:0 (srun -N1 -n1 -c16 cosmic_env, one BLAS thread). Step .4 Graphify update failed on flock errno 524, global deferred. $SCRATCH/paper2_halo_null_20261231/scores.csv SHA256 1a9eb679049aed801f5e38c5f9cda4b83962a801208dd7241780f77fedf4f377; halo_null.pdf 7e2dae43751dd16bdfa75b353fee821fec600916fb10bdda018aba8324e9a355.

2026-12-31: 64270421 nid200052 desi/interactive 64 CPUs, 2 h maximum, released. Corrected early phase path, FITS endian/column selection and NumPy iterator errors in allocation. Final package step .22 exit 0:0; interactive shell exited 1 after Graphify flock errno 524, global refresh deferred. Code 1c3a742. Five vector pages inspected. $SCRATCH/paper2_halos_20261231/PaperII_halo_review.zip integrity passed, 16,104,083 bytes, SHA256 7680e68d4abf27506926ac840051ecf1249537ca6ff1f8234088ec61da0ed153.

2026-12-26: CPU 63953911 desi/interactive 64 CPUs, 2h ceiling, released. Replayed 72 points, verified stored posterior hashes, all four arms, exact region-zero spline check, reranked and rebalanced jackknives. Vector proofs 3+2 pages. Code a2bdb79. ZIP integrity passed: $SCRATCH/paper2_tidal_quenching_202612/Loa_tidal_quenching.zip SHA256 8397ad7754b1c3c3dc1232964ff2f15b56b254f8b070e3ff47d17e9c0ee6a073. Graphify update failed flock errno 524; global refresh deferred.

2026-12-17: CPU 63360604 released. Initial mask path missing three training phases; rebuilt all using corrected campaign. Scored both phases, training-only references. Outputs $SCRATCH/abacus/shear_63360604/{scores.json,shear.png}.

2026-12-07: Formal CPU inference array 62754069 completed (24/24 exit 0; all 29,921 files and 192 worker receipts present). CPU score array 62816618 submitted, one task per development phase, desi/regular, 64 CPUs/node, 2 h/task, no requeue. Scorer 54a95c9; outputs `$SCRATCH/abacus/p12a_scores_62816618/<phase>/COMPLETE.json`. Counts alone are not an ID readback or calibration result.

2026-12-06: Submitted formal P12-A CPU inference array 62754069, tasks 0–23 (12 concurrent), desi/regular, one CPU node and 128 physical cores per task, 12 h/task, no requeue, zero GPUs. Slurm verified 24 pending tasks on submission. Source 8edae47ad7ffcbcf78ea4960b141d4d318ff1ec6. Output: `$SCRATCH/abacus/p12a_formal_62754069/{ph006,ph012,ph013}/{SGC,NGC}`; require all census core outputs and 192 worker receipts before aggregate scoring. No dependent scoring or retry allocation submitted.

2026-12-06: CPU census 62753301 completed 0:0 in 00:01:02. Formal inference launcher: workflows/sbi/p12a_cpu_formal.slurm; partitions six phase/cap populations among 192 CPU workers, with one atomic output per completed core. No GPU request or job retry. Do not interpret partial shards as a completed phase.

2026-12-05: CPU-only frozen P12-A sampling pilot 62698398 completed and released after 00:05:05; no GPU. Protocol 3d82767, runner bdb784d. Scratch: /pscratch/sd/d/dkololgi/abacus/p12a_cpu_view_62698398/{PILOT_COMPLETE,READBACK}.json. Both caps verified, 38 output shards; no scientific robustness scoring or follow-on submission.

2026-12-03 P12-A supervised parent-only continuation from patch 339248 in /pscratch/sd/d/dkololgi/abacus/p12a_parent16_3Ui3x7eg. Four approved desi_g/regular waves submitted: 62545521 → 62545523 → 62545524 → 62545528. Slurm confirmed afterok dependencies, first pending on priority. Each wave requests 16 A100s on four nodes, 128 logical CPUs/node, four hours, Scratch, no requeue. Target cursor 1385456 (four epochs); per-job logs and continuation.ids in run directory.

Coherent challenger development wave 1, jobs 62507420 and 62507421, detached tmux cfm-dev-caps-0/1. Source 1ae8154, Scratch snapshot/output /pscratch/sd/d/dkololgi/abacus/cfm_dev_caps_07OeJvnU. Slurm verified 16 active one-GPU tasks per job, four exclusive nodes each, desi_g/interactive, four hours maximum, release on exit, no retry. Indices 0–31 of 192, phase = [ph006,ph012,ph013][index%3], cap = [NGC,SGC][(index//3)%2], draw = index//6. Requires per-draw density, tidal and SCORES.json receipts. Further waves require budget confirmation. Development evaluation pending.

62502380: fine-only continuation from the bound 21120 checkpoint of 62499943. Source 807cdc2, detached tmux cfm-fine-more, nid200269, desi_g/shared_interactive, two A100s, 64 logical CPUs, 45 min ceiling. Log /pscratch/sd/d/dkololgi/abacus/cfm_fine_more_91bdX9Xt/run.log. Same 48 development windows and four-epoch stopping rule, maximum terminal step 26880.

62499943: detached cfm-both-extend on nid200381, four A100s, 45 minutes total. Source 4bd46db, logs /pscratch/sd/d/dkololgi/abacus/cfm_extension_5e4mh8tV. Fine resumed and logged updates. Accounting assigned the first two-GPU step all node memory; coarse srun waiting. Launcher subsequently specifies 96G per step for future allocations. Verify both completion receipts and development scores before interpreting stopping points.

2026-12-03 P12-A supervised parent-only encoder segment 62499862, source 8329e7c staged at /pscratch/sd/d/dkololgi/abacus/p12a_parent16_3Ui3x7eg. Four nodes, four A100s and 128 logical CPUs/node, desi_g/regular, four hours, seed 42, no requeue. Single full-fit job; epoch and rolling checkpoints under fit/. OOF fits deferred.

62499226 completed 0:0 in 2m55s on nid200269; detached interactive allocation released. Source 6346261, tmux cfm-plateau, 48 development domains, eight EMA checkpoints, four paired times. Receipt `$SCRATCH/abacus/cfm_plateau/62499226/COMPLETE.json`.

2026-12-02 P12-B continuation submitted from c3731b9 and the 90,200-patch checkpoint in /pscratch/sd/d/dkololgi/abacus/p12b_joint16_tOhJbN5a. Slurm verified 62464325 → 62464327 → 62464330 → 62464332 → 62464333 with afterok dependencies. Each requests four nodes, 16 A100s total, 128 logical CPUs/node, desi_g/regular, Scratch, four hours, no requeue. First pending on priority at submission. Target four total epochs. Comparison 62464096 running separately.

Coarse continuation 62464311 submitted from Scratch snapshot `cfm_extend_09af24e_jhwBdgou` at 09af24e. Slurm confirmed pending for priority, two GPUs, 64 logical CPUs, desi_g/shared, 45 minutes. Resumes 62462294 at 7680 and targets 20480 updates at 1e-5. Fine job 62462296 was scheduler-complete at submission verification.

2026-12-02 matched P12 comparison. Regular job 62463925 cancelled while pending with user approval. Replacement 62464096, tmux p12-compare, desi_g/interactive, nid200277, one node/four GPUs/128 logical CPUs, four-hour limit. Immutable evaluator 92f024e, output and interactive.log in /pscratch/sd/d/dkololgi/abacus/p12compare_x498FmyL. Continuation decision requires matched ph012 and ph013 scores. ph006 reported separately.

2026-12-02 P12-B final loss probe 62463506 released after scoring the final first-segment checkpoint on CPU. Trainer revision 871a736 adds windowed all-rank training-objective logging at checkpoint boundaries for future segments. Syntax and whitespace checks passed.

2026-12-02: Submitted seed-17 parent-view CFM retraining from d9df09a in `/pscratch/sd/d/dkololgi/abacus/cfm_fit_d9df09a_Xv3DPMVb`. Coarse 62462294 (16 epochs), fine 62462296 (32 epochs). Slurm verified both pending for priority, each requesting two GPUs and 64 logical CPUs for 12 hours on desi_g/shared with Scratch. Maximum 48 GPU-hours total, no requeue. Both use the 960-domain panel and depth reference from 62443861. Epoch checkpoints and final receipts go under `$SCRATCH/abacus/cfm_parent_fit_v2/<jobid>/<stage>`.

2026-12-02 CFM parent preparation job 62443861. Detached tmux cfm-parent-four on login21, source a4783bd. Slurm step .0 running four tasks on nid[200167-200170]. Four exclusive CPU nodes, desi/interactive, Scratch, four hours maximum, release on exit, no retry. Log /pscratch/sd/d/dkololgi/abacus/cfm_parent_a4783bd_pGj89LMT/run.log. The 960 parent receipts and final DEPTH_REFERENCE.json belong under /pscratch/sd/d/dkololgi/abacus/cfm_parent_panel_v2/62443861.

2026-12-02 P12-B parent-only joint fit, first distributed segment. Job 62442602, nid002589, tmux p12b-parent-four, desi_g/interactive, four A100s, 128 logical CPUs, 4-hour cap. Immutable b378674 source, stdout run.log and atomic fit/checkpoint.pt under /pscratch/sd/d/dkololgi/abacus/p12b_parent_TGUqO8FZ. Seed 42, one patch per rank, synchronized gradient per four patches, train-only ordered-target transforms and expected-depth reference. Segment checkpoints at the first update, about every 100 patches, epoch boundaries and the time guard. Continuation requires loading the saved cursor, transforms, model and optimizer with the same binding.

2026-12-02: 62433125 and step .0 COMPLETED 0:0; allocation elapsed 00:17:06, step 00:17:04. salloc released the allocation and tmux `cfm-step1-v2` exited; no retry or extra allocation. Both caps present with `passed:true` in `/pscratch/sd/d/dkololgi/abacus/cfm_sampling_step1_v2/62433125/SMOKE_COMPLETE.json`. NGC preparation/update/sample 523.822 s, SGC 439.073 s; maximum Torch allocated GPU memory 1,402,160,128 bytes (not total device usage). Outputs include both input receipts, smoke-only model/EMA checkpoints and density draws. Roughly 0.285 allocated GPU-hours. This measured smoke does not justify requiring an 80-GB GPU for the later training configuration; re-size using batch/optimizer/precision requirements. Repository-wide graph refresh remains deferred to approved compute.

2026-12-02 P12 gates completed: CPU 62433423 COMPLETED 0:0, elapsed 00:02:33 (step 00:02:22); 76 records and COMPLETE.json, SHA-256 7399be6d30d09e898bbeb5bd7cfd7a64f778842c582750f323001e7c310a38c6. GPU 62433580 COMPLETED 0:0, elapsed 00:00:32 (step 00:00:28), nid200317, tmux `p12-gpu-check-v1`, desi_g/shared_interactive, one GPU/32 CPUs, 1-hour cap. Immutable source 9015723 at `/pscratch/sd/d/dkololgi/abacus/p12_gpu_source_lOGiQQEF`, log run.log. Results `/pscratch/sd/d/dkololgi/abacus/p12_sampling_gpu_checks_v1/62433580/COMPLETE.json`; both joint/frozen exact-restart checks pass. Both allocations released, no retries or production fits. Subsequent source-only cleanup detaches logged loss before float conversion (removes warning; no training arithmetic change). Graph refresh remains deferred.

2026-12-02 step-1 follow-up: NGC full-input preparation, coarse/fine update, EMA checkpoint writing and NFE=2 sampled chain passed in 62433125; SGC entered preparation. Smoke artifacts are not science checkpoints. Twelve lightweight tests pass in 3.841 seconds, including observation-only final-depth-reference fitting on a synthetic complete phase/cap panel and rejection of development/incomplete panels. The final reference has not been fit to real full-panel data. Its code update is separate from the bb96ec9 job snapshot.

2026-12-02 P12 approved CPU gate: allocation 62433423, nid200030, desi/interactive, 64 CPUs, 2 h, Scratch, tmux `p12-loader-v1`, no retries. Immutable source 4c2daaa archived at `/pscratch/sd/d/dkololgi/abacus/p12_step1_source_ZMdu0ENf`; log `run.log`. Reuses CFM shared-view receipts `/pscratch/sd/d/dkololgi/abacus/sampling_views_v1/62433125`; P12 output `/pscratch/sd/d/dkololgi/abacus/p12_sampling_checks_v1/62433423`. GPU follow-up (one 40/80-GB A100, 32 CPUs, desi_g/shared_interactive, 1 h) approved but gated on CPU success. Allocation owned by salloc under tmux, one srun, released at script exit. Other jobs untouched.

2026-12-02 P12 continuation: 11 synthetic tests passed (2.111 s test runtime) via cosmic_env `python -m unittest discover -s tests/phase4 -p 'test_p12_sampling*.py' -v`; shell syntax and diff whitespace checks passed. Prepared `run_p12_sampling_loader_check_v1.sh`, which supports reusing hash-verified shared view materializations. Allocation query found CFM interactive 62433125 and two encoder batch jobs; none modified. P12 exact-resource confirmation requested: CPU desi/interactive 64 CPUs 2 h, then gated single-A100 desi_g/shared_interactive 32 CPUs 1 h; tmux, Scratch, release on completion/failure, no automatic retry. No P12 allocation submitted. Graph refresh still deferred to compute.

2026-12-02: user approved step-1 interactive resource tuple explicitly. Job 62433125, nid200296, detached tmux `cfm-step1-v2`: one 80-GB A100, 32 logical CPUs, desi_g/shared_interactive, Scratch, 02:00:00, no retry. salloc owns one srun and releases on script exit. Source bb96ec9 archived under `/pscratch/sd/d/dkololgi/abacus/cfm_step1_source_WzHE4EnM`; log `run.log`. Source-only paired replay produced all four ph000/ph006 NGC/SGC `_crop.json` receipts in `/pscratch/sd/d/dkololgi/abacus/sampling_views_v1/62433125`; full-network smoke is in progress, outputs expected under `/pscratch/sd/d/dkololgi/abacus/cfm_sampling_step1_v2/62433125`. Existing encoder batch jobs untouched. Ten lightweight tests pass (6.546 seconds), including mass aggregation at a partial wide-grid boundary. No scientific training or calibration claim.

2026-12-02 P12 step-1 remote-control recovery: seven focused synthetic tests passed in cosmic_env (3.619 s test runtime; imports additional). Command: `env -u PYTHONPATH -u PYTHONHOME -u LD_PRELOAD PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -m unittest discover -s tests/phase4 -p test_p12_sampling_v1.py -v`. Small U-Net runs on CPU; no catalogue/tree construction, production training or Slurm action. Existing-graph query completed. Repository-wide AST graph refresh deferred to approved compute, consistent with CFM checkpoint; graph freshness not claimed. Real-data loader replay and staged OOF posterior wiring outstanding.

2026-12-02 CFM step-1 recovery: isolated model/training-interface implementation and nine lightweight tests passed in cosmic_env (3.345 seconds, one CPU thread). Command: `env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -m unittest discover -s tests -p 'test_cfm_sampling*.py'`. Covers synthetic response/views, redacted channels, depth perturbation including nonlinear physical mean, positive mass-preserving roundtrip, gradients, shared overlap, EMA update and refusal to overwrite checkpoints. Tiny test doubles exercise the loss/canvas, not full production U-Net forward/backward. No Slurm action. Real-data materializer/depth reference and production smoke remain outstanding. Repository-wide graph refresh deferred to approved compute; no graph freshness claim.

62260454 (desi/interactive CPU, nid200019) completed and released; both steps 0:0. Scripts 84838da / 1371fd7. Scratch graphweb_desi/outputs/loa_v2_properties_62260454. No GPU, refit or blind access.

62254230 completed 0:0 in 00:53:55. All 16 shard receipts and final readback present. DESI_LOA_P12A_LOWZ_V2.fits receipt SHA-256: 57da18c72c4b881c64910f84aa474ca71b8af6c3ac3013033835b76ab7080458.

Loa v2 recovery 62254230, login28 tmux loa_v2_recovery_91386bb. Four interactive desi_g GPU nodes, 16 A100s, four hours maximum. GraphWeb 91386bb; preserve 62234872 inputs and v1. Two supported cores must pass before the 16-way inference; merge/readback and FULL_VAC_COMPLETE.json required in graphweb_desi/catalogs/loa_v2_recovery_62254230. No automatic retry.

Loa v2: 62234872 one CPU node/12h; 62234947[0–15] one A100 each/12h after inputs; 62234966 one CPU node/4h after inference. No retries, no external release. GraphWeb c596041 inputs, c73af58 inference/readback; Illustris a0c0618 model-side snapshot. Scratch graphweb_desi/catalogs/loa_v2_62234872, completion requires FULL_VAC_COMPLETE.json and verified FITS. V1 preserved.

62191061: authorized post-freeze truth and calibration job, four CPU nodes (128 physical cores each), desi/regular, Scratch/CFS read access, four hours maximum, no requeue. Depends afterok on 62190536, itself afterok on 62190393. Source 491de6a. Fail closed unless both phases and both models' 64 shard digests verify; generate native R7 fields, qualify coordinates and identity, join both phases, then paired TARP/SBC readout under $SCRATCH/abacus/p12a_blind_v2_62190393/readout/. Shell syntax / Python compilation passed; access outside the scoring step rejected. Submission is not a result.

Paired P12-A blind confirmation: 62190393, one CPU node / 128 cores, desi/regular, 12h, frozen 44bf462, observation-only rows and shared response basis. After-success 62190536, 4 GPU nodes / 16 A100s, desi_g/regular, 4h, frozen 5d00950. Scratch abacus/p12a_blind_v2_62190393/. No retries; prediction completion requires predictions/BOTH_PHASES_FROZEN.json. No truth join or score yet. Native R7 TWEB_COMPLETE and own-position catalogue receipts not found in the registered ph018/019 production directories; native density path exists. Do not use Paper III truth or historical halo labels instead.

Pre-opening amendment: corrected shell labels, paired v1 comparator registered. JSON parse, Python compile, synthetic boundary/mask test (.15 stays in group 0, .45 enters group 3, .55 excluded) and diff checks passed. No blind rows prepared, sealed payloads read, or jobs launched.

aa04174: observation-only blind row preparation compiles. Confirmed signed-off model identities from development records and existence of both mock observation-only catalogue receipts; no sealed truth access or compute submission at freeze.

P12-A development 2×2 (estimator current/cos150 × encoder full/fold deployment): 62176924 failed at prepare (requirements doc missing from frozen src; no draws), relaunched with the doc added to src as the next allocation; four 4-GPU nodes, desi_g/interactive, one-hour cap, no retry. Source 9205ab6 (`workflows/sbi/lowz_fmpe_dev_deployments.{py,sh}`), frozen copy and log in `$SCRATCH/abacus/p12a_dev_deploy_9205ab6/{src,run.log}`. Locked development rows only; no sealed access. Fold assignment rule fixed in source before any draws.

62176975 COMPLETED 0:0 in 13m20s, released. 32 encoder shards, fold-context parity 0.0 vs p12_encoder_match_bb9a6d4, locked-draw replay 0.0, DEPLOYMENT_RESULT.json present. Diagnostic shell-span bootstrap (desi/interactive CPU, ~10 min) wrote SHELL_SPAN_NOISE.json. Loa v1 VAC verified (desi/interactive CPU): FITS sha256 c21804c7… matches FULL_VAC_COMPLETE.json; 7,813,715 unique TARGETIDs, 7,749,237 supported, z in [0.0100,0.5500); every supported draw index in range and unique per file; 2,000 sampled rows: median(draws) = Q50 to 1.2e-7, draw class frequencies = P_WEB exactly; unsupported rows null; quality bit 32 on all rows. Checks in `$SCRATCH/abacus/vac_v1_check/`.

FMPE budget sweep: smoke 62163082 (1 A100 shared_interactive, COMPLETED 0:0), production 62163190 (4 GPU nodes, desi_g interactive, 1.5 h cap, COMPLETED 0:0 in 35m41s; 12/12 RUN_COMPLETE, 38 score files, FREEZE.json written before fits). Requirements scorer 62165363 (1 node, 4 A100, desi_g interactive, COMPLETED 0:0 in 28m28s; KS replay < 1e-9 asserted for every checkpoint/set). Output `$SCRATCH/abacus/p12a_fmpe_sweep_20261128_095646/{src,runs,scores,requirements,SWEEP_RESULT.json,REQUIREMENTS_RESULT.json}`. All allocations released.

P12-A FMPE holdback ceiling 62162439: desi_g/shared_interactive, nid200269, 1 A100, 32 CPUs, 1 h cap, COMPLETED 0:0 in 3m32s, allocation released. Frozen source copy and log in `$SCRATCH/abacus/p12a_holdback_ceiling_20261128_093816/{src,run.log}`; CEILING_COMPLETE.json present. Python sanity check pointed into cosmic_env. No development sampling or sealed access.

Corrected Loa P12-A full VAC: CPU field build 62157891 (GraphWeb 748f7f2); afterok GPU array 62158093[0-15]; afterok CPU FITS merge 62158097 (GraphWeb fc6edef). Scratch graphweb_desi/catalogs/loa_lowz_62157891/. No automatic retries. FULL_VAC_COMPLETE.json and its FITS checksum are required for delivery; queue state alone is not completion.

62157045 COMPLETED 0:0 in 4m21s; allocation released. Both GOLDEN_PASS.json and INTERNAL_PILOT_COMPLETE.json present. GraphWeb readout check verified all twenty shards and unique row identities.

62157045: tmux loa_lowz_ed373de, nid002612, one GPU / 32 CPUs desi_g/shared_interactive, four hours maximum, no retries. Corrected GraphWeb deployment ed373de; upstream Illustris 19486d9. Log and outputs: $SCRATCH/abacus/loa_lowz_pilot_ed373de{.log,/}. Only GOLDEN_PASS.json permits observer inference; INTERNAL_PILOT_COMPLETE.json indicates all pilot strata processed, not release clearance.

P12-A parity handoff verified: replay implementation 4005bd1, submission receipt 19e89cd, evidence and plots 4804ac3. Both development JSONs and all three PNGs are tracked. No continuation, blind opening or Loa inference submitted as part of this documentation update.

62154873 and 62154874 completed 0:0 in 2m02s/1m48s. Epoch-1 checkpoint SHA-256 6ceb15b449e0751757dfecff082af98becb7093f1c96e90d0aaac56e98bd5231 matched migration receipt. Historical test truth and frozen prediction shards verified.

Epoch-1 parity replay: 62154873/ph012 and 62154874/ph013, 16 GPUs per job, desi_g/interactive, 30 minutes maximum, auto-release, no retry. Source 4005bd1. Outputs `$SCRATCH/abacus/p12_parity_4005bd1`; historical ph001 plots use only previously opened artifacts.

62153758/62153759 exited COMPLETED 0:0 after 10m27s/10m32s, respectively; phase JSON includes all factorial cell means, endpoint checks and paired spatial block estimates.

62153758/ph012 and 62153759/ph013: full/fold factorial encoder swaps, 16 GPUs per job (desi_g/interactive, four nodes, one hour, Scratch, no retry). Frozen f0b48dd; outputs `$SCRATCH/abacus/p12_swaps_f0b48dd/`.

Matched inference 62152889/62152890 completed 0:0 after 5m43s/5m35s; both released. Archive parity maximum zero in each phase; 32 inference shards scored.

Matched development encoder comparison: 62152889/ph012 and 62152890/ph013, four 4-GPU nodes apiece, desi_g/interactive, one-hour cap, Scratch, no retry. tmux match_ph{012,013}_bb9. Revision bb9a6d4, outputs `$SCRATCH/abacus/p12_encoder_match_bb9a6d4/`.

62152258: single A100, desi_g/shared_interactive, 32 CPUs, Scratch, 30-minute maximum, COMPLETED 0:0 after 2m53s. Immutable source 65edc95; p12_gap_65edc95/attribution.json.

CPU replay 62151724: desi/interactive, one node, 16 CPUs, 20-minute limit, released on completion. Source 876ee5c; outputs `$SCRATCH/abacus/p12a_rank_replay_876ee5c/`. No fitting or blind access.

## 2026-11-28 — Corrected FMPE development score

Jobs 62151034/62151035, tmux p12dev{42,43}_6ade76a on login33, four 4-GPU nodes each, desi_g/interactive. Both COMPLETED 0:0 in 49 seconds. Source 6ade76a; raw shards and score reports in `$SCRATCH/abacus/p12a_dev_6ade76a/{42,43}`. No blind or Loa jobs.

## 2026-11-28 — Corrected P12-A posterior assembly and fits

Both allocations returned COMPLETED 0:0 and released their nodes (62150495: 3m14s; 62150494: 3m30s). Both file hashes independently matched the terminal fit receipts.

Jobs 62150495 (seed 42) and 62150494 (seed 43), four GPU nodes each, four A100s per node, desi_g/interactive, Scratch, four hours maximum, no retry. tmux on login33: p12fmpe_0_f036ce3 and p12fmpe_1_f036ce3. Frozen source f036ce3. Each allocation builds ten OOF shards; only the combined 20-phase dataset marker releases the two fits. Logs and receipts: `$SCRATCH/abacus/p12a_oof_fmpe_20261128_f036ce3/`. Submission is not fit completion.

## 2026-11-28 — Paper III CPU audit receipts

Explicitly approved single-node desi interactive CPU steps, 8 logical CPUs, Scratch. Development 62142490, nid200030, one-hour ceiling, allocated 00:02:14, exit 0:0. Frozen Paper III follow-up 62142570, nid200030, 20-minute ceiling, allocated 00:01:48, exit 0:0. Both relinquished after their step. Raw outputs are in /pscratch/sd/d/dkololgi/abacus/e2e_field_v3/paper3_audit_20261128. Development freeze SHA-256 b5e7e9fee9134649612ba7cd382f929bbf2704a1ff885ce7f1cc270066e6b13d. Follow-up freeze c1dfe385bfdbf6f134f35c630e072837b75ea440859ef1a0ee738be629edb3dc. Source, freezes, phase vectors and completion receipts are preserved in docs/evidence/paper3_audit_20261128/replay_bundle.zip.

- 62121276: one desi/interactive CPU node, 8 logical CPUs in the step, Scratch, one-hour ceiling. All 20 training donors and 48 development regions completed; exit zero and allocation released. Source 84cd321; spatial_venue_62121276/ph{006,012,013}.json.

- CPU interactive 62103650, nid200062, desi, Scratch, 2 logical CPUs, 15-minute ceiling; both blind phase outputs passed support counts; exit 0 and allocation relinquished. See docs/paper3_blind_field_handoff.md.

- Loa galaxy-point export and matched blind 32-draw diagnosis: CPU job 62103339 completed 0:0. Products: /pscratch/sd/d/dkololgi/abacus/e2e_field_v3/loa_points_blind_62103339 (NGC/SGC points and ph018/ph019 JSON). No new CFM inference.

## 2026-11-27 — Loa posterior map aggregation

Job 62099144, desi/interactive, nid200014, one CPU node, 32 logical CPUs,
two hours maximum, no retry. Detached tmux loa-maps on login21. One worker
per cap; both created map_62099144 beneath their lowz_loa_response_61911856
cap directories. Require both MAP_COMPLETE.json receipts and verify map values
before reporting completion. Logs: $SCRATCH/abacus/loa-maps-62099144-{0,1}.log.

## 2026-11-27 — Development-only CPU table

62094904 completed exit 0 in 45 seconds on nid200033, tmux p12-dev-table
on login21, desi/interactive, 64 CPUs. Builder ca9995d. Output
`$SCRATCH/abacus/p12a_development_table_62094904/selection_sample.npz`
SHA256 9f792dd000cadffdd72e5270ffa3d6bf172e6f3704aa31006b965acb0b86fef9.

## 2026-11-26 — Flexible 48-hour OOF continuations

All 20 first-stage tasks running. Replaced pending chains with launcher
f0a23c9. Stage 2 requests 48 hours with 24-hour backfill minimum. Stage 3
requests 24 hours and export six hours. Verified 20 aftercorr tasks in each
stage. Arrays (second / third / export), grouped by omitted phases:

- 015–017,020–024: 62047832 / 62047833 / 62047835
- 000: 62047859 / 62047863 / 62047864
- 001–003: 62047872 / 62047879 / 62047882
- 004,005,007,008: 62047884 / 62047885 / 62047886
- 009,010: 62047887 / 62047888 / 62047889
- 011,014: 62047891 / 62047892 / 62047893

## 2026-11-26 — Corrected pending OOF chains and development recovery

Replacement arrays 62037192 through 62037237 (nonconsecutive) use baf0ace.
Verified 20 pending tasks each for stages 2, 3 and export. Development
recovery job 62037278 (1590c6d, six hours, one A100) verifies original
ph006 arrays and then exports ph012/013. Pending at verification.

## 2026-11-25 — Per-fold immediate summary publication

Preserved all first stages. Replaced pending stages 2/3/export for the six
groups below in their original order with arrays 61986117/118/120,
61986121/122/123, 61986124/125/126, 61986127/128/129,
61986169/170/171 and 61986173/174/175 (suffixes abbreviated).
Verified 20 pending tasks per stage and no duplicate downstream tasks.
Launcher f6b1d47 publishes each verified shard under the campaign summaries
directory when six hours remain after training, or in the next allocation.

## 2026-11-25 — Full OOF training and summary export queue

Committed launcher 1e6e3e5. Each fold has up to three 24-hour shared A100
segments (32 CPUs, desi_g, Scratch) and a six-hour terminal export. Later
segments return immediately on completion. Slurm accepted 20 tasks per stage.
Array IDs in stage order (training 1/2/3, export):

- ph015–017/020–024: 61980028/029/030/031 (last three digits abbreviated).
- ph000: 61980054/055/056/057.
- ph001–003: 61980058/059/060/061.
- ph004–005/007–008: 61980062/063/064/078.
- ph009–010: 61980079/080/081/082.
- ph011/014: 61980083/084/085/086.

Fresh eight have no predecessor. Other groups wait for their prior allocations.
Per-task aftercorr dependencies within each new chain. Both interactive pairs
running at verification. No new first-wave start estimate from Slurm.

## 2026-11-25 — Additional interactive OOF phases for December 2 Loa target

Requested two free interactive slots from login18 in tmux. 61979976
(ph009/ph010) and 61979977 (ph011/ph014), source 175905f, each two A100s,
64 CPUs, desi_g/shared_interactive, Scratch, four-hour ceiling, ten-minute
allocation wait, no retries. Initial state pending. tmux sessions and Scratch
allocation logs use oof-ph009-ph010 and oof-ph011-ph014 respectively.

## 2026-11-24 — Four OOF checkpoint continuations queued

Interactive segments 61932924 and 61932921 reached their runtime budgets.
Submitted array 61952194 (tasks 4/5/7/8 for omitted ph004/005/007/008).
Epoch 1 resume cursors are 106797, 106797, 106796 and 106796 respectively.
Checkpoint hashes pinned in launcher a18d9bc. Each uses its original trainer
checkout 02bbd35, one A100, 32 CPUs, desi_g/shared, Scratch, six hours,
no requeue or follow-on. All four tasks verified pending after submission.

## 2026-11-24 — Interactive OOF progress and architecture queue hold

User explicitly requested two interactive allocations with two phases each,
overriding the usual batch preference for these bounded production segments.
61932924 runs ph004/ph005; 61932921 runs ph007/ph008. Both allocated on
nid200337, each two A100s, 64 CPUs, desi_g/shared_interactive, Scratch,
four hours maximum, no retries. tmux owners on login35:
`oof-pair-004-005`, `oof-pair-007-008`. Source 02bbd35, launcher
`workflows/sbi/lowz_oof_interactive_pair.sh`; each worker gets one GPU,
32 CPUs and 56 GB RAM, a fresh seed-42 fit, four-epoch schedule and
12600-second checkpointed runtime limit. All four contract hashes passed.
Logs: `$SCRATCH/abacus/p12-oof-phNNN-JOBID.log`, allocation logs
`$SCRATCH/abacus/oof-pair-004-005.log` and `oof-pair-007-008.log`.
Per user request, held still-pending sweep jobs 61685645 (G-PATCH),
61860649 (LitePT), 61872278 (window transformer); verified JobHeldUser.
Running CNN 61664814 and all OOF/development/CFM jobs were left unchanged.

## 2026-11-24 — Four OOF fits and development export queued in parallel

User approved four concurrent OOF fits plus development export. Existing
61929552 continues omitted-ph000. New array 61930823_1/2/3 starts fresh
omitted-ph001/ph002/ph003 fits respectively, at most three array tasks
concurrent. Separate 61930825 exports ph006/ph012/ph013 sequentially from
the full encoder's four-epoch terminal checkpoint. Each new task: one
40/80 GB A100, 32 CPUs, desi_g/shared (gpu_shared), six hours, Scratch,
no requeue, retries or follow-on jobs. Training seed 42, fixed four-epoch
schedule; segments checkpoint before budget exhaustion. New maximum
authorized allocation is 24 GPU-hours across four tasks.
Launcher `workflows/sbi/lowz_oof_parallel.slurm`, revision 6bcb666. Shell
syntax and four input-contract hashes/phase counts verified. All submitted
jobs initially pending, start times unknown. Logs use
`$SCRATCH/abacus/p12-parallel-%A_%a.log`; immutable source snapshots and
outputs carry job IDs. No duplicate ph000 submission. Batch jobs survive
disconnects without tmux.

## 2026-11-24 — First omitted-ph000 production continuation submitted

User approved the six-hour segment. Submitted batch 61929552 from revision
5cf63a21246b7ca6f6bd0b3e1406d78fc1c27870 using
`workflows/sbi/lowz_oof_ph000_segment.slurm`. Verified one 40/80 GB A100,
32 CPUs, desi_g/gpu_shared (submitted shared), six hours, Scratch, seed 42,
Requeue=0 and no dependency. Checkpoint and smoke-shard hashes matched
the preceding receipt before submission. Resumes from update 256 toward
the fixed four-epoch budget; this allocation need not finish all four epochs.
Initial state PENDING/Priority, StartTime unknown. Log:
`$SCRATCH/abacus/p12-oof-ph000-61929552.log`. Batch persists across disconnects.

## 2026-11-24 — OOF export retry passed; production continuation prepared

Approved export-only job 61929126 completed on nid200273 in 33 seconds,
exit 0. tmux `oof-export-retry` on login35; one A100, 32 CPUs,
desi_g/shared_interactive, Scratch, 30-minute ceiling, no retry; allocation
released. Source fce24c4, log `$SCRATCH/abacus/oof-export-retry.log`.
Checkpoint before/after SHA256:
`3cdadd1006c5a69835bedeee4cf2ba712b6a5ad13111b407041eb3329612f3a8`.
Smoke shard SHA256:
`7660daf251010fe0b8d87dd59dffd82be9f214e45017d6b39d05b3cd35cb6033`.
Prepared `workflows/sbi/lowz_oof_ph000_segment.slurm`: six-hour shared batch,
one 40/80 GB A100, 32 CPUs, desi_g, seed 42, no requeue/follow-on. Syntax
passes and all nine trainer source hashes match the saved checkpoint run.
Not submitted: specific production allocation approval remains outstanding.

## 2026-11-24 — matched point-panel restart

61911376 exited 1 before training: archived source lacked Git metadata.
Verified detached graph 449c60d and LitePT fc0b407 checkouts on Scratch
before requesting replacement interactive window 61916473. tmux
point-panel-restart on login35; $SCRATCH/abacus/point_panel_retry_hgykYw/launch.log.
One A100, 32 CPUs, desi_g/shared_interactive, 4h, 10-minute allocation wait,
no automatic retry. First observed pending for priority; not a result.

## 2026-11-24 — bounded corrected point-encoder diagnostic

Interactive 61911376, nid200261, tmux point-panel-1124 on login18. One A100,
32 CPUs, desi_g/shared_interactive, Scratch, four hours maximum; no retry.
Graph then LitePT, fresh seed 42, 2048 updates each, registered 24 groups
of ph006/012/013; diagnostic outputs only in $SCRATCH/abacus/point_panel_diag_61911376.
Launcher log: $SCRATCH/abacus/point-panel-1124.log. Production jobs untouched.

## 2026-11-23 — transformer epoch-3 continuation

Replaced held 61786757 after verifying epoch 3 cursor 0, step/scheduler
692728 and completed epoch-2 history. New 61872278: one A100 (40/80 GB),
32 CPUs, desi_g/shared, Scratch, 24h, no requeue. Pending/Priority, no ETA
at verification. Launcher: workflows/abacus_tweb/window_epoch3_resume.slurm.
LitePT 61860649 untouched.

## 2026-11-23 — LitePT first segment shortened

Cancelled 61671100 while pending (zero elapsed). Replacement 61860649:
desi_g/shared, one 40/80 GB A100, 32 CPUs, Scratch, six hours, no requeue
or dependency. Corrected low-z inputs, fresh seed 42, same pinned trainer
and readout. Internal runtime limit 19800 s for a checkpointed pause.
Pending for priority with no start estimate at verification.

## 2026-11-23 — window-attention epoch-2 interactive comparison

Allocation 61847641 on nid200257: one A100, 32 CPUs, desi_g/shared_interactive,
Scratch, 4h maximum; no retries. tmux window-e2-61786757 on login21.
Batch 61786757 confirmed JobHeldUser before allocation. Python step 61847641.0
started; original corrected run, epoch 2 cursor 300912. Launcher stops after
validation and saving the epoch-3 cursor-zero checkpoint. Keep the batch held
pending checkpoint review. Log: $SCRATCH/abacus/window-e2-61786757.log.

**Purpose:** Append-only operational ledger (newest first) for Slurm submissions, `PENDING`/running status checks, tmux sessions, wrapper syntax checks, and SHA-256 receipts across `Illustris` and `GraphWeb_DESI`.
**Boundary:** Put completed scientific results, negative results, bug discoveries, and methodological decisions in `SCIENCE_LOG.md`, and keep current live state in `CONTEXT.md` (≤ 8 KB overwritten).

---

## 2026-11-24 — Paper 3 blind scoring and real Loa observation preparation

Blind full-box CPU score 61911489 on nid200007 (desi/interactive, 64 logical
CPUs, Scratch, 4 h max, no retry); runner f6f5aef. Outputs under
`$SCRATCH/abacus/e2e_field_v3/lowz_cfm_blind_confirmation_v1/blind_score_61911489`.
Require SCORES_COMPLETE.json and matched phase/cap denominators.
Loa observation CPU preparation 61911547 on nid200068 (same resources,
2 h max, separate authorization, no retry), runner b56af45. Outputs:
`$SCRATCH/abacus/e2e_field_v3/lowz_loa_preparation_61911547`. Require
OBSERVATIONS_PREPARED.json. Logs: `$SCRATCH/abacus/lowz-score-61911489.{log,err}`
and `lowz-loa-61911547.{log,err}`. No real-data GPU inference in either job.

Both steps and allocations completed 0:0, no retry. Blind score 16:48
(step 16:41, peak RSS 329415608 KiB), receipt SHA-256
`1539818124eb0b7843bb6c7f89f01c940c136329f567e5cdd144165b927d6281`.
Loa inputs 17:49 (step 17:44, peak RSS 5668300 KiB), receipt SHA-256
`79355192e0f4fbe96ca4f1486d9623b3b321f127a0ddd2dc65f12fddbfef39bc`.
Following separate approval and receipt verification, response 61911856
launched on nid200068: desi/interactive, one CPU node, 64 logical CPUs,
Scratch, 2 h max, foreground release, no retry, no GPU. Runner a4d40c3;
logs `$SCRATCH/abacus/lowz-response-61911856.{log,err}`. Require
`e2e_field_v3/lowz_loa_response_61911856/RESPONSE_PREPARED.json` under
`$SCRATCH/abacus` before interpreting transfer or planning GPU work.
61911856 and its step completed 0:0 in 8:08 and 8:07; peak step RSS
19530164 KiB, allocation released. Verified both cap hashes in response
receipt SHA-256 `2b82368046841046d1dddfb7e0bcb74401f63ca50adcf21b7f6e48a2db0ba451`.
No retry or GPU allocation.

## 2026-11-24 — Real Loa draw zero submitted on both caps

NGC 61912248 (3h30) and SGC 61912247 (2h) verified PENDING/Priority.
One 80 GB A100, 32 logical CPUs, desi_g/shared, Scratch per job, no retry;
5.5 GPU-hours combined ceiling. Source revision 132676d, launcher
`workflows/sbi/lowz_loa_draw0.slurm`, runner SHA-256
`01a4ed3372075d7486586e275377e6b20587c6c1f2ee4a4489f150adc66d2844`.
Both use the verified 61911856 response digest above. Logs:
`$SCRATCH/abacus/lowz-loa-draw0-{61912248,61912247}.log`.
Require density and tides COMPLETE receipts under each cap's
`predictions/draw_000` and successful accounting before reporting outputs
or estimating ensemble cost. No ensemble submitted.

## 2026-11-23 — ph018 confirmation draw 0 submitted

Subsequent baseline freeze: CPU allocation 61911278 on nid200013, desi/interactive,
64 logical CPUs, one-hour ceiling, released after 42 seconds (step 35 seconds,
both 0:0). No retry. Runner 75853a9, logs `$SCRATCH/abacus/lowz-reference-61911278.{log,err}`.

Continuation: remaining blind draw arrays 61871857 (NGC, 3:10:00)
and 61871864 (SGC, 1:46:00), 63 tasks each verified pending at launch.
Task 1..31 = ph018 draw 1..31; task 32..63 = ph019 draw 0..31.
One 80 GB A100, 32 logical CPUs, desi_g/shared, Scratch, no requeue.
Runner 25de41a. Logs: `$SCRATCH/abacus/lowz-blind-ensemble-%A-%a.log`.
No baseline, truth access or scoring in these jobs.

Verified outcome: both jobs and both steps per job COMPLETED 0:0; elapsed
2:50:56 NGC and 1:27:16 SGC. Density and tides each emitted a passing
receipt. Remaining 63 draws per cap project to 271.1 A100-hours at these
rates, excluding baseline and scoring. No remaining draw submitted here.

NGC 61857305 (3:10), SGC 61857310 (1:46), each one 80 GB A100,
32 logical CPUs, desi_g/shared, Scratch, no requeue. Both initially pending
for Priority. Commit aad3932. Density then tides only; no truth or scores.
Logs: `$SCRATCH/abacus/lowz-blind-draw0-{61857305,61857310}.log`.
Verify both density and tides COMPLETE receipts before any ensemble decision.
No remaining draws submitted.

## 2026-11-23 — Blind geometry registration completed

CPU 61857133, nid200043, 64 logical CPUs, desi/interactive, Scratch, 1h limit.
Foreground allocation exited 0:0 after 1:15; step 0 exited 0:0 after 1:13.
No retry. Adapter 45bbae6. Geometry SHA-256
`eb20683dbbf052f19ec651b8711c403eab3f75a967d235faf12011f316b2e737`.
Logs: `$SCRATCH/abacus/lowz-geom-61857133.{log,err}`.

## 2026-11-23 — CFM blind input preparation: one approved recovery

Outcome: allocation COMPLETED 0:0 in 15:11; step 61855386.0 COMPLETED
0:0 in 15:07. Foreground execution relinquished the node; empty stderr.
All four complete markers report this job, the registered phase/cap,
exact angular replay and the bound release, selection and source hashes.
All eight output paths and sizes match their compute-node SHA-256 records.

Job 61855386 on nid200029, one CPU node, 64 logical CPUs, desi/interactive,
Scratch, two-hour limit. Foreground `salloc ... srun ...` runs the committed
confirmation adapter with 16 workers, ph018 then ph019, stopping on error.
The command's exit releases the allocation. No cleanup watcher, additional
retry, GPU, matter truth, or DESI inference. Same release 5028056.
Logs: `$SCRATCH/abacus/lowz-confirm-retry-61855386.{log,err}`.
Output: `$SCRATCH/abacus/e2e_field_v3/lowz_cfm_blind_confirmation_v1/`
under `{ph018,ph019}/{NGC,SGC}/RESPONSE_COMPLETE.json`.
The previous 711234803-byte file was preserved by renaming its directory
to `ph018/NGC.partial-61854512`; it is not a run input or qualified output.

## 2026-11-23 — CFM blind input preparation interrupted (no retry)

Allocation 61854512, nid200038, desi/interactive CPU, 64 logical CPUs,
Scratch, limit 2 h. Release 5028056. The allocation exited COMPLETED after
3:07; the actual srun step 61854512.0 was CANCELLED (0:15) after 2:41.
The agent's cleanup watcher failed to recognize the live step and exited
the allocation prematurely. No scheduler timeout, model error or scientific
failure was observed. The ph018 NGC native writer was reached, downstream
of development parity and angular replay checks. There is no completed
response receipt for any cap. ph019 did not start. No truth, GPU or retry.
Preserved incomplete (711234803 bytes; do not use):
`$SCRATCH/abacus/e2e_field_v3/lowz_cfm_blind_confirmation_v1/ph018/NGC/NATIVE.h5`.
Stdout/stderr: `$SCRATCH/abacus/lowz-confirm-input-61854512.{log,err}`.
Recovery requires new approval: quarantine the incomplete directory without
deleting it; let a single foreground srun command control the allocation
lifetime, never a queue-display watcher.

## 2026-11-23 — CFM finishing, CPU 61848915 and GPU 61849771

CPU desi/interactive nid200023: 64 logical CPUs requested, Scratch, 1 h
maximum, completed and released after 14:18. Steps 0–4: native oracle fields
on three development phases, fitted count benchmark + scoring, scorecard and
historical regional replay, paired density PDFs/local spectra, 5/95 replay.
No sealed data. All six input receipts matched the bound core truth with zero
max-absolute error on supported scoring cells.

GPU desi_g/shared_interactive nid200261, 1×80 GB A100, 32 logical CPUs,
Scratch, 1 h maximum. Step 0 produced a passing ph006/NGC tidal field; its
reader incorrectly requested padding from COMPLETE rather than BINDING.
Step 1 verifies the binding hash and reads the recorded padding, reuses that
field without regeneration, then runs the remaining phases/caps serially.
All six scores and combined readout verified. Development method binding
passed: `lowz_mock_dev_method_binding_v1/METHOD_FROZEN.json` SHA-256
80436676ce3cc07e4364a1ee62d524452a0635e2e08fb12975d5167b8a437be1;
no confirmation input access or authorization. GPU allocation released,
sacct COMPLETED 0:0 after 28:42. Ancillary Graphify update failed on
filesystem flock (errno 524); repository index not refreshed. Scientific
outputs and checks are independent of the index.

## 2026-11-22 — CFM development replay and input audit, CPU 61811977

One CPU node, desi/interactive, 64 logical CPUs requested, Scratch; released
after both steps finished. sacct allocation COMPLETED 0:0, elapsed 00:07:11;
step .0 replay 00:04:56, step .1 input check 00:01:29, both 0:0. First
salloc invocation rejected an unsupported option before making an allocation.
Scratch outputs under `abacus/e2e_field_v3/lowz_finish_dev_61811977` and
`lowz_loa_input_check_61811977`. No GPU, CFM sampling, sealed phase or DESI inference.

## 2026-11-22 10:05 PST — development calibration readout verified

NGC/SGC production arrays completed 93/92 tasks respectively. Including
the earlier draws, the report lists 192 distinct paths. Job 61647276 exited
0:0 in 00:05:04; CALIBRATION.json and all six phase/cap PNGs were present
in `$SCRATCH/abacus/e2e_field_v3/lowz_calibration_61647276/`.

## 2026-11-22 07:16 PST — final four CFM draws running

188/192 distinct development draws complete (NGC 92/96, SGC 96/96).
After the approved in-place throttle removal, NGC array `61646846` tasks
92–95 (ph013 draws 28–31) started at 06:14:39 PST; all four were RUNNING
at the check. No duplicate submissions or retries. Scorer `61647276`
was PENDING/Dependency; no calibration JSON yet. On completion, verify
`$SCRATCH/abacus/e2e_field_v3/lowz_calibration_61647276/CALIBRATION.json`
and six phase/cap panels before interpreting ranks, coverage or reliability.

## 2026-11-22 07:16 PST — encoder sweep checkpoint

Slurm accounting: corrected jobs 61786757 (window continuation), 61664814
(large-kernel), 61671100 (LitePT-S), and 61685645 (host-cone G-PATCH) were
pending with zero elapsed time. Historical 61662008 was confirmed cancelled
after 04:51:39; no replacement on the historical contract. No job changed
during this state save.

## 2026-11-22 — Ledger initialized; live queue snapshot (no jobs modified)

Operational ledger split out from `SCIENCE_LOG.md` (pre-2026-11 entries archived verbatim in `docs/log_archive/SCIENCE_LOG_2026_pre_nov.md`; Nov 2026 entries retained in `SCIENCE_LOG.md` so active Codex chats keep uninterrupted context).

Active Perlmutter queue at initialization (`squeue --me`, 2026-11-22 05:51 PST):
- `61786757` (`p12a-win`, PD/Priority): Shifted-window attention Ep2 continuation (resumes `61664810` from cursor `300,912 / 346,364`).
- `61664814` (`p12a-lar`, PD/Priority): Corrected low-z large-kernel CNN first 24h segment.
- `61671100` (`litept-l`, PD/Priority): Corrected low-z LitePT-S first 24h segment.
- `61685645` (`gpatch-l`, PD/Priority): Corrected low-z host-cone G-PATCH first 24h segment.
- `61646846_[92-95]` (`cfm-cap-`, PD): Final 4 tasks of 32-draw NGC CFM array (SGC array `61646847` complete).
- `61647276` (`cfm-cali`, PD/Dependency): Dependent 192-receipt CFM calibration scorer (`CALIBRATION.json` + 6 map panels).

## 2026-11-29 — Encoder sweep holds released

At user request, released the existing G-PATCH job 61685645 (24h), LitePT-S
job 61860649 (6h), and window-attention continuation 61872278 (24h). Each
requests one shared A100 on desi_g. After release, Slurm reported all three
PENDING with positive priority 67679 and zero elapsed runtime.

## 2026-11-29 — Twelve-hour encoder comparison

Requested 62266770, one node / four A100s / 128 logical CPUs on desi_g/interactive, two-hour cap, 600-second queue limit, release on launcher exit. Stage and step logs: `/pscratch/sd/d/dkololgi/abacus/encoder_12h_20261129_zfd3U9`. Three concurrent grid fits to the existing seed-42 2,048-update point-model diagnostic plus one-vs-four synchronous G-PATCH timing. Existing production jobs have separate output roots.

62266770 was released after 141 seconds (four A100s, 0.157 allocated A100-hours). Slurm step .0 inherited all node memory; the submitted one-GPU steps serialized. A single four-task step was staged in `encoder_12h_20261129_zfd3U9/launch2.sh`. Automatic command approval rejected the proposed 1h55 replacement. No scaling measurement was obtained in this allocation.

User approved replacement 62266913, one four-A100 node on desi_g/interactive for 45 minutes maximum. Step .0 allocated 128 logical CPUs and four A100s for four ranks. Same Scratch output root, launch2.sh and launcher.sha256.

62266913.0 completed 0:0 in 355 seconds. All three fresh grid score files and the five-model SCORECARD.json passed row identity checks. The separate timing step 62266913.1 failed at the first NCCL barrier (invalid device ordinal); the allocation released at 370 seconds.

## 2026-11-30 — Four-epoch encoder sweep continuation

Approved 1,200 additional A100-hours. 62292169 is the four-hour desi_g/shared_interactive pair (two A100s, 64 logical CPUs, tmux encoder-sweep-pair on login36). Verified large-kernel resumed past step 521613 and LitePT-S past 54159. G-PATCH 61685645 and window 61872278 were already running. U-Net has all four validated epochs.

First batch segments: 62292219 G-PATCH after 61685645; 62292220 window after 61872278; 62292221 large-kernel and 62292223 LitePT-S after 62292169. Each is desi_g/shared, one A100, 32 logical CPUs, at most 48 hours. Only a verified forward-moving budget-stop checkpoint submits another segment. Terminal checks require all four epochs, 1,385,456 updates. Per-arm batch ceilings G-PATCH 768h, window 48h, large-kernel 80h, LitePT-S 288h; including the interactive pair the new requests are bounded by 1,192 A100-hours. No failure retries in the batch wrapper. Pinned trainer checkouts are reused.

Launcher, per-job logs, lightweight five-minute score reader (tmux encoder-sweep-scores on login36), learning_curves.json and eventual FINAL_SCORECARD.json: `$SCRATCH/abacus/encoder_sweep_relaunch_3gdqrdyf/` (batch logs: `$SCRATCH/abacus/encoder-cont-JOBID.log`). The final reader requires five terminal records and matched epoch-4 scores.

## 2026-11-30 — CutSky v0/v0.1/v1 n(z) diagnostic
Interactive CPU 62297152 (desi/interactive, 1 h requested, ~25 min used, released). `cutsky_versions_nz.py` + `plot.py` in `$SCRATCH/abacus/astra_nz_cutsky_versions_20261130/` (run.log, versions.json); evidence copied to `docs/figures/astra_bgs_nz_20261130/` (gitignored).

2026-11-30 — CPU 62298151, nid200002, desi shared_interactive, released after the Bright parent census. Scratch /pscratch/sd/d/dkololgi/abacus/cutsky_parents_62298151 holds run.log, supplement.log and development.log. Exported and verified docs/figures/cutsky_parent_nz_20261130. No mock products changed.

2026-11-30 — CPU 62294727, nid200005, desi shared_interactive. Slurm accounting shows COMPLETED, exit 0:0. The matched ASTRA / Loa / DR3 analysis is in `$SCRATCH/abacus/astra_nz_62294727`, with exported evidence in `docs/figures/astra_bgs_nz_20261130/`. The subsequent parent census is recorded under 62298151.

2026-11-30 — Jade ph006 fresh DA2 Bright replay, interactive allocation 62302024 on nid200005, desi, two hours, requested 64 Slurm CPUs on one CPU node. Inputs, step logs and comparison code in `$SCRATCH/abacus/jade_ph006_62302024/`.
62302024 completed the fresh ph006 replay (10,442 tracked actions, 5,171 tiles), potential assignments, vetoed full catalogue, common-mask comparison and source-row validation. Released using the allocation shell exit. Exported evidence in `docs/figures/jade_ph006_da2_20261130/`.

2026-11-30 — Encoder handoff verified. Pair 62292169 completed 0:0 in 03:41:36. Large-kernel 62292221 and LitePT-S 62292223 resumed in 48-hour batch segments. Window 61872278 and G-PATCH 61685645 were running, with 62292220 and 62292219 dependency-pending.

2026-12-02 — LitePT frozen-checkpoint normalization replay. Diagnostic allocation 62424581 (desi_g/shared_interactive, one A100, 32 CPUs) completed and released after 8m47s. Discovery and disjoint confirmation reports and scripts are in /pscratch/sd/d/dkololgi/abacus/litept_bn_replay_20261202_QcWtYn. The first implementation comparison exceeded its tolerance with unpaired RNG. Seeding each forward identically gave exact hook/implementation agreement. Three focused unit tests passed. Graphify update on the compute node failed acquiring its filesystem lock (errno 524). Production jobs kept their pinned source.

2026-12-02 — Corrected LitePT-S production restart. Slurm cancelled the old job 62292223 after 47h42m29s. Replacement 62426299 starts fresh at seed 42 for four full epochs, with patch-local inference from revision 6438ff9, in $SCRATCH/abacus/litept_fixed_s42_20261202_qJyqMx. desi_g/shared, one A100 and 32 CPUs per 48-hour training segment, ordered prefetch. Continuations require a forward-moving atomic pause checkpoint; cap 228 GPU-hours including the first segment. Concurrent array 62426316 uses three independent one-A100/32-CPU requests, up to four hours each, to rescore the frozen original epoch-1 checkpoint on ph006, ph012 and ph013 with the fix. Full-phase result destination full_development_epoch1.json in the new root. Corrected four-epoch score reader uses the new training root and the other arms' existing outputs. Combined remaining request fits the original 288-hour LitePT batch budget. G-PATCH continues under its existing job.

2026-12-04 — Corrected CFM development ensemble scoring: CPU allocation 62603783, nid200016, desi/interactive, one node, 64 logical CPUs, two-hour limit, no GPUs or retry. Detached tmux cfm-dev-cal-cpu; scorer 874a8f9. Input and log: $SCRATCH/abacus/cfm_dev_caps_07OeJvnU/{results,cpu-calibration-v1.log}. Expected paired output: $SCRATCH/abacus/e2e_field_v3/cfm_challenger_calibration_62603783/PAIRED.json. Launch receipt only; not evidence of calibration.

2026-12-04 — Paired thinning CPU pilot 62604349, nid200018, desi/interactive, one node, 64 logical CPUs, one hour maximum, no GPU/retry, release on exit. Detached tmux cfm-thin-pilot, source 6f005ec. One parent and one matched-response uniform view of ph006_NGC_s0_boundary_00, four evaluations per flow stage, one matched noise pair, both frozen EMA pairs, pad-32 learned exterior on a patch. Log: $SCRATCH/abacus/cfm_dev_caps_07OeJvnU/thinning-cpu-pilot-v1.log. Expected receipt: $SCRATCH/abacus/cfm_thinning_cpu_62604349/COMPLETE.json. Not full-cap inference or a calibration test.

2026-12-04 — CPU refinement job 62605993 granted on nid200018. One desi/interactive CPU node, 64 logical CPUs, two hours maximum, no GPU, release on exit, no retry; detached tmux cfm-refine-cpu. Source 876b0d7. Same ph006 NGC registered boundary region and fixed uniform thinning as 62604349, 64 evaluations per stage, eight matched noise pairs. Log: $SCRATCH/abacus/cfm_dev_caps_07OeJvnU/thin-refine-876b0d7.log; output: $SCRATCH/abacus/cfm_thinning_refinement_62605993/. Launch receipt, not a scientific result.

2026-12-04 — Tensor-only CPU replay 62608228 on nid200028. Source 9374520; saved densities from 62605993. desi/interactive, one exclusive CPU node, 64 logical CPUs, Scratch, 30 min maximum, release on exit, no GPU or retry. Detached tmux cfm-tensor-replay; log $SCRATCH/abacus/cfm_dev_caps_07OeJvnU/tensor-replay-9374520.log. Expected receipt $SCRATCH/abacus/cfm_tensor_replay_62608228/COMPLETE.json.

2026-12-04 — Jade ph006 high-z preparation job 62609128, nid200055, source 36d13be. Detached tmux jade-cfm-prep; desi/interactive, one CPU node, 64 logical CPUs, one hour maximum, Scratch, no GPU or retry, release on exit. Scope: profile capacity, retained IDs, common scoring cells and native host linkage only. Log $SCRATCH/abacus/jade_ph006_62302024/cfm-highz-preparation-v1.log; receipts $SCRATCH/abacus/cfm_jade_highz_62609128/. No model inference authorized in this allocation.

2026-12-04 — Gated original-CFM Jade stress-test allocation 62610486 on nid200084. desi/interactive, one exclusive CPU node, 64 logical CPUs, Scratch, four hours maximum, no GPU/retry; detached tmux cfm-jade-test. Exact producer/assigned/native integer linkage before inference; stop/release on mismatch. Source cae6138, log $SCRATCH/abacus/jade_ph006_62302024/cfm-jade-test-id-v1.log; gate $SCRATCH/abacus/cfm_jade_test_62610486/LINKAGE.json.
2026-12-04 — Replacement original-CFM stress test: job 62611075 granted on nid200057, source 6b17154, detached tmux cfm-jade-original on login30. Reuses verified linkage from 62610486; rechecks input hashes, IDs, quotas and per-region grids before sampling. desi/interactive, one exclusive CPU node, 64 logical CPUs, Scratch, 4 hours maximum, release on exit, no GPU or automatic retry. Log: $SCRATCH/abacus/jade_ph006_62302024/cfm-jade-original-6b17154.log.
2026-12-04 — Job 62611075 timed out with three validated NGC view inputs and no matched draw. Job 62625423: single matched draw timing using those inputs, source 62acb73, module workflows.sbi.cfm_jade_original_test --time-one. Detached tmux cfm-jade-timing on login13; desi/interactive, one exclusive CPU node, 64 logical CPUs, Scratch, four hours maximum, release on exit, no GPU/retry. Log: $SCRATCH/abacus/jade_ph006_62302024/timing-62acb73.log; outputs: $SCRATCH/abacus/cfm_jade_test_62625423/.
2026-12-04 — Job 62626515, source 72eb6b7, detached tmux jade-ngc32 on login13. Original CFM, cached ph006 NGC interior inputs, three matched profiles, draw 0 from 62625423 plus 31 new draw IDs; entry point workflows.sbi.cfm_jade_original_test --cached-ensemble. desi/interactive, one exclusive CPU node, 64 logical CPUs, Scratch, two hours maximum, no GPU/retry, release on exit. Log $SCRATCH/abacus/jade_ph006_62302024/ngc32-72eb6b7.log; outputs $SCRATCH/abacus/cfm_jade_test_62626515/.
2026-12-04 — Jade timing 62625423 completed (8m05s); three cached profiles took 114s combined. Ensemble 62626515 completed (1h11m09s); node released, all 32 matched draws and 8/16/32 scorecards present. Final scorecard SHA-256 a293e9acdcaa76b00c6a8cddc00ff9192850652c848708a01fa0f7b4072a940a; compact copy docs/evidence/cfm_jade_ph006_ngc_scores32.json.

2026-12-08 — Paper III artwork produced on nid200027 in CPU allocation 62889293 (desi/interactive, one task, 8 logical CPUs, 30 min ceiling, no GPU or retry). Rendered the seven submission PDFs and assembled the inspected seven-page proof from them. Per-file dimensions, font embedding, effective raster resolution, proof equality and SHA-256 receipts: docs/figures/paper3_rasti/artwork_checks.json. Graphify AST refresh on this node stopped at the repository filesystem flock (errno 524); global graph refresh deferred. Allocation relinquished on completion.

2026-12-08 — Paper II manuscript figures rendered and checked on nid200014, desi interactive CPU allocation 62889280, one task with eight logical CPUs, released after 13m57s (COMPLETED, 0:0). Frozen readout and catalogue bindings, panel selections, artwork hashes and four-page MNRAS proof are in docs/figures/paper_ii/. Rebuild with bash workflows/paper_ii/build.sh. The optional repository index refresh encountered GPFS flock errno 524 on the compute node. No global index was published.

## 2026-12-09 — Paper II revision proof

Interactive CPU allocation 62923487, desi. Step 12 completed the final rebuild and proof QA. Transfer ZIP SHA-256 8828e47f9a469342b794e88e646ac1811c8c2177dce0c9ef94867ce72052e05f. Step 13 failed on the graphify repository flock (errno 524). Allocation released after 23m37s with final scheduler status FAILED from the last step.

## 2026-12-09 — Physical rank and joint coverage figure

CPU allocation 62926686, nid200099, completed and released after 2m36s. Final build and print preview steps 3 and 4. Figure outputs in docs/figures/paper_ii_physical_ranks. Graph refresh failed at the filesystem lock (errno 524).

## 2026-12-10 — Paper II matched encoder comparison

CPU allocation 62966512, nid200072, released after the matched run, plot and proof inspection, and numerical shift check. Figure bundle in docs/figures/paper_ii_encoder_overlap. Graphify refresh failed at the filesystem lock (errno 524).

2026-12-15 — Paper III SGC draw 0 replay, 63239925 on nid200256, desi_g/shared_interactive, one 80 GB A100, 3 h ceiling. Density step completed 0:0 in 01:32:42. Full density, support and coverage arrays equal the archive. Saved 33 states per stage in $SCRATCH/abacus/e2e_field_v3/paper3_replay_63239925/ with VERIFIED.json. Log $SCRATCH/abacus/paper3_replay_63239925.log. The first frame renderer misindexed the slice; corrected its end indices and rendered successfully from saved states. Fan and trajectory artwork in docs/figures/paper3_visuals_v2/. Graphify failed on flock errno 524, global refresh deferred. Allocation relinquished.

2026-12-17 — CPU 63364291 nid200073 released after workflows.paper_ii.angular_control prepare and score; 22 phases, $SCRATCH/abacus/shear_63364291/geometry.{json,png}, inputs shear_63360604.

2026-12-17 — Paper II posterior and shear publication figures. CPU 63368490 on nid200055 completed and released after 6m33s. Frozen draws, deterministic three-aperture baseline replay, geometry readout, vector checks and MNRAS proof verified. Graphify update failed at flock errno 524. $SCRATCH/paper2_posterior_shear_figures_20261217.zip SHA256 ef42797e44d6b609980c7f441484e18d984760ee2d945164cecabcd67f5bae0f.

2026-12-21 | 63621223 nid200062 desi/interactive CPU | srun -n1 -c8 python -B workflows/paper_ii/efficiency_{data,plots,check}.py and efficiency.py, TeX Live 2024 | replay, ratios, render, proof and independent checks exit 0 | /pscratch/sd/d/dkololgi/paper2_quenching_efficiency_202612/{replay.log,results.log,proof.log,checks.json}. Graphify update failed twice at flock errno 524, graph_final.log. Allocation relinquished.

2026-12-25 | 63893224 nid200106 desi/interactive CPU | srun -n1 -c8 python plot.py in /pscratch/sd/d/dkololgi/loa_fq_0434_1175 | exit 0, plot.log, values.csv, loa.pdf, loa.png | released.

2026-12-25 | 63893619 nid200024 desi/interactive CPU | srun -n1 -c8 python steps per /pscratch/sd/d/dkololgi/loa_nandi_20261225/methods.txt | extract, preparation, grid, comparison, plot and check exit 0 | extract.log, prep.log, web.log, comp.log, plot.log and matched.pdf there. Released.

2026-12-26 | 63947724 nid200018 desi/interactive CPU | srun -n1 -c8 python sample.py, webgrid.py primary and cg5, measure.py, paired.py, plot.py in /pscratch/sd/d/dkololgi/loa_cigale_20261226 | exit 0, sample.log web.log measure.log numbers.csv paired.csv comparison_fixed.pdf. Released.

2026-12-26 | State save for Loa quenching. Verified three ZIP archives against Scratch members and [SHA256SUMS](docs/evidence/loa_quenching_20261226/SHA256SUMS). CG_15 selected sample 64917 unique IDs, sorted little-endian int64 SHA256 3f3fbe2d3d6e8baccccc52a78c614e0b611177f5a1b830261c3e0adf8f40d380. Inferred plot edges cover 64711 rows. Verified CG_15 counts from selected.npz and paired switch arithmetic for all 30 cells.

2026-12-26 | CPU 63951238 nid200026 desi/interactive, 64 CPUs, cosmic_env. Figure 11 replay and controls complete. Empty deletion dtype corrected. Full FastSpecFit steps .10/.15 killed (cause unverified); used five completed checkpoints via quenching_diagnostics.py cached_subset subset analyse, quenching_extra.py precision subset. No full-sky spectral claim. Proof and package exit 0; eight pages inspected, ZIP test passed (83 files). $SCRATCH/paper2_quenching_robustness_202612.zip SHA256 f8cd177425c2a86f6efe455de7f6003f09ed93afe9299edd51c6d22f705aa405. Graphify flock errno 524; global refresh deferred. Allocation released with redundant reader after packaging.
