#!/bin/bash
set -euo pipefail
# Run inside the explicitly approved allocation only; never submits/retries jobs.
: "${SLURM_JOB_ID:?allocation required}"
: "${SCRATCH:?scratch required}"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
CFM_PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
"$CFM_PY" -m workflows.sbi.cfm_sampling_crop_pilot_v1 ph000
"$CFM_PY" -m workflows.sbi.cfm_sampling_crop_pilot_v1 ph006
"$CFM_PY" -m workflows.sbi.cfm_sampling_smoke_v2
