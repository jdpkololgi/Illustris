#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?allocation required}"
: "${SCRATCH:?Scratch required}"
: "${P12_LOADER_CHECK:?successful loader output required}"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
"$PY" -m workflows.sbi.p12_sampling_gpu_check_v1 --loader "$P12_LOADER_CHECK" \
  --output "$SCRATCH/abacus/p12_sampling_gpu_checks_v1/$SLURM_JOB_ID"
