#!/bin/bash
set -euo pipefail
# Execute inside srun; this script never allocates, retries or trains.
: "${SLURM_JOB_ID:?allocation required}"
: "${SCRATCH:?Scratch required}"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
extra=()
if [[ -n "${P12_SHARED_VIEWS:-}" ]]; then
  extra=(--views "$P12_SHARED_VIEWS")
fi
"$PY" -m workflows.sbi.p12_sampling_loader_check_v1 \
  --output "$SCRATCH/abacus/p12_sampling_checks_v1/$SLURM_JOB_ID" "${extra[@]}"
