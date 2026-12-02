#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an interactive CPU allocation}"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
CFM_PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --cpus-per-task=256 --cpu-bind=none "$CFM_PY" -m workflows.sbi.cfm_sampling_parent_panel worker
srun --nodes=1 --ntasks=1 --cpus-per-task=2 "$CFM_PY" -m workflows.sbi.cfm_sampling_parent_panel finish
