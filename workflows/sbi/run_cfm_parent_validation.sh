#!/bin/bash
set -euo pipefail
export CFM_VALIDATION_ROOT="$PWD/results"
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
unset PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONPATH="$PWD:$PWD/workflows/sbi" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ $1 == worker ]]; then
    index=$((SLURM_PROCID + 16*$2))
    exec >"$CFM_VALIDATION_ROOT/worker_${index}.log" 2>&1
    exec /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -u -m workflows.sbi.cfm_parent_cap_validation "$index"
fi
srun --kill-on-bad-exit=1 --nodes=4 --ntasks=16 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores bash workflows/sbi/run_cfm_parent_validation.sh worker "$1"
