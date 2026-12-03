#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=2
#SBATCH --constraint=gpu
#SBATCH --account=desi_g
#SBATCH --qos=shared
#SBATCH --licenses=scratch
#SBATCH --time=12:00:00
#SBATCH --no-requeue
set -euo pipefail
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
: "${CFM_SOURCE_REV:?source snapshot required}"
srun --ntasks=1 --cpus-per-task=64 --gpus=2 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -u -m workflows.sbi.cfm_parent_fit "$1"
