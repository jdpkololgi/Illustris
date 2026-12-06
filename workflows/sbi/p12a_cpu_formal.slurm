#!/bin/bash
#SBATCH --job-name=p12a-formal
#SBATCH --constraint=cpu
#SBATCH --account=desi
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --array=0-23%12
#SBATCH --time=12:00:00
#SBATCH --licenses=scratch
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/d/dkololgi/abacus/p12a-formal-%A_%a.log
set -euo pipefail
repo=/global/u2/d/dkololgi/TNG/Illustris
rev=${1:?immutable commit required}
src="$SCRATCH/abacus/p12a_formal_${SLURM_ARRAY_JOB_ID}/source_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$(dirname "$src")"
mkdir "$src"
git -C "$repo" archive "$rev" | tar -xf - -C "$src"
cd "$src"
echo "commit=$rev array=$SLURM_ARRAY_JOB_ID index=$SLURM_ARRAY_TASK_ID host=$(hostname)"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16
exec srun --cpu-bind=cores --kill-on-bad-exit=1 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -u -m workflows.sbi.p12a_cpu_formal
