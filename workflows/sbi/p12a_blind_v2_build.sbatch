#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --threads-per-core=1
#SBATCH -C cpu
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 12:00:00
#SBATCH --licenses=scratch
#SBATCH --no-requeue
#SBATCH -J p12-blind-input
set -euo pipefail
out="$SCRATCH/abacus/p12a_blind_v2_$SLURM_JOB_ID"
mkdir "$out";mkdir "$out/src"
git -C "$HOME/TNG/Illustris" archive "$1" | tar -x -C "$out/src"
cd "$out/src"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun -n1 -c128 --threads-per-core=1 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -um workflows.sbi.p12a_blind_v2_fields "$out/inputs"
