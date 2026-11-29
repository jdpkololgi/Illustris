#!/bin/bash
#SBATCH -N 4
#SBATCH -n 16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -C gpu
#SBATCH -A desi_g
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH --licenses=scratch
#SBATCH --no-requeue
#SBATCH -J p12-paired-blind
set -euo pipefail
root="$SCRATCH/abacus/p12a_blind_v2_$1"
mkdir "$root/predict_src"
git -C "$HOME/TNG/Illustris" archive "$2" |tar -x -C "$root/predict_src"
cd "$root/predict_src"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cmd=(/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -um workflows.sbi.p12a_blind_v2_predict "$root")
srun -N1 -n1 -c8 "${cmd[@]}" verify
for stage in enc draw; do
  srun -N4 -n16 --ntasks-per-node=4 -c32 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 "${cmd[@]}" "$stage"
done
srun -N1 -n1 -c8 "${cmd[@]}" freeze
