#!/bin/bash
#SBATCH --account=desi_g
#SBATCH --qos=regular
#SBATCH --constraint=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --licenses=scratch
#SBATCH --no-requeue
#SBATCH --job-name=p12a-parent16
set -eu
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export P12_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
end_time=${SLURM_JOB_END_TIME:-}
if [[ -z "$end_time" ]]; then
  end_time=$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' | sed -n 's/^EndTime=//p')
  end_time=$(date -d "$end_time" +%s)
fi
export P12_DEADLINE=$((end_time-300))
srun --kill-on-bad-exit=1 --gpus-per-node=4 bash -c 'exec /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -m torch.distributed.run --nnodes=4 --nproc-per-node=4 --node-rank="$SLURM_NODEID" --master-addr="$P12_MASTER" --master-port=29542 -m workflows.sbi.p12b_parent_ddp --supervised --output fit'
