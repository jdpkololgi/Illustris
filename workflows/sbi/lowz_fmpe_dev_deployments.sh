#!/bin/bash
# Run inside a 4-node GPU allocation. Expects DEPLOY_OUT with a src/ copy of the repo.
set -euo pipefail
cd "$DEPLOY_OUT/src"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 DEPLOY_OUT
PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
M=workflows.sbi.lowz_fmpe_dev_deployments
G16=(srun -N4 -n16 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 -c32 --kill-on-bad-exit=1)
srun -N1 -n1 -c8 "$PY" -c "import sys,numpy; print(sys.executable, numpy.__file__)"
srun -N1 -n1 -c32 "$PY" -um $M prepare
"${G16[@]}" "$PY" -um $M infer
srun -N1 -n1 -c32 "$PY" -um $M contexts
"${G16[@]}" "$PY" -um $M draw
srun -N1 -n1 -c64 "$PY" -um $M score
