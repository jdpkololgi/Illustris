#!/bin/bash
# Run inside a 4-node GPU allocation (or 1 GPU with SWEEP_SMOKE=1). Expects SWEEP_OUT with src/ copy.
set -euo pipefail
cd "$SWEEP_OUT/src"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PY=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
M=workflows.sbi.lowz_fmpe_budget_sweep
srun -N1 -n1 --gpus=1 -c8 "$PY" -c "import sys,numpy; print(sys.executable, numpy.__file__)"
srun -N1 -n1 --gpus=1 -c8 "$PY" -um $M freeze
if [[ "${SWEEP_SMOKE:-0}" == 1 ]]; then
    srun -N1 -n1 --gpus=1 -c8 "$PY" -m torch.distributed.run --standalone --nproc-per-node=1 -m $M fit smoke_s42
    srun -N1 -n1 --gpus=1 -c8 "$PY" -um $M score
    srun -N1 -n1 -c8 "$PY" -um $M combine
    exit 0
fi
QUEUES=("const300_s42 cos300_s42" "const300_s43 cos300_s43" "const300_s44 cos300_s44"
        "cos150_s42 cos150_s43 cos150_s44 cos64_s42 cos64_s43 cos64_s44")
pids=()
for i in 0 1 2 3; do
    srun -N1 -n1 --exact --gpus-per-node=4 -c64 bash -c "
        set -euo pipefail
        for r in ${QUEUES[$i]}; do
            '$PY' -m torch.distributed.run --standalone --nproc-per-node=4 -m $M fit \$r > '$SWEEP_OUT/fit_'\$r'.log' 2>&1
        done" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
srun -N4 -n16 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 -c16 --kill-on-bad-exit=1 "$PY" -um $M score
srun -N1 -n1 -c8 "$PY" -um $M combine
