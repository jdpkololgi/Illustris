#!/bin/bash
set -eu
unset PYTHONPATH PYTHONHOME LD_PRELOAD PYTHONUSERBASE
export GRAPHWEB_CFM_DATA_CONFIG=configs/e2e_coupled_data_lowz_20261029.json
export CFM_SOURCE_REV="$(cat SOURCE_REV)" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for stage in coarse fine; do
    srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=96G --gpus-per-task=2 /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python -u -m workflows.sbi.cfm_parent_fit "$stage" --plateau > "$stage.log" 2>&1 &
    if [[ $stage == coarse ]]; then coarse_pid=$!; else fine_pid=$!; fi
done
status=0
wait "$coarse_pid" || status=1
wait "$fine_pid" || status=1
exit "$status"
