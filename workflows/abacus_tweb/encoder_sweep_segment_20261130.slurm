#!/bin/bash
#SBATCH --account=desi_g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --constraint=gpu&a100
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --licenses=scratch
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/d/dkololgi/abacus/encoder-cont-%j.log
set -euo pipefail
arm=${1:?window, litept or gpatch}
r=/pscratch/sd/d/dkololgi/abacus
contract="$r/p12a_lowz_20261029_v1/training_contract_v1"
py=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
hours=${2:-48}
runtime=$((hours * 3600 - 1200))
reserve=7200
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
case "$arm" in
window)
    out="$r/encoder_prod_window_attention_61664810"
    revision=71307f51349fd71263d5db8daa01e1d40ce7c010
    model=unet
    name=sweep_window_attention_production
    app=(-m workflows.abacus_tweb.p12a_encoder_sweep window_attention)
    options=(--ordered-prefetch --checkpoint-every 1000)
    reserve=6500
    ;;
large)
    out="$r/encoder_prod_large_kernel_61664814"
    revision=71307f51349fd71263d5db8daa01e1d40ce7c010
    model=unet
    name=sweep_large_kernel_production
    app=(-m workflows.abacus_tweb.p12a_encoder_sweep large_kernel)
    options=(--ordered-prefetch --checkpoint-every 1000)
    reserve=6500
    ;;
litept)
    out="$r/lowz_litept_s42_61860649"
    revision=fc0b407371dba9d164b29f103755fdbc6dc86b81
    model=unet
    name=litept_s_native
    py="$r/lowz_litept_preflight_61662989/venv/bin/python"
    export CUMM_CUDA_ARCH_LIST=8.0 XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda"
    app=(-c 'import runpy,sys;sys.path.append("/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/lib/python3.11/site-packages");from workflows.abacus_tweb import p10_train_arm_a as trainer;from epoch_readout import install;install(trainer, trainer.parse_args());runpy.run_module("workflows.abacus_tweb.lowz_litept_train",run_name="__main__")')
    options=(--ordered-prefetch --checkpoint-every 1000 --loss-log-every 25)
    ;;
gpatch)
    out="$r/lowz_gpatch_s42_61685645"
    revision=449c60da50e1d567aa8f007400c3fa1ee4391d35
    contract="$r/lowz_graph_adapters_61668072/corrected_graph_view"
    model=graph
    name=lowz_gpatch_host_cone_s42
    app=(-c 'from workflows.abacus_tweb.lowz_gpatch_train import main; main(host_cone=True)')
    options=(--lr 0.002 --validation-group-cores 4 --checkpoint-every 256 --loss-log-every 16)
    ;;
*) exit 2;;
esac
cd "$out/src"
test "$(git rev-parse HEAD)" = "$revision"
d="$out/$name/$model/seed_42"
complete() {
    test -s "$d/arm_a_checkpoint.pt" &&
    jq -e '.epochs_completed == 4 and .global_steps == 1385456 and
        ([.history[] | select(.complete_epoch_coverage) | .epoch] == [1,2,3,4])' "$d/ARM_A_TRAINING_COMPLETE.json" >/dev/null
}
if [[ -e "$d/ARM_A_TRAINING_COMPLETE.json" ]]; then complete; exit $?; fi
if [[ $arm == litept ]]; then
    readout=$(git -C /global/u2/d/dkololgi/TNG/Illustris rev-parse 1d198c73a1220cce194b177c58ef8d0b14a9a016:workflows/abacus_tweb/lowz_epoch_reports.py)
    test "$(git hash-object epoch_readout.py)" = "$readout"
fi
echo "63b3c61cd09d2ec6fe462df83cc274f40e4eb23747b4f297acc0d22da241641c  $contract/TRAINING_LOADER_READY.json" | sha256sum -c --status
jq -er '.source_contract | to_entries[] | .value+"  "+.key' "$d/run_manifest.json" | sha256sum --check --status
# All three predecessors use atomic checkpoints. Pair the actual optimizer state
# with its budget-stop receipt; an old receipt or a technical stop cannot resume.
check_pause() {
    /pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python - "$d" "$1" <<'PY'
import json
import sys
from pathlib import Path
import torch
directory = Path(sys.argv[1])
pause = json.loads((directory / "ALLOCATION_PAUSED.json").read_text())
state = torch.load(directory / "arm_a_checkpoint.pt", weights_only=False, map_location="cpu")
step = state["global_step"]
epoch = state["resume"]["epoch"]
cursor = state["resume"]["cursor"]
if not (state["seed"] == 42 and pause["resume_command_required"] and
        (step, epoch, cursor) == (pause["global_step"], pause["epoch"], pause["cursor"]) and
        1 <= epoch <= 4 and 0 <= cursor <= pause["epoch_length"] == 346364 and
        step == (epoch-1)*346364 + cursor == state["scheduler_state"]["last_epoch"] and
        step > int(sys.argv[2])):
    raise ValueError("Incomplete or stale budget-stop checkpoint")
print(step)
PY
}
if [[ "$arm" == large || "$arm" == window ]]; then
    readout=/pscratch/sd/d/dkololgi/abacus/encoder_sweep_relaunch_3gdqrdyf/grid_epoch_readout.py
    test "$(git hash-object "$readout")" = "$(git -C /global/u2/d/dkololgi/TNG/Illustris rev-parse 1d198c73a1220cce194b177c58ef8d0b14a9a016:workflows/abacus_tweb/lowz_epoch_reports.py)"
    arch=${app[-1]}
    app=(-c 'import runpy,sys; from workflows.abacus_tweb import p10_train_arm_a as t, p12a_encoder_sweep as s; arch=sys.argv.pop(1); hook=runpy.run_path(sys.argv.pop(1)); hook["install"](t,t.parse_args()); sys.argv.insert(1,arch); s.main()' "$arch" "$readout")
fi
before=$(check_pause 0)
rc=0
step=(srun --exact -N1 -n1 -c32 --gpus=1 --cpu-bind=cores)
if [[ ${3:-} == allocated-step ]]; then step=(); fi
"${step[@]}" "$py" -u "${app[@]}" \
    --model "$model" --seed 42 --epochs 4 --min-epochs 4 --disable-early-stopping --auto-resume \
    --contract-root "$contract" --output-root "$out" --run-name "$name" "${options[@]}" \
    --max-runtime-seconds "$runtime" --validation-reserve-seconds "$reserve" || rc=$?
case "$rc" in
0) complete ;;
75)
    check_pause "$before"
    if [[ ${3:-} == batch-chain ]]; then
        remaining=$(( ${4:?approved hours remaining} - hours ))
        if (( remaining > 0 )); then
            next=$(( remaining < 48 ? remaining : 48 ))
            sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$SLURM_JOB_ID" \
                --job-name="sweep-$arm" --time="${next}:00:00" \
                /pscratch/sd/d/dkololgi/abacus/encoder_sweep_relaunch_3gdqrdyf/batch-campaign.slurm \
                "$arm" "$next" batch-chain "$remaining"
        else
            echo "Approved $arm walltime exhausted at a validated checkpoint"
        fi
    fi
    ;;
*) exit "$rc" ;;
esac
