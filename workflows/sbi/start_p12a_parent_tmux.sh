#!/bin/bash
# User-invoked launcher for one checkpointed P12-A parent-only GPU segment.
set -euo pipefail
run=/pscratch/sd/d/dkololgi/abacus/p12a_parent16_3Ui3x7eg
wrapper="$(cd "$(dirname "$0")" && pwd)/p12a_parent_16.slurm"
session=p12a-parent-resume
cd "$run"
test -s fit/checkpoint.pt
test -f workflows/sbi/p12b_parent_ddp.py
test -r "$wrapper"
if [[ -e fit/epoch4.pt ]]; then
  echo 'Epoch 4 checkpoint already exists.'
  exit 0
fi
if [[ -n "$(squeue --me --name=p12a-resume,p12a-parent16 -h -o '%i')" ]]; then
  echo 'An existing P12-A job is queued or running.' >&2
  exit 1
fi
queue=$(squeue --me -h -o '%q')
if [[ $(grep -c interactive <<<"$queue" || true) -ge 2 ]]; then
  echo 'Two interactive allocations are already queued or running.' >&2
  exit 1
fi
log=$(mktemp "$run/resume-manual-XXXXXXXX.log")
printf -v command 'exec flock -n %q salloc --nodes=4 --ntasks-per-node=1 --cpus-per-task=128 --gpus-per-node=4 --constraint=gpu --account=desi_g --qos=interactive --licenses=scratch --time=04:00:00 --immediate=600 --job-name=p12a-resume bash %q >%q 2>&1' "$run/.manual-resume.lock" "$wrapper" "$log"
tmux new-session -d -s "$session" -c "$run" "$command"
printf 'Follow progress with: tail -f %q\n' "$log"
