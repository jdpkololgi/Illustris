#!/bin/bash
# Run from the immutable first-wave snapshot. Each pair of jobs owns 32 draws.
set -euo pipefail
exec 9>cfm-wave-controller.lock
flock -n 9 || exit 1
verify() {
    python - "$1" "$2" <<'PY'
import sys,json
from pathlib import Path
for index in range(int(sys.argv[1]),int(sys.argv[2])):
    phase=('ph006','ph012','ph013')[index%3]
    cap=('NGC','SGC')[(index//3)%2]
    draw=index//6
    folder=Path('results')/phase/cap/f'draw_{draw:02d}'
    for part in ('density','tides'):
        r=json.loads((folder/part/'COMPLETE.json').read_text())
        if (r['phase'],r['cap'],r['first'],r['passed'])!=(phase,cap,draw,True):
            raise ValueError(folder)
    s=json.loads((folder/'SCORES.json').read_text())
    if (s['phase'],s['cap'])!=(phase,cap) or not s['rows']:raise ValueError(folder)
print('Verified draw indices',sys.argv[1],int(sys.argv[2])-1,flush=True)
PY
}
verify 0 32
for first in 2 4 6 8 10; do
    while :; do
        queues=$(squeue --me -h -o '%q')
        [[ $queues != *interactive* ]] && break
        sleep 60
    done
    pids=()
    for group in "$first" "$((first+1))"; do
        log="allocation-${group}.log"
        [[ ! -e "$log" ]] || exit 1
        salloc --nodes=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 \
          --constraint='gpu&hbm80g' --exclusive --account=desi_g --qos=interactive \
          --licenses=scratch --time=04:00:00 --job-name="cfm-dev-$group" \
          bash workflows/sbi/run_cfm_parent_validation.sh "$group" >"$log" 2>&1 9>&- &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    ((rc==0)) || exit 1
    verify "$((16*first))" "$((16*(first+2)))"
done
verify 0 192
