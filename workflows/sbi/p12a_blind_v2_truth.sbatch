#!/bin/bash
#SBATCH -N 4
#SBATCH -n 16
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --threads-per-core=1
#SBATCH -C cpu
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH --licenses=scratch,cfs
#SBATCH --no-requeue
#SBATCH -J p12-blind-score
set -euo pipefail
export P12_PAIRED_CONFIRMATION=62190393
root="$SCRATCH/abacus/p12a_blind_v2_62190393"
test -s "$root/predictions/BOTH_PHASES_FROZEN.json"
src="$root/truth_src_$SLURM_JOB_ID"
git clone --quiet --shared --no-checkout "$HOME/TNG/Illustris" "$src"
git -C "$src" checkout --quiet --detach "$1"
cd "$src"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/pscratch/sd/d/dkololgi/conda/envs/cosmic_env/bin/python
reg=configs/p10_phase_registry_v3.json
ab=workflows/abacus_tweb
one=(srun -N1 -n1 -c32 --cpu-bind=cores "$py" -u)
"${one[@]}" "$ab/p12a_confirmation_access.py"
for ph in ph018 ph019;do
  w="$root/truth/$ph";mkdir "$w"
  "${one[@]}" "$ab/p10_expansion_preflight.py" --registry "$reg" --adapt-density "$ph" --output "$w/density.json"
  srun -N4 -n16 --ntasks-per-node=4 -c32 --cpu-bind=cores --kill-on-bad-exit=1 "$py" -u "$ab/p10_run_tweb.py" --registry "$reg" --phase "$ph" --density "$SCRATCH/abacus/e2e_field_v3/coupled_20260918_v1/matter/$ph/counts_tsc_2048.npy" --density-manifest "$w/density.json" --output-dir "$w/backend_optimized_ngrid_2048_rsmooth_7"
done
join_phase() {
  local ph="$1" node="$2" w="$root/truth/$1"
  local run=(srun --exclusive -w "$node" -N1 -n1 -c128 --cpu-bind=cores "$py" -u)
  "${run[@]}" "$ab/validate_galaxy_position_mapping.py" --registry "$reg" --phases "$ph" --output "$w/qualification_audit"
  "${run[@]}" "$ab/certify_galaxy_position_scope.py" --audit "$w/qualification_audit/report.json" --samples "$w/qualification_audit" --output "$w/qualification.json"
  "${run[@]}" "$ab/p10_build_bright_parent.py" --registry "$reg" --phase "$ph" --post-freeze-parent --output "$w/bright_parent.fits"
  "${run[@]}" -m workflows.sbi.p12a_blind_v2_truth "$ph"
}
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
join_phase ph018 "${nodes[0]}" & pid=$!
join_phase ph019 "${nodes[1]}" & pid2=$!
wait "$pid";wait "$pid2"
"${one[@]}" -m workflows.sbi.p12a_blind_v2_truth finish
"${one[@]}" -m workflows.sbi.p12a_blind_v2_readout "$root" "$root/truth"
