#!/usr/bin/env bash
# Run in the Illustris checkout, inside the approved CPU allocation.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source /global/homes/d/dkololgi/miniforge3/bin/activate /pscratch/sd/d/dkololgi/conda/envs/cosmic_env
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct -- configs/p12a_lowz_blind_v2_freeze.json)
export SOURCE_DATE_EPOCH
if [[ ${1:-} == --revision ]]; then
    [[ ${2:-} == 20261209 ]] || { echo "Unknown Paper II revision" >&2; exit 2; }
    shift 2
    module load texlive/2024
    exec python workflows/paper_ii/revision.py "$@"
fi
python workflows/paper_ii/render.py "$@"
module load texlive/2024
cd docs/figures/paper_ii
tmp=$(mktemp -d)
pdflatex -halt-on-error -interaction=batchmode -output-directory="$tmp" proof.tex
cp "$tmp/proof.pdf" proof.pdf
python ../../../workflows/paper_ii/check_artwork.py

if [[ -f fig7.pdf && -f fig6.pdf && -f fig5.pdf && -f fig4.pdf && -f fig3.pdf && -f fig2.pdf && -f fig1.pdf ]]; then
    zip -q -j "$tmp/paper_ii.zip" fig{1..7}.pdf captions.tex manifest.json proof.tex proof.pdf
    cp "$tmp/paper_ii.zip" ../paper_ii.zip
fi
