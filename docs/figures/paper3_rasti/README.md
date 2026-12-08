# Paper III figure production

Run from the Illustris checkout on an approved Perlmutter CPU allocation with Scratch mounted.

```bash
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
source /global/homes/d/dkololgi/miniforge3/bin/activate /pscratch/sd/d/dkololgi/conda/envs/cosmic_env
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export PAPER3_PYMUPDF_PATH=/global/homes/d/dkololgi/book_chapter_dis_cdt_20260915/tools/python
srun -N1 -n1 -c8 python workflows/sbi/paper3_figures.py
```

The script reads the frozen files and produces `fig1.pdf` through `fig7.pdf`, `proof.pdf` (one final-size figure per page), `manifest.json` and `artwork_checks.json` here. PyMuPDF is used to assemble the proof directly from the submission PDFs and check every page against its source. The environment variable above points to the existing read-only NERSC installation. The caption and alt-text macros for the seven figures are in `captions.tex`. The manifest records the two illustrative slice selections, support definitions, transformations, member IDs and underlying products.

Use each PDF at full text width. The landscape panels use the RASTI class default of 508 TeX points (178.54 mm). Field pixels retain native cell values under nearest-neighbour display. The PDF raster layers are rendered at 500 dpi, with vector axes and embedded type. [RASTI artwork instructions, §5.3](https://academic.oup.com/rasti/pages/general-instructions) · [Class definition](https://mirrors.mit.edu/CTAN/macros/latex/contrib/rasti-journal/rasti.cls)

Figure 7 comprises two regional tests on development phase ph006 in the northern cap. The eight-draw comparison pairs the frozen model and challenger on the original uniform-thinning experiment. The 32-draw Jade experiment uses the frozen model and three matched-response profiles. The completed unthinned challenger scorecard, the eight-draw tensor replay and the high-redshift Jade linkage check have distinct roles. No paired cap-wide stale-response or long-radial-mode result enters the artwork.
