# Tidal environments in DESI Loa
## A guide to the P12-A v2 posterior figures

[Open the captioned PDF](Tidal_environments.pdf) · 17 December 2026 · Nine plates, eight questions

**What do we learn?** On the Abacus mocks, P12-A recovers differences in tidal stretching that galaxy counts alone predict poorly. The evidence is strongest at lower redshift. Loa shows what the model infers, not whether it is right. Use Figures 2–3 to judge errors before interpreting the narrow posteriors in Figure 4. Figures 7–8 test two different explanations for the shear result.

### Reading the figures

- **Sample.** DESI Bright Galaxy Survey (BGS_BRIGHT), 0.01 ≤ z < 0.55. The shell boundaries are 0.01, 0.25, 0.35, 0.45 and 0.55. Both caps enter the comparisons. Mock summaries use selection weights unless noted. The two held-out phases (ph018: 24,480 eligible galaxies; ph019: 24,470) were excluded from training but have already been inspected. The shear controls are exploratory, not new blind tests.
- **Truth and inference.** The mock targets are the three ordered eigenvalues λ₁ ≤ λ₂ ≤ λ₃ of the gravitational potential Hessian at each galaxy’s real-space position, smoothed at 7 h⁻¹ Mpc. The mocks use the z = 0.2 matter snapshot throughout. Each supported galaxy has 256 joint draws of the three values. The draws are not spatially coherent simulations across galaxies.
- **Environment.** Count eigenvalues above 0.2 in each draw: zero means void, one wall, two filament, three knot (cluster). The fraction of draws in each class gives its probability. A knot is a tidal classification, not confirmation of a bound galaxy cluster.
- **Density and shear.** Density contrast δ = λ₁ + λ₂ + λ₃ measures net compression. Shear amplitude q = √{[(λ₁ − λ₂)² + (λ₂ − λ₃)² + (λ₃ − λ₁)²]/2} measures how unequal the three compressions are. Equal eigenvalues give zero shear even at high density. Neither statistic recovers a direction.
- **Calibration.** The strict posterior rank test failed on both mocks, and ph019 failed the shell-mean bias criterion. A high R² or a narrow interval does not reverse either result. Loa has no corresponding truth labels. These posteriors incorporate the training population; averaging them does not directly recover a population distribution.

### 1 | What does the model predict for one galaxy?

**Caption.** Each row shows one galaxy per most probable class, chosen at the median confidence for that class in the sample. Coloured histograms show the three eigenvalues separately. Dashed lines mark mock truth. The black line at 0.2 marks the classification threshold.

**Answer.** The catalogue retains uncertainty that a single label would hide. For example, the Loa knot has about 71% probability of being a knot. The other draws favour alternative environments. To reproduce those probabilities, count crossings within each joint draw, not from three independent histograms.

**Limit.** The examples illustrate typical confidence within predicted classes, not prevalence or accuracy. Horizontal scales differ. The shaded intervals enclose the central 68% of each marginal distribution.

Source: 01_gallery.png

### 2a | How accurately are the three tides recovered in ph018?

**Caption.** Each column compares a posterior mean with its true eigenvalue. Rows run from low to high redshift. Blue hexagons show log counts; orange shows medians in bins of truth. The diagonal marks equality and grey lines mark the web threshold.

**Answer.** Recovery weakens with distance. For λ₁, selection-weighted R² falls from 0.71 in the nearest shell to 0.34 in the farthest. The orange curve flattens at the extremes: the model tends to pull extreme values towards the middle.

**Limit.** R² measures squared error relative to the variance of truth, not interval coverage. Bias is the weighted mean prediction minus truth. The reported metrics include galaxies outside the plotted limits.

Source: 02_ph018.png

### 2b | Does the recovery pattern repeat in ph019?

**Caption.** The same axes and shell boundaries as Figure 2a permit a direct comparison across mock volumes. Read the R² and signed bias together: a model can rank galaxies reasonably well while shifting a whole shell up or down.

**Answer.** Recovery again declines towards high redshift. In the outer shell all three mean predictions shift positive, unlike the small or negative offsets in ph018. This is the region where the shell-bias check matters most.

**Limit.** Two volumes demonstrate variation, not its full distribution. The offset is not a correction to subtract from the Loa catalogue.

Source: 02_ph019.png

### 3 | Does predicted uncertainty track actual error?

**Caption.** Within each shell, galaxies are sorted by posterior standard deviation into six equal-count groups. Each point compares the root mean square predicted width with the root mean square error of the posterior mean. Both use selection weights.

**Answer.** Broader posteriors generally identify harder cases. Some high-redshift groups rise above the diagonal: errors there are larger than their quoted scatter would suggest. Below the line, the quoted scatter exceeds the measured error.

**Limit.** Error includes systematic bias. Agreement on this plot tests average squared errors in groups, not the shape of the entire posterior or the coverage of every credible interval.

Source: 03_uncertainty.png

### 4 | How much does observing the neighbourhood narrow the posterior?

**Caption.** Each point is the median of 1 − posterior width / training width. The reference is the weighted spread of true values in the same cap and shell. Bars span the central 68% of galaxies, not uncertainty on the median.

**Answer.** A value of 0.6 means the posterior standard deviation is 40% of the reference spread. Narrowing generally decreases with redshift. The shear panel asks whether the model also constrains unequal compression, rather than only the total amount of matter.

**Limit.** Zero means equal widths; a negative value means a broader posterior. Narrowing alone is not accuracy or proof of geometric inference. Density and shear are correlated, which motivates Figure 7.

Source: 04_contraction.png

### 5 | Do Loa and the mocks give similar inferred populations?

**Caption.** Solid curves show distributions of posterior means; dotted curves show mock truth. Rows separate redshift shells. Loa uses 400 randomly selected blocks of 256 supported galaxies, or 102,400 rows. Each sample retains its own selection.

**Answer.** The distributions overlap, but the Loa curves differ from the mock curves in some shells, especially at high redshift. The distribution of posterior means can also be narrower than the truth because uncertain predictions move towards more typical values.

**Limit.** These curves are neither stacked posterior draws nor corrected population distributions. Selection, sampling and physical differences can all affect them. A mismatch does not by itself measure Loa bias.

Source: 05_transfer.png

### 6 | Where are the Loa classifications uncertain?

**Caption.** The six panels show the same supported galaxies in the northern cap, 110° ≤ RA < 170° and 21° ≤ Dec < 24°. Radius is redshift. Compare the most probable class with class entropy, density uncertainty and distance from the survey boundary.

**Answer.** A single class colour can conceal a close call. Entropy near zero means one class dominates; near one the four classes are equally probable. Even a narrow posterior can straddle the classification threshold, so class uncertainty and density uncertainty need not coincide.

**Limit.** The points are galaxy positions, not a continuous reconstruction. The slice includes all supported rows in the wedge, not just the random blocks in Figure 5. Projected alignments do not prove three-dimensional connectivity.

Source: 06_wedge.png

### 7 | Can P12-A predict shear beyond what density explains?

**Caption.** Each row compares P12-A with a model using neighbour counts within 5, 10 and 20 h⁻¹ Mpc plus survey information. Points are weighted averages in 20 bins of truth. The final column removes the usual dependence of shear on density.

**Answer.** Residual shear R² is 0.701 versus 0.086 in ph018 and 0.693 versus 0.079 in ph019 for P12-A versus counts. P12-A distinguishes galaxies with more or less shear than expected for their density. This is stronger evidence than posterior narrowing alone.

**Limit.** The reference is the training mean of q at given δ, shell and cap. Subtract it from truth and separately inside each posterior draw before averaging. The predictors differ in architecture and supervision, so this comparison does not identify the feature the network uses.

Source: shear.png

### 8 | What changes when neighbour directions are scrambled?

**Caption.** Matched boosted trees use radial counts alone or add angular summaries from original or scrambled neighbours. Rotating neighbours independently around each galaxy’s sightline preserves separations and line-of-sight components while disrupting transverse patterns.

**Answer.** Scrambling lowers residual shear R² from 0.278 to 0.123 in ph018 and from 0.279 to 0.122 in ph019. Density recovery actually improves slightly. The arrangement of neighbours therefore carries information about shear beyond their distances.

**Limit.** This tests the available information, not the response of P12-A itself. The paired 95% intervals for the residual R² gain are 0.143–0.167 and 0.143–0.170. They resample spatial cores within each phase, not independent universes or repeated scrambles.

Source: geometry.png

## Reproducibility

The PDF uses the original plots, not newly fitted models. Paths below are relative to the Illustris repository or to NERSC Scratch.

| Plates | Plotting source | Saved evidence |
|---|---|---|
| 1–6 | [Posterior atlas](../../workflows/paper_ii/loa_posterior_atlas.py) | `$SCRATCH/Loa_atlas_63358110/` |
| 7 | [Shear comparison](../../workflows/paper_ii/shear_test.py) | `$SCRATCH/abacus/shear_63360604/scores.json` |
| 8 | [Angular control](../../workflows/paper_ii/angular_control.py) | `$SCRATCH/abacus/shear_63364291/geometry.json` |

Figure 8 uses 20,000 training galaxies from each of 20 phases. All three arms use the same rows, survey variables and fine radial counts in 2 h⁻¹ Mpc bins out to 20 h⁻¹ Mpc. The two angular arms add the dipole amplitude and extreme eigenvalues of the direction second moment at four radii. The scrambling respects angular support. Figure 7 uses a different count model; compare arms within each experiment. The printed R² values use individual galaxies, not the binned means shown in Figure 7.
