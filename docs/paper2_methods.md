\section{Mock catalogues, survey response and posterior estimation}
\label{sec:mock-to-survey}

\subsection{Pairing a mock observation with a tidal label}

A training example requires two views of the same galaxy. The input is the distribution of tracers visible to the survey around its observed position. The label comes from the simulated matter field at its real-space position. We adapted the DESI large-scale structure (LSS) mock-catalogue pipeline to preserve the correspondence between these views through target selection and fibre assignment.\footnote{\url{https://github.com/desihub/LSS}} Table~\ref{tab:inference-settings} gives the selections and numerical settings used throughout.

We started from the pre-generated AbacusSummit Second Generation Bright Galaxy Survey (BGS) CutSky v0.1 galaxy catalogues. On one simulation phase we implemented the sequence from imaging-masked targets through four-pass fibre assignment to magnitude-limited catalogue export, drawing spectroscopic quality indicators from the Loa distributions. For training across phases we took the observed Bright sample from the DESI DA2 Kibo alternate merged target list (AltMTL) full catalogues with the sky-map cuts applied. The Kibo products therefore determine which galaxies enter the multi-phase observed sample.

We matched Bright candidates in each parent CutSky to the fibre-assignment targets by sky position and redshift-space redshift, then joined successful observations by \texttt{TARGETID}. We verified Bright membership, uniqueness and agreement with the parent coordinates. For each matched galaxy we used its sky position and cosmological redshift to locate it in the simulation and sample the tidal field defined in equation~(\ref{eq:tidal-tensor}). This preserves a satellite's displacement from its host centre. Only the observed coordinates enter the tracer map.

\begin{table*}
\centering
\caption{Selection, field construction and inference settings. Redshift cuts refer to observed redshift except for the matter snapshot. Observer-grid lengths are in comoving Mpc.}
\label{tab:inference-settings}
\begin{tabular}{@{}p{0.29\textwidth}p{0.65\textwidth}@{}}
\hline
Quantity & Adopted value or rule \\
\hline
Tidal label & Snapshot $z=0.2$, Gaussian $R=7\,h^{-1}\,\mathrm{Mpc}$, class threshold $\lambda_{\rm th}=0.2$. \\
Mock parent and join & $\texttt{R\_MAG\_APP}<19.5$. Absolute sky-coordinate tolerances $10^{-10}$ deg per coordinate and redshift tolerance $2\times10^{-7}$ for the observed-to-parent check. \\
Common observed selection & Bright bit set (value 2 in \texttt{BGS\_TARGET}), finite positive \texttt{Z\_not4clus}, $\texttt{ZWARN}=0$. \\
Additional Loa spectroscopy & \texttt{SPECTYPE} equal to \texttt{GALAXY} and $\texttt{DELTACHI2}\geq25$. \\
Catalogue and context & Catalogue $0.01\leq z<0.55$. Context $0<z<0.60$, excluding the reserved interval $0.585\leq z<0.595$. \\
Loa angular response & 18 matching full Bright random catalogues, \texttt{GOODHARDLOC} true, no additional \texttt{MASKBITS} veto, HEALPix $N_{\rm side}=256$. \\
Observer grid & Planck 2018 distances, $5\,\mathrm{Mpc}$ cells, up to 48 cells of context around a prediction core. \\
Simulation split & 20 training, 3 development and 2 blind phases. \\
Cross-fitted summaries & 20 leave-one-phase-out encoders, fourth epoch of each fit, 100\,000 supported galaxies per omitted phase (2 million training pairs). \\
Posterior fit & 150 epochs, cosine learning-rate schedule, final weights. Development-fitted width multiplier 1.0013. \\
Catalogue summaries & 256 joint draws per supported galaxy. Marginal percentiles 5, 16, 50, 84 and 95. \\
\hline
\end{tabular}
\end{table*}

\subsection{Constructing comparable inputs for mocks and Loa}

We selected observed galaxies from the DESI DR2 Loa BGS Bright full catalogue with sky-map cuts applied (LSS version 2.1, \texttt{BGS\_BRIGHT\_full\_HPmapcut.dat.fits}). The mocks supply a redshift for successfully observed targets. Loa additionally supplies a measured spectral type and a redshift fit-quality statistic, which we used for the spectroscopic selection in Table~\ref{tab:inference-settings}. Thus the correspondence between samples includes an assumption about spectroscopic success. In both cases we retained tracers outside the catalogue redshift interval as context for galaxies near its boundaries.

An empty part of a map can reflect a low tracer density or limited survey coverage. To distinguish the two, we constructed maps of counts, expected counts and exposure separately for each Galactic cap. For Loa we counted survey randoms by HEALPix pixel, cap and imaging photometric system. Occupied pixels define angular support. Where domains overlap we assigned the pixel to the domain with the largest random count and normalised the counts to unit mean within each supported domain.

We fitted the radial tracer density to the observed training mocks. We projected this fit and the angular response onto the same observer-centred Cartesian grid as the galaxy counts, using the same cloud-in-cell kernel and angular support at the source positions. Near an edge, this accounts for the fraction of the deposition kernel within the footprint. The encoder receives normalised counts, a clipped observed-to-expected count contrast and a smoothly tapered exposure map. Applying this construction to Loa combines its measured footprint with the mock-fitted radial selection.

\subsection{Training on predictions for omitted simulation phases}

A three-dimensional residual U-Net encodes the observable fields. We sample its features at each galaxy's redshift-space position and predict three ordered tidal eigenvalues. To teach the posterior estimator the errors this compression makes on new structure, we split by whole simulation phase. Within the training set we omitted each phase in turn, fitted the encoder and its selection and scaling transformations on the remaining phases, and predicted the omitted galaxies. We sampled supported galaxies from each omission stratified by observed-redshift shell. Pairing those predictions with the known tides supplies the training set for the second stage.

For each galaxy we formed the summary
\begin{equation}
 \mathbfit{s}_g =
 \left(\hat{\lambda}_{1g},\hat{\lambda}_{2g},\hat{\lambda}_{3g},
 z_g,\ln[\tilde n_g\,\mathrm{Mpc}^{3}],c_g,
 \ln[1+d_g/\mathrm{Mpc}]\right),
 \label{eq:galaxy-summary}
\end{equation}
where the first three entries are the encoder predictions, $\tilde n_g$ is the fitted tracer density, $c_g$ identifies the cap and $d_g$ is the distance to the survey support boundary. We standardised the summaries and target coordinates on training data and used flow-matching posterior estimation to learn the conditional distribution of the targets \citep{dax2023}. Both stages represent the target by the smallest eigenvalue and two unconstrained gap coordinates. Applying a softplus to each gap and cumulatively adding the increments preserves eigenvalue ordering. On one development phase we fitted a common width adjustment about each galaxy's draw mean in standardised target coordinates, before decoding. We froze the estimator, width adjustment and encoder assignment rule before evaluating posterior ranks, interval coverage and redshift-dependent bias on the blind phases \citep{talts2018}.

\subsection{Producing a catalogue row on Loa}

We divided each Galactic cap into spatial cores with surrounding context and assigned each galaxy to one core. A fixed seeded rule selects one fold encoder for the whole core, as in the blind evaluation. This preserves the type of prediction on which the posterior estimator was trained. We rebuilt the count contrast with that fold's radial fit and used its encoder normalisation and target scaling. The separate density entry $\tilde n_g$ in equation~(\ref{eq:galaxy-summary}) uses the radial fit from all training phases. All fitted parameters were carried over from the mocks.

For each supported \texttt{TARGETID} we sampled the joint posterior, decoded each draw to physical eigenvalues and recorded the marginal quantiles. The fraction of draws in each of the four threshold regions gives the corresponding environmental probability. Of 7\,813\,715 galaxies in the selected Loa interval, 7\,749\,237 have draws. The remaining 64\,478 retain their identifiers with an unsupported flag and null posterior quantities. The catalogue also flags selection-transfer caution at $z\geq0.35$ and separately identifies the highest-redshift shell at $z\geq0.45$. We checked the final target list against the selected source catalogue and recomputed draw-derived summaries for 2\,048 galaxies.
