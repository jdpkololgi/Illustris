\section{Physical target and inference framework}
\label{physical-target-and-inference-framework}

\subsection{The tidal environment of a selected galaxy}

Following \citet{kololgi_learning_2026}, we define the environment of a simulated galaxy through the local tidal field of the underlying matter distribution. Let $\delta(\mathbfit{x})$ denote the matter density contrast and $\delta_R$ its Gaussian-smoothed counterpart. With the rescaled potential defined by $\nabla^2\Phi_R=\delta_R$, the tidal tensor $\mathbfss{T}_R$ has Cartesian components \citep{hahnPropertiesDarkMatter2007,forero-romeroDynamicalClassificationCosmic2009}
\begin{equation}
\begin{aligned}
 T_{ab,R}(\mathbfit{x}) &= \partial_a\partial_b\Phi_R(\mathbfit{x}),\\
 \widetilde{T}_{ab,R}(\mathbfit{k}) &=
 \frac{k_a k_b}{k^2}\,W_R(k)\,\widetilde{\delta}(\mathbfit{k}), \qquad k\ne 0,
\end{aligned}
\label{eq:tidal-tensor}
\end{equation}
where $W_R(k)=\exp(-k^2R^2/2)$. We order the three eigenvalues as $\lambda_1\leq\lambda_2\leq\lambda_3$. Their sum gives the smoothed overdensity, $\operatorname{tr}\mathbfss{T}_R=\delta_R$, while their differences describe the anisotropy of the local tide. Two regions of equal overdensity can therefore have different tidal environments.

We define a galaxy's environment at its comoving real-space position. The survey observes the surrounding galaxies in redshift space, where line-of-sight peculiar velocities affect the distances inferred from redshifts. Selecting galaxies as the points of interest weights the environments by the tracer population and its selection.

\subsection{From an observed galaxy configuration to a distribution of tides}

A matter field specifies the tide at a given point. A magnitude-limited galaxy catalogue only partially constrains that field. For example, two matter distributions can give rise to similar configurations of bright galaxies while differing in how the surrounding mass is distributed along and across a filament. These alternatives contribute to uncertainty in a galaxy's environment to the extent that they predict different tidal eigenvalues at its position.

Let $D_g$ comprise the observed catalogue, the survey response and the identity of the galaxy of interest. Let $U$ denote a latent realisation of the matter and galaxy distributions, and let $F_g(U)$ return the ordered eigenvalues at that galaxy's real-space position. Under the adopted simulation and survey model $\mathcal M$, the probability of an eigenvalue triplet lying in a region $A$ is
\begin{equation}
 \Pr_{\mathcal M}\!\left(F_g(U)\in A\mid D_g\right)
 = \int \mathbf{1}_{A}\!\left(F_g(U)\right)
          p_{\mathcal M}(U\mid D_g)\,\mathrm{d}U .
 \label{eq:tidal-pushforward}
\end{equation}
Here $\mathbf{1}_{A}$ selects the realisations whose tides lie in $A$. Each realisation contributes according to its probability given the observations. This is the same physical ambiguity that motivates Bayesian reconstructions of the cosmic web \citep{jasche_wandelt2013,leclercq2015}. We infer its consequence for one galaxy at a time.

The weight assigned to each realisation depends on the adopted tracer population and survey response. Uncertainty in those assumptions would enter the posterior only through a model that allowed them to vary.

\subsection{What the posterior width measures}

The distribution we estimate conditions on a summary $\mathbfit{s}_g$ of the observed galaxy configuration and survey response. Consider one eigenvalue $Y=\lambda_a$ at the selected galaxy. For a fixed compression $\mathbfit{s}_g=h(D_g)$, the law of total variance gives
\begin{equation}
\begin{aligned}
 \operatorname{Var}(Y\mid\mathbfit{s}_g)
 ={}& \mathbb{E}\!\left[\operatorname{Var}(Y\mid D_g)
                         \mid\mathbfit{s}_g\right]\\
 &+ \operatorname{Var}\!\left(\mathbb{E}[Y\mid D_g]
                               \mid\mathbfit{s}_g\right),
\end{aligned}
\label{eq:tidal-width}
\end{equation}
where all expectations refer to $\mathcal M$. The first term is the uncertainty left by the full observations, averaged over catalogues with the same summary. The second arises when the encoder gives the same summary to catalogues that would favour different tides if all their information were retained. Even a perfectly learned posterior includes both contributions. Its width alone cannot tell us how much information the galaxy survey fundamentally lacks.

A credible interval expresses the probability mass that the fitted estimator assigns to a range of eigenvalues. Interpreting that interval at its nominal coverage requires the fitted distribution to approximate the conditional law in equation~(\ref{eq:tidal-width}).

\subsection{From tidal eigenvalues to environmental probabilities}

The T-web class is determined by how many ordered eigenvalues exceed the adopted threshold $\lambda_{\rm th}$. Zero, one, two and three exceedances correspond to a void, sheet, filament and knot, respectively. For instance, the probability of a filament is $\Pr(\lambda_1\leq\lambda_{\rm th}<\lambda_2\mid\mathbfit{s}_g)$. If the two larger eigenvalues are securely above threshold, uncertainty in the smallest eigenvalue determines how probability is divided between a filament and a knot. These probabilities describe the local environment of one galaxy. Inferring whether two galaxies occupy the same connected filament would require their spatial dependence as well.
