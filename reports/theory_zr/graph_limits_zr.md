# When can a graph help an epigenetic clock under leave-study-out? (zr, draft)

Author: Zhiyun Ren (zr), with Claude Code (Opus 5.5). Draft of 2026-11-19, not reviewed by the
team. Exploratory: nothing here uses an outer test fold, and no protocol rule was fixed before
these checks, so every number below is descriptive. The intervals over the 15 (seed, fold)
units are too narrow (the 3 seeds re-split the same cohorts). The empirical checks are in
`log/2026-11-19_zr_graph_limits.md`.

## Summary

- Under a linear-Gaussian model of methylation with study (batch) offsets, **no predictor that
  reads only one sample's CpGs** (any GNN on any fixed CpG graph, any depth, any nonlinearity)
  can have a lower expected squared or absolute error on a new study than the best *linear*
  clock (Proposition 1). The CpG graph can change only the finite-sample inductive bias, not the
  attainable error.
- A co-methylation graph is a function of the training covariance, which a linear clock already
  uses. So it adds no information about age; it can only reshape the penalty (Proposition 2).
  It helps only if the clock's weight vector is smoother on that graph than on a random graph.
- A graph over **samples of the same study** (cohort context) is different: it can lower the
  attainable error, because averaging over a study's samples reveals that study's offset
  (Proposition 3). This is the only kind of graph for which the theory leaves room for a real
  gain. It is transductive (it uses the new study's unlabelled samples), so it needs a protocol
  decision before any test-fold use.

## Model

Sample i of cohort c has standardized CpG values x_i in R^p and target t_i (transformed age):

    x_i = mu + beta * t_i + delta_c + eps_i,     t_i = m_c + u_i,

with independent m_c ~ N(m0, tau^2) (cohort mean age), u_i ~ N(0, s^2) (age spread inside the
cohort), delta_c ~ N(0, Sigma_d) (study offset, shared by all samples of c), eps_i ~ N(0, Sigma_e)
(sample noise: biology, cell mix, probe noise). Write sigma_t^2 = tau^2 + s^2 and
Sigma = Sigma_d + Sigma_e. Cohorts are independent.

Leave-study-out means: the training set D contains no sample of the test cohort c, so D is
independent of (t_i, delta_c, eps_i) for every test sample i.

## Proposition 1 (per-sample predictors: linear is optimal)

Let f be any measurable function of x_i and D (for example a GNN with a fixed CpG graph G built
from D, with any architecture and training procedure). Then

    E[(f(x_i, D) - t_i)^2] >= V1 := (1/sigma_t^2 + beta' Sigma^{-1} beta)^{-1},
    E|f(x_i, D) - t_i|     >= sqrt(2 V1 / pi),

and both bounds are attained by the linear predictor
f*(x) = m0 + V1 beta' Sigma^{-1} (x - mu - beta m0).

Proof. (x_i, t_i) is jointly Gaussian (a linear map of independent Gaussians), so t_i | x_i ~
N(f*(x_i), V1). D is independent of (x_i, t_i), so conditioning on (x_i, D) gives the same
distribution. For any value a, E[(a - t)^2 | x, D] = (a - f*)^2 + V1 and E[|a - t| | x, D] is
minimized at the conditional median, which equals f* for a Gaussian; the minimum is
sqrt(2 V1 / pi). Take expectations. QED.

Consequences:
- The graph G, its rewired copies and the empty graph all give classes inside "measurable
  functions of x_i". So in this model the real graph cannot beat its controls or a linear clock
  in population; any measured gap is finite-sample bias/variance or noise.
- Rewiring cannot hurt either, in population, if the architecture can still represent f*
  (a GNN with a linear skip, as ours, can).
- The bound depends on Sigma = Sigma_d + Sigma_e: study offsets act like extra noise that no
  per-sample model can remove.

## Proposition 2 (a co-methylation graph is a function of data the linear clock already uses)

The co-methylation graph is G = g(S), with S the CpG correlation matrix of the inner-train rows
(threshold and degree cap). Ridge and ElasticNet already use S (through X'X). So (X, y, G) carries
no more information about the weights than (X, y), by the data-processing inequality. What G can
change is the prior:

- A linear GNN (SGC-type, y = w' g(A) x with a polynomial filter g) predicts with v = g(A)' w,
  a linear clock. If g(A) is invertible it spans all linear clocks, so the graph only re-weights
  the penalty (ridge on w = ridge on v with covariance g(A)' g(A)).
- Graph-EN adds lambda w' L w: the MAP estimate under a prior w ~ N(0, (lambda L + ...)^{-1}),
  i.e. "weights are smooth on G".

So a CpG graph can help a linear-type clock only if the true weight vector is smoother on G than
on a random graph with the same degrees. This is testable on training rows (check E1 in the log:
Dirichlet energy of the fitted weights, real graph vs 20 rewirings).

## Proposition 3 (a graph over a cohort's samples can lower the attainable error)

Let f use all samples of the test cohort, X_c = {x_j : j in c} (unlabelled), for example a GNN on
a graph whose nodes are the cohort's samples. Its best error is V_c = Var(t_i | X_c) <= V1,
strictly when Sigma_d != 0. With a large cohort (n_c -> infinity), the cohort mean reveals
mu + beta m_c + delta_c and the deviation x_i - xbar_c reveals beta u_i + eps_i; the two parts are
independent, so

    V_inf = (1/s^2 + beta' Sigma_e^{-1} beta)^{-1} + (1/tau^2 + beta' Sigma_d^{-1} beta)^{-1}.

The deviation part uses only Sigma_e (the study offset cancels). So the gain V1 - V_inf is large
when study offsets are large compared with sample noise along beta, and small when sample noise
dominates. Proposition 3 says what is possible; whether a fitted model reaches it with 37 or so
training cohorts is an empirical question (checks E2-E3 in the log).

## Synthetic check (`src/graph_limits_sim_zr.py`)

200 CpGs, 40 training cohorts of 60, 400 new test cohorts, test MSE in transformed-age units
(seed 0). `sb` is the SD of the study offset along beta.

| | sb = 0 | sb = 0.5 | sb = 1.0 |
|---|---|---|---|
| Bound V1, any per-sample model | 0.225 | 0.403 | 0.771 |
| Bayes linear f* (true parameters) | 0.230 | 0.409 | 0.747 |
| Bound V_inf, cohort context | 0.204 | 0.401 | 0.698 |
| Ridge | 0.258 | 0.458 | 0.817 |
| ElasticNet | 0.249 | 0.445 | 0.819 |
| MLP | 0.386 | 0.600 | 1.072 |
| SGC+MLP, real graph | 0.344 | 0.554 | 1.011 |
| SGC+MLP, relabelled graph | 0.352 | 0.556 | 1.021 |
| Cohort context, fitted (linear) | 0.233 | 0.460 | 0.778 |

Every fitted per-sample model stays above V1, and f* reaches it (up to test-sample noise), as
Proposition 1 says. The graph helps the MLP a little here, as a prior, because the simulated
weights are built in co-methylated blocks; it does not bring the MLP near the linear models.

## What the ComputAgeBench data say (validation rows, `log/2026-11-19_zr_graph_limits.md`)

All on validation rows inside the training studies (seeds 0-2, 5 LSO folds, 15 units),
ElasticNet on the top 2,000 CpGs as reference (pooled MAE 3.273 years, cohort-mean 3.461):

- **Where the error is.** The mean absolute study offset is 1.52 years. Removing each
  validation cohort's offset with an oracle would leave 2.91 years pooled. So even perfect cohort
  context could gain at most about 0.36 years; most of the error is inside cohorts.
- **Is the clock smooth on the co-methylation graph?** Its weights are barely smoother on the
  real graph than on rewired graphs (normalised Dirichlet energy 1.83 vs 2.00 for ElasticNet,
  1.53 vs 2.00 for ridge; about 2 means neighbour weights uncorrelated). The marginal age
  correlations are very smooth (0.09 vs 1.62). Co-methylated CpGs carry the same age signal, so
  a multivariate clock needs one of them, not their average: the smoothness prior fits the
  marginal signal, not the clock (Proposition 2).
- **Graph variants tried, none clearly better than its non-graph or random-graph control**
  (differences on both scales within about 0.07 years): an MLP on co-methylation-smoothed CpGs
  (SGC+MLP, 1 or 2 hops) vs rewired, ER and no graph, alone and blended with ElasticNet;
  ElasticNet on smoothed CpGs; a GNN on a sample graph inside each cohort (2 folds); a
  sample-kNN smoothing of predictions (hurts); genomic-window regional features (1 fold, hurt).
- **Non-graph levers that did help on validation rows.** An equal-weight average of ElasticNet
  on 2,000 and 5,000 CpGs and an MLP on each one's selected CpGs: pooled 3.085 (+0.19 years,
  better in 13/15 units), cohort-mean 3.281 (+0.18, 12/15). The gain is almost all
  within-cohort error (2.91 to 2.74), the part Proposition 1 leaves to estimation, not to the
  graph. Anchor regression and control-CpG (RUV-style) factors did not help.

## Limits of these statements

- They assume linearity in t and Gaussian terms. Real methylation is nonlinear in age for
  children (the Horvath transform handles part of this), cell mix is not Gaussian, and offsets
  may differ by CpG group or platform in non-additive ways. Outside the model, a nonlinear model
  can beat a linear one; Proposition 1 then says only that a CpG graph must earn its gain from
  that nonlinearity, not from the graph as such.
- They are population statements. With finite samples a prior that matches the truth helps; the
  evidence on whether the co-methylation prior matches is empirical.
- They do not cover graphs that bring outside information (STRING, gene membership). Those can
  in principle carry information about beta that X does not; our P7 typed/prior runs did not
  show a clear gain (see the P7 entries in `reports/plan/protocol_p1.md` section 8).
