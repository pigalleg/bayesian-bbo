# Week 7 workflow: local structure and Week 8 proposal

## Scope

This workflow covers the analysis of observations through Week 7 and the Week 8 proposal.
It uses the following notebook sequence:

1. [00_optimum_progress.ipynb](../notebooks/week_7/00_optimum_progress.ipynb) reports Week 7 outcomes and cumulative calibration.
2. [02_all_functions_surrogate_diagnostics.ipynb](../notebooks/week_7/02_all_functions_surrogate_diagnostics.ipynb) compares kernels with shuffled and rolling-origin backtests.
3. [05_space_partitioning_candidates.ipynb](../notebooks/week_7/05_space_partitioning_candidates.ipynb) derives local candidates for Functions 1-3.
4. [06_gaussian_estimations.ipynb](../notebooks/week_7/06_gaussian_estimations.ipynb) combines those heuristics with global EI candidates and exports Week 8 predictions.

Candidate provenance is represented by `BayesianOptimizer.suggest_with_metadata()`:
`candidate_strategy` identifies global versus space-partitioning selection,
`surrogate_scope` records the GP used for the exported statistics, and
`local_partitioning` records whether the candidate came through a local partition.
When `candidate_strategy="space_partitioning"`, exported means, standard deviations,
EI scores, and `target_space="original"` use an original-scale GP fitted to the active
promising leaf. Rank-Gaussian targets remain selection-only diagnostics.

## Week 7 observations

Only F1 and F5 improved their incumbents. F5 reached `8662.405001` at the exact upper corner
`(0.999999, 0.999999, 0.999999, 0.999999)`, strongly supporting a corner-directed F5 policy.
F4 produced the largest miss, with residual `-2.470 sigma`; F5 was the largest upward surprise,
with residual `+7.004 sigma`.

## Week 8 policy

All functions use `alpha = 0.1`, favoring exploration while retaining EI. The resulting
`xi = alpha * std(y)` is function-specific and is stored with the exported acquisition settings.

| Function | Kernel | Candidate type | Week 8 submission |
| ---: | --- | --- | --- |
| F1 | Rational Quadratic | Space-partitioning heuristic | `0.568810-0.689050` |
| F2 | RBF | Space-partitioning heuristic | `0.727972-0.917189` |
| F3 | Rational Quadratic | Space-partitioning heuristic | `0.000117-0.293670-0.424880` |
| F4 | Matérn 3/2 | Surrogate-based Sobol/L-BFGS EI | `0.374346-0.404635-0.365975-0.366292` |
| F5 | Rational Quadratic | Near-corner heuristic | `0.999999-0.999999-0.999999-0.999998` |
| F6 | Rational Quadratic | Surrogate-based Sobol/L-BFGS EI | `0.440091-0.463446-0.626889-0.784853-0.160725` |
| F7 | Matérn 3/2 | Surrogate-based Sobol/L-BFGS EI | `0.000000-0.000000-0.999999-0.303012-0.300553-0.709752` |
| F8 | Rational Quadratic | Surrogate-based Sobol/L-BFGS EI | `0.012659-0.127953-0.155557-0.000000-0.528561-0.270311-0.103966-0.999999` |

F1-F3 use the integrated space-partitioning strategy with 2048 local Sobol points,
minimum region size 4, maximum depth 3, trust length 0.4, rank-Gaussian local
targets, `acquisition='ei'`, and seed 42. Selection uses the rank-space local GP;
the currently saved original-scale mean, standard deviation, and EI come from a
separately fitted local leaf GP. These Week 8 statistics were retrospectively
recomputed and are not the original pre-evaluation forecasts.

The exact F5 corner was already evaluated in Week 7, so the exported point moves only the
last coordinate to `0.999998`. It remains inside the upper-corner region and is not reused.

## Surrogate-based candidate decisions

The rolling-origin and shuffled diagnostics inform the F4, F6, F7, and F8 kernel choices:

- **F4:** retain Matérn 3/2. It is stable in the sparse four-dimensional history and remains
  substantially better than the training mean.
- **F5:** use Rational Quadratic for its global-GP prediction, but override the acquisition
  result with the upper-corner heuristic based on the measured trend.
- **F6:** switch to Rational Quadratic. The Week 7 rolling backtest gives its lowest F6 RMSE,
  MAE, and NLL, with full 95% coverage.
- **F7:** retain Matérn 3/2 for the surrogate-based EI search. It has the lowest rolling RMSE
  alongside useful local structure in the six-dimensional search space.
- **F8:** use Rational Quadratic for the EI search. It has strong rolling NLL and 100% rolling
  95% coverage in the Week 7 diagnostic comparison.

The remaining four points use the configured 1,000,000-candidate Sobol/L-BFGS search in
Notebook 06. This is a model-based finite-pool decision, not a global optimum certificate.

## Export

Notebook 06 writes and verifies both Week 8 files:

- [`data/weekly_updates/week_8/inputs.json`](../data/weekly_updates/week_8/inputs.json)
- [`data/weekly_updates/week_8/predictions.json`](../data/weekly_updates/week_8/predictions.json)

The export preserves the incumbent and selected alpha/xi settings, stores the
original-scale EI score, records candidate provenance, and records expected
best-so-far using EI at `xi = 0`. Notebook 06 currently passes `overwrite=True`;
do not rerun its export cell against the historical Week 8 files without explicit
approval to replace them.
