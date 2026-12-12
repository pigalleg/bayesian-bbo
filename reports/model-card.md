# Model card: Gaussian-process Bayesian black-box optimisation

Structure adapted from the [Google DeepMind Gemma 3 model card](https://gemma.ai/models/gemma-3/),
using its separation of model information, data, implementation, evaluation and
responsible use. This card describes a different model and task.

## Overview

| Item | Description |
| --- | --- |
| Approach | Sequential Bayesian optimisation with Gaussian-process (GP) surrogates, acquisition functions and explicit heuristics |
| Version | Repository package `bayesian-bbo` 0.1.0; the policy evolves as new observations and diagnostics become available |
| Scope | Describes the reusable optimisation approach, not the status or results of a particular submission |

The dataset, provenance and sharing limits are described in the
[datasheet](data-datasheet.md). The benchmark contains eight functions, each
optimised independently. Run-specific candidates, outcomes and settings belong
in the [weekly records](../data/weekly_updates/) and workflow documentation.

### Inputs and outputs

- **Inputs:** previous evaluated vectors and scalar scores for one function, plus
  the model and search configuration. Coordinates lie in `[0, 1)` and dimensions
  range from two to eight across the functions.
- **Outputs:** a six-decimal candidate vector, predicted mean and standard
  deviation, and an acquisition score. An external evaluator supplies the
  measured score; the prediction is not an observed result.

## Intended use

### Appropriate use

The approach is suitable for bounded continuous black-box searches
where evaluations are expensive and a small set of observations is available.
It produces candidate inputs and model-based means, uncertainties and acquisition
scores for review; it does not evaluate the true function itself.

### Uses to avoid

Do not treat it as a guaranteed global optimiser, a calibrated risk estimator or
a validated decision system for clinical, safety-critical or other consequential
use. Results on these synthetic functions do not establish real-world performance.

## Approach and evolution

### Data and preparation

Each function's GP is fitted on its own initial observations and the measured
results available at the time of a proposal. Historical predictions use an
explicit training cutoff to avoid including future outcomes. Inputs and outputs
are validated and aligned by function and submission; some local candidate
searches use rank-Gaussian targets. The [datasheet](data-datasheet.md) records
the data composition and provenance.

### Implementation

The implementation uses Python, NumPy, SciPy and scikit-learn; package and
dependency requirements are in [pyproject.toml](../pyproject.toml). The
[shared configuration](../src/bayesian_bbo/config.yaml) and the corresponding
notebook document run-specific settings such as random seed, candidate-pool
size, kernels and length-scale caps. These settings may change as the strategy
evolves, so consult the record for the run being reproduced. Hardware and exact
environment details for all historical runs are not recorded.

### Decision process

At each submission, fit a GP to past inputs and measured outputs, propose an
input, record its prediction before evaluation, and append the external result
after it arrives. Most later submissions use expected improvement (EI), with
`xi = alpha * std(y)` as a function-specific improvement threshold. Higher xi
changes the acquisition criterion, not the GP's fixed-point mean or uncertainty.
Heuristic choices are scored by the global GP but are not claimed to maximise it.

### Strategy evolution

The strategy began with a GP and upper confidence bound (UCB) baseline, then
shifted mainly to expected improvement (EI). Kernel comparisons, length-scale
and alpha/xi sensitivity analyses, and sequential prediction diagnostics
informed per-function choices. Where global surrogate suggestions appeared
poorly identified, explicit information-seeking or local heuristics were used.
Later experiments added space-partitioning for local candidate generation and
Sobol screening with L-BFGS-B acquisition polishing. These are techniques in
the evolving workflow, not a mandatory fixed sequence or a guarantee of
improvement. The rationale and exact settings for individual submissions are
preserved in the [workflow documentation](../doc/README.md).

For example, observed movement toward a boundary motivated testing nearby
candidates for one function. This is a hypothesis-driven local probe, not
evidence that the boundary is a global optimum. Candidate policies and per-run
search sizes may change; a finite search cannot certify a global EI or objective
maximum.

## Performance and evaluation

### Evaluation design and metrics

The evaluation uses measured outputs from the external evaluator and
pre-evaluation GP predictions. Best measured output tracks optimisation progress
within each function; rolling-origin backtests and shuffled cross-validation
provide complementary surrogate diagnostics. Queries are adaptive rather than
an independent or uniformly sampled benchmark, so results describe these
functions and this search history, not general-purpose performance.

### Results

The main optimisation metric is best **measured** output so far; larger is better
within each function. In the recorded benchmark history, every function has
improved on its initial best at least once. Exact best values and the latest
submission outcomes change as observations accumulate; consult the
[weekly records](../data/weekly_updates/) for the current results. These
descriptive outcomes are not a controlled comparison against a baseline or
evidence that a specific alpha or kernel caused the gains.

### Predictive uncertainty

Predictive diagnostics include residuals `(actual - predicted mean) / predicted
std`, empirical interval coverage, RMSE, MAE and negative log likelihood in
kernel comparisons. Coverage and residual diagnostics should be recomputed as
new outcomes arrive. The accumulated observations are few and adaptively
sampled, not independent estimates of future coverage; do not assume nominal
Gaussian coverage or rely on model-based improvement probabilities as
guarantees. The [workflow documentation](../doc/README.md) links the progress
and calibration analyses.

## Assumptions and limitations

- GP predictions assume a degree of smooth, learnable structure and depend on
  kernel, length-scale and noise choices; an apparent flat direction or
  length-scale bound is not proof that the objective ignores that input.
- Sequential selection concentrates queries in promising regions, leaving gaps
  and potentially missing narrow or distant optima, especially in higher
  dimensions. Initial sampling and evaluator noise are not fully documented.
- A small number of results per function gives weak evidence for choosing
  among kernels, alpha values or heuristics. Changing several settings at once
  prevents causal attribution.
- Finite screening, local polishing and six-decimal inputs impose computational
  and resolution limits. Predicted EI and expected best are not observed gains.
- Rolling-origin backtests use only earlier data for each prediction; shuffled
  folds are a supplementary diagnostic, not a substitute for temporal testing.

## Transparency, ethics and reproducibility

### Reproducibility

The [weekly workflows](../doc/README.md) document candidate rationale, failed
choices and overrides; [weekly records](../data/weekly_updates/) distinguish
inputs, predictions and measured outputs. Reproduction requires the authorised
initial arrays, relevant weekly observations, exact training cutoff, code and
dependencies, kernel and optimiser settings, seed and candidate-pool size.
Acquisition metadata alone does not capture the full fitted model or search.
Initial arrays and aggregate `.npz` files are Git-ignored, so a repository
checkout alone cannot reproduce the fits.

### Responsible use

This transparency helps another researcher challenge assumptions and adapt the
method responsibly, but synthetic benchmark performance does not demonstrate
fairness, safety or fitness for a real population. Before real-world use,
evaluate domain-specific harms, data rights, uncertainty calibration and the
cost of failed evaluations.

### Information still needed

This card describes the method and stable evaluation principles rather than
duplicating a changing results table. Keep exact candidates, measured outcomes,
and per-run configuration in the weekly records so the card remains useful as
the experiment continues. Data provenance and environment details remain
incomplete; see the [datasheet](data-datasheet.md) and run-specific records.
