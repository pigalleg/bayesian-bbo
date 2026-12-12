# BBO capstone data datasheet

**Snapshot:** observations through repository Week 7; Week 8 contains a proposal and
predictions but no recorded evaluator outputs. Repository Week 0 is the supplied initial
data, and Week N is the Nth evaluated submission, not necessarily the course's round
number. The mapping to a tenth course round has not been established.

## Motivation

The dataset supports a black-box optimisation task: find high-scoring
inputs for eight unknown scalar-valued functions while using few external evaluations.
It supports comparing candidate-selection strategies and checking surrogate predictions,
not establishing a representative benchmark for all real-world optimisation problems.

The initial arrays and evaluator responses were supplied externally for the capstone;
the project contributor generated later candidate inputs, predictions and local
observation histories. The original function/data creators, their precise motivation,
and funding or organisational support are not recorded in this repository. Do not
assume the course provider created or funded the underlying functions.

## Composition

An observation is a function ID, a vector of continuous numerical inputs, and one
measured scalar output to maximise. Inputs are in `[0, 1)`; submitted coordinates
are rounded to six decimal places. The application examples in the
[benchmark descriptions](../doc/benchmark-functions.md) are illustrative, not evidence
that these are measurements from people, factories or other real systems.

| Function | Dimensions | Initial observations (Week 0) | Evaluated Weeks 1-7 | Total measured |
| --- | ---: | ---: | ---: | ---: |
| F1 | 2 | 10 | 7 | 17 |
| F2 | 2 | 10 | 7 | 17 |
| F3 | 3 | 15 | 7 | 22 |
| F4 | 4 | 30 | 7 | 37 |
| F5 | 4 | 20 | 7 | 27 |
| F6 | 5 | 20 | 7 | 27 |
| F7 | 6 | 30 | 7 | 37 |
| F8 | 8 | 40 | 7 | 47 |
| **Total** | | **175** | **56** | **231** |

These are sparse samples of continuous search spaces, not complete enumerations.
The initial sampling design and representativeness are not documented. Later
observations are adaptively selected and cluster around promising or informative
areas; they should not be treated as an unbiased sample of the domain. Higher
dimensions have particularly sparse coverage. Function 9 exists in the package
specification but is outside this eight-function capstone dataset.

The originals are NumPy `.npy` input/output arrays. Local cumulative `.npz` files
add week labels and pre-evaluation predicted means and standard deviations; the
initial rows have missing (`NaN`) predictions because none were saved for them.
The measured output is the target, not a human annotation. Week 8 has eight
candidate inputs and model predictions but no measured targets. Weekly JSON rows
link each input, prediction and, when available, outcome by function order and
week; see [data flow](../doc/data-flow.md) for field definitions.

No permanent train/test split is supplied. For sequential evaluation, train only
on earlier weeks and test on the next recorded week; retain a later untouched
period if comparing or tuning policies. Shuffled cross-validation is a useful
additional diagnostic but can leak later information into an earlier prediction
and does not simulate deployment. The small, adaptive sample limits both.

The inputs and scores are numerical synthetic benchmark records; no personal
identifiers, demographic attributes or offensive text are documented. Accordingly,
demographic subpopulations and re-identification are not applicable to the
documented records. The external source's full provenance has not been verified.

## Collection process

The supplied Week 0 arrays were followed by one query per function per weekly
submission. A GP-based workflow and explicitly recorded heuristics selected later
inputs; an external evaluator returned outputs. Candidate pools and heuristics
changed over time, so sampling was neither uniformly random nor a controlled
comparison between policies. Initial sampling and evaluator implementation,
including any randomness or noise, are not documented in full.

The Week 1 update was recorded as received on 2026-10-05; the precise evaluation
dates and full collection timeframe are not recorded. Week labels describe
submission order, not verified dates. Because the documented records are synthetic
function evaluations rather than records about human participants, informed
consent, withdrawal and participant impacts are not applicable to this project
workflow; any external ethical review is unknown.

## Preprocessing, cleaning and labelling

The initial arrays are retained locally without modification. Evaluator text
attachments are converted into ordered weekly JSON and imported into cumulative
per-function arrays. Validation checks dimensionality, finite values, input
bounds, alignment and conflicting duplicates. Week labels identify when each
observation became available. Initial rows intentionally lack saved predictive
means and standard deviations; missing predictions are not measured zeroes.

Predicted means, uncertainty, acquisition settings and expected best-so-far are
derived model outputs, distinct from evaluator results. Historical predictions
must use only prior observations. Local rank-Gaussian target transformation is
used for some candidate generation; it does not replace the stored measured
outputs. See [data placement and provenance](../data/README.md) and
[data flow](../doc/data-flow.md).

## Uses and limitations

Suitable uses include experiments in sequential optimisation,
within-function prediction diagnostics, and comparisons that respect the
observation cutoff. Adaptive sampling, small datasets, potential noise, limited
coverage and model-selected regions can bias conclusions. The data do not establish
fairness or performance on real people or operational systems and should not be
used alone to justify safety-critical, clinical or other consequential decisions.
Function scores have different scales and are not directly comparable.

## Distribution

The project repository contains weekly JSON records and some evaluator text
exports. Initial `.npy` files and cumulative `.npz` files are ignored by Git and
must be obtained separately from their authorised source or backed up locally;
the repository alone therefore does not supply the complete training data.
The external evaluator is also required for new measured outcomes.

The repository is intended for sharing via GitHub. Availability of the supplied
initial data, redistribution rights, intellectual-property terms, fees and any
external data licence are not documented; confirm permission and applicable
course terms before redistributing them. Public visibility alone is not a licence.

## Maintenance

The repository contributor maintains the code, weekly records and documentation;
no separate institutional maintainer or long-term preservation commitment is
documented. Git tracks versioned files, while ignored initial and cumulative arrays
need separate authorised backup. New outputs should be validated and imported with
the existing workflow without overwriting historical submissions or predictions.
Update this datasheet's counts, dates, provenance and permissions as they become
known.
