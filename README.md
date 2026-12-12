# Bayesian Black-Box Optimisation (BBO)

This repository contains the code, analysis notebooks and records for a Bayesian
black-box optimisation capstone. Start with the project documents below for
context; the README is an entry point, while detailed dataset and approach
descriptions live in their respective reports.

## Project overview

The project investigates how to find high-performing inputs for unknown
functions when evaluations are limited. The repository supports the full
analysis workflow, from reviewing observations to recording candidate
submissions and measured results. Dataset provenance and scope are documented
in the [datasheet](reports/data-datasheet.md).

## Inputs and outputs

The optimiser uses previously evaluated numeric inputs and their measured
scores to propose a candidate. It also reports model-based predictions and an
acquisition score; these are not substitutes for the external evaluator's
measured result. See [data flow](doc/data-flow.md) for record formats and the
[datasheet](reports/data-datasheet.md) for dataset composition.

## Technical approach

The project uses Gaussian-process-based Bayesian optimisation to guide
candidate selection under a limited evaluation budget. The model card describes
how the approach evolved, how it is evaluated, and its assumptions and
limitations; implementation and analysis details are linked from the
[documentation index](doc/README.md).

## Project documents

- [Data datasheet](reports/data-datasheet.md): dataset purpose, provenance,
  composition, collection, distribution and maintenance.
- [Model card](reports/model-card.md): optimisation approach, intended use,
  evaluation, assumptions and limitations.
- [Documentation index](doc/README.md): benchmark notes and analysis workflows.
- [Data flow](doc/data-flow.md): how submissions, predictions and measured
  outcomes are recorded.
- [Data placement and provenance](data/README.md): local data layout and import
  instructions.

## Repository layout

- [`src/bayesian_bbo/`](src/bayesian_bbo/): reusable optimisation and analysis
  code.
- [`notebooks/`](notebooks/): exploratory analysis and weekly workflows.
- [`data/weekly_updates/`](data/weekly_updates/): versioned submission inputs,
  predictions and available evaluator outputs.
- [`reports/`](reports/): project datasheet and model card.

Initial arrays and cumulative observation archives may be excluded from Git;
consult the [datasheet](reports/data-datasheet.md) and
[data instructions](data/README.md) before attempting to reproduce analyses.

## Setup and tests

Use a suitable existing Python 3.10+ environment:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

For notebook execution, install the project dependencies and launch Jupyter:

```bash
jupyter notebook
```
