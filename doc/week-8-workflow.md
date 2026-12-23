# Week 8 workflow: measured outcomes

## Scope

This workflow records the completed Week 8 batch and updates [00_optimum_progress.ipynb](../notebooks/week_8/00_optimum_progress.ipynb) for the observations through Week 8.

## Week 8 observations

The cumulative `inputs.txt` and `outputs.txt` exports contain one eight-function batch for each week. Their final list matches the stored Week 8 proposal and [outputs.json](../data/weekly_updates/week_8/outputs.json).

The residuals and coverage below were calculated before the Week 8 F1-F3 prediction
statistics were recomputed retrospectively using local leaf GPs. The measured outputs
and incumbent comparisons are unchanged, but these historical calibration figures do
not describe the current prediction file.

| Function | Previous best | Week 8 output | Residual z | Within 1.96 std? | Improved incumbent? |
| ---: | ---: | ---: | ---: | :---: | :---: |
| F1 | 0.000008654 | 0.000010392 | +0.984 | Yes | Yes |
| F2 | 0.638942373 | 0.564948369 | +1.388 | Yes | No |
| F3 | -0.005894718 | -0.020350135 | +1.154 | Yes | No |
| F4 | 0.687026885 | 0.564256380 | +0.558 | Yes | No |
| F5 | 8662.405001 | 8662.385627 | +2.053 | No | No |
| F6 | -0.332792593 | -0.150812763 | +3.631 | No | Yes |
| F7 | 2.515627681 | 1.177347366 | -5.972 | No | No |
| F8 | 9.976219377 | 9.835755968 | +0.299 | Yes | No |

F1 and F6 improved their incumbents. F5, F6, and F7 had residual magnitudes above 1.96 standard deviations.
Across all 64 saved weekly predictions, coverage was 25 observations within 1 standard deviation
(39.1%) and 42 within 1.96 standard deviations (65.6%). These are descriptive calibration
diagnostics, not coverage guarantees.

## Data integration

The Week 8 batch was converted and appended without modifying the initial arrays:

- [week_8/inputs.json](../data/weekly_updates/week_8/inputs.json)
- [week_8/outputs.json](../data/weekly_updates/week_8/outputs.json)
- [week_8/predictions.json](../data/weekly_updates/week_8/predictions.json)

Each of the eight per-function `all_observations.npz` aggregates now ends with `week = 8`.
The Week 8 candidate coordinates and measured outcomes are unchanged; F1-F3 saved
prediction statistics were retrospectively recomputed and are not the original forecasts.

## Notebook

Run [00_optimum_progress.ipynb](../notebooks/week_8/00_optimum_progress.ipynb) with `CURRENT_WEEK = 8`.
It reports current-week outcomes, cumulative best-so-far progress, and predictive residual calibration
using only saved predictions and observations through Week 8.
The progress figure includes EI alpha on a secondary axis, reconstructed as saved xi divided
by the population standard deviation of observations available before each query.
Week 1 used UCB and therefore has no alpha marker. The weekly error dashboard shows
actual-minus-predicted errors with saved uncertainty margins, standardized residuals, incumbent
improvements, and weekly and cumulative interval coverage.

## Submitted Week 9 candidate policy

The saved Week 9 inputs and predictions use observations through Week 8 and retain
the previous kernel choices and `alpha = 0.1`. The submitted F4 candidate used
partitioning. The current [Notebook 06](../notebooks/week_8/06_gaussian_estimations.ipynb)
configuration instead selects global EI for F4 on a future run; its saved outputs
still show the submitted partitioned run. These choices are informed by a small,
uncontrolled history and do not establish which strategy is best.

| Function | Strategy | Rationale |
| --- | --- | --- |
| F1 | Space partitioning | Several best results lie near `(0.56-0.57, 0.68-0.69)`; Weeks 7 and 8 improved the incumbent. |
| F2 | Space partitioning | The Week 6 incumbent is near other strong observations. Weeks 7 and 8 did not improve it, so this is tentative. |
| F3 | Global EI | The best remains Week 1's result; recent local candidates have not improved it. |
| F4 | Space partitioning | The submitted candidate used a shallow partition. Its local-GP prediction was much lower than the incumbent; the notebook is now configured to use global EI instead. |
| F5 | Explicit heuristic | The upper corner produced the best result. The user selected `(0.999999, 0.999999, 0.999999, 0.990000)` as an exploratory fourth-coordinate perturbation rather than another nearly identical corner point; its outcome is unknown. |
| F6 | Global EI | The Week 8 global candidate improved the incumbent to `-0.150813`. |
| F7 | Global EI | The Week 8 boundary candidate performed poorly; monitor the model's boundary preference rather than assuming it is promising. |
| F8 | Global EI | Eight dimensions and limited observations make a small leaf particularly risky. |

The submitted partitioning used at most three splits for F1/F2 and one for F4, a
minimum of four points per child, 2,048 local Sobol candidates, and a trust length
of 0.4. The current notebook configures partitioning for F1/F2 only.
The notebook reports the actual split count, active points, and whether region
filtering was used: a requested partition can stop without a split. Rank-Gaussian
local targets select the candidate; an original-scale leaf GP supplies its saved
mean, standard deviation, and EI. Global GP curves in diagnostic plots can
therefore differ from local candidate markers.

Global EI uses the configured 1,000,000-candidate Sobol/L-BFGS search. The F5
heuristic is scored by the global GP; its metadata records `search_strategy` as
`explicit_heuristic` and `candidate_strategy` as `global` because the latter field
distinguishes global from partitioned surrogate scope. Export protects existing
different Week 9 files and never overwrites them by default. Advance the training
cutoff and export week only after the next observations are available and imported;
do not replace the submitted Week 9 files.

### Review before submission

The submitted F4 partition candidate had a local original-scale GP mean of
`-17.478`, versus the measured incumbent `0.687`, and EI of about `1.84e-7`.
Its fitted trust box spanned the full domain in two dimensions. F4 is now configured
for global EI in the notebook, without changing the submitted candidate or saved
predictions. Rank-Gaussian selection and original-scale scoring use different GP
fits, so their rankings need not agree. The F1 candidate's original-scale EI rounds
numerically to zero with the selected xi, despite being selected using positive
rank-space EI. No Week 9 outcomes are recorded yet.
