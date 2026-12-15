# PELT/BCPA and hybrid configurations with movement label groups

Default multi-study runs exclude `bettong_gardiner`, whose reference states
are not manually observed. Its source data and explicit study selection remain
available.

Edit `CONFIGS` in [`run_pelt_hybrid_studies.py`](run_pelt_hybrid_studies.py):

```bash
python -m benchmarks.run_pelt_hybrid_studies --plot
```

`pelt_config` (`bcpa_config`) exposes feature lists, penalty, minimum segment
size and boundary jump; `hybrid_config` also exposes HMM scaling and posterior-sum
or majority-vote segment labelling. All methods share the HMM runner, CSV
schemas, per-study callables and saved-result plotting.

**New runs default to grouped movement references for every method**, including
both HMM variants: sit/stand/body care/resting/preen become inactive/maintenance,
forage/foraging/grazing become foraging, and walk/fly/travelling become travel.
The cattle complement `not_grazing` stays distinct; it is not a resting label.
Original labels remain in the outputs and `label_groups.csv` records every
mapping. Auto state counts use group counts. `--labels original` retains the
old reference resolution for a new experiment; old results are not overwritten.
State-wise `accuracy_percent` reports `100 * true_positive / reference_support`;
the same percentages appear as `state_<ID>_accuracy_percent` in `scores.csv`.
See the [PELT/hybrid and grouping guide](../docs/pelt-hybrid-studies-benchmark.md).

# HMM feature configurations across all annotated studies

Edit `CONFIGS` in [`run_hmm_studies.py`](run_hmm_studies.py), then run:

```bash
python -m benchmarks.run_hmm_studies --plot
```

Gaussian HMM accepts feature lists such as `["speed", "turn_angle"]`.
MovementHMM uses its fixed `["distance", "signed_turn_angle"]` pair, with
configurable zero-step inflation. Both expose state count, sampling choices,
and minimum direction distance. Every configuration is fitted independently
to all CSVs in `data/annotated_studies_movebank/`. `--study` selects individual
studies; `--smoke` performs a small-budget functional run.

Each experiment writes `scores.csv` with one row per study/configuration and
the full effective configuration, plus per-point predictions and per-class
metrics. Saved run references can be plotted with `plot_results(refs)` without
refitting. Scores are in-sample and reference-aligned; unknown labels are
excluded, uncovered eligible labels count as errors, and coverage is reported.
See the [configuration and plotting guide](../docs/hmm-studies-benchmark.md).

# Oystercatcher annotated states

An external classical BCPA reference and a controlled PELT improvement grid run
with the CRAN R package `bcpa`:

```bash
mkdir -p /tmp/hmmcma-r-library
Rscript -e 'install.packages("bcpa", lib="/tmp/hmmcma-r-library", repos="https://cloud.r-project.org", dependencies=FALSE)'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hmmcma-matplotlib \
  .venv/bin/python -m benchmarks.oystercatcher_bcpa_reference
```

R dependencies `Rcpp`, `plyr`, and `jsonlite` must be available. The
[reference findings](../docs/benchmarks/oystercatcher_bcpa_reference/findings.md)
and [full report](../docs/benchmarks/oystercatcher_bcpa_reference/report.md)
distinguishes the original likelihood/autocorrelation-based method from this
repository's PELT/RBF + KMeans pipeline. It runs native irregular episodes and
the strict main-cadence blocks separately, exposing unsupported short sequences.
The R package's default window is 50; main-cadence blocks have at most 25
scored observations. Recurring three-state classifiers added after R phase
detection are labelled explicitly. Forty-eight additional PELT runs test log
distance/speed and signed-log persistence on the same scored cohort as before.
RDS package outputs, boundary metrics, predictions, feature means and full
provenance are saved beside the report. `--reuse-r` reuses the saved R fits.

A dedicated low-penalty BCPA/PELT experiment runs with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hmmcma-matplotlib \
  .venv/bin/python -m benchmarks.oystercatcher_pelt_sweep
```

It fits 240 PELT configurations (penalties 0.01–16, minimum segment sizes
1/2/3/5, six movement representations) and six matched Gaussian HMM controls.
The [findings](../docs/benchmarks/oystercatcher_pelt_sweep/findings.md) explain
the measured penalty/clustering trade-off and show state means. The
[generated report](../docs/benchmarks/oystercatcher_pelt_sweep/report.md) compares
reference macro IoU/accuracy, observable state switches, boundary agreement,
segment oracle accuracy, and differences between state feature means. CSVs
include all predictions, per-state means/standard deviations, pairwise mean
gaps, and between-state variance fractions (η²). All candidates use three
states, jump 1, and the same main-cadence scored observations for fitting.
Production `BCPA.annotate` parity is checked for each feature-set winner and
its penalty-8/minimum-size-3 control. Results describe in-sample tuning.
Use `--penalties`, `--min-sizes`, `--features`, `--seeds`, `--n-iter`, and
`--output-dir` to run a smaller or different grid without replacing this report.

The Gaussian versus gamma/von Mises comparison runs with:

```bash
.venv/bin/python -m benchmarks.oystercatcher_movement_hmm
```

It fits all variants on one main-cadence cohort, including a pair with exactly
matched step/signed-turn observations. Outputs, reproducibility metadata and
an explanation of the in-sample scores are written to
[`docs/benchmarks/oystercatcher_movement_hmm/`](../docs/benchmarks/oystercatcher_movement_hmm/report.md).
See [the separate model comparison](../docs/movement-hmm-comparison.md) for the
emission formulas, API and assumptions.

`oystercatcher.py` converts `oystercatcher_annotated_trajectories.csv` to a
gap-cleaned Movebank-shaped copy. A gap longer than six hours starts a new
episode/trajectory ID by default, and the first post-gap boundary record is
excluded. The original bird ID remains in `source-individual-local-identifier`.
Use `--max-gap-hours` to change the cutoff or `--keep-gap-boundary-records` to
retain those episode-start fixes.

The script plots and summarises both the original five labels and this grouped
three-state reference:

- `inactive/maintenance`: sit, stand, and body care;
- `foraging`: forage;
- `flight/travel`: fly.

Movement features match `test_common_pipeline.py`: time-normalized persistence
velocity. Lateral velocity and acceleration are optional benchmark variants. Because features are computed by episode, no movement
step crosses a removed gap.

Run it from the repository root:

```bash
MPLCONFIGDIR=/tmp/hmmcma-matplotlib .venv/bin/python -m benchmarks.oystercatcher
```

The Movebank copy is written to `benchmarks/oystercatcher_movebank.csv`.
`plots/oystercatcher/` receives original/grouped state plots, count tables,
feature summaries, and `episodes.csv`. `original_by_trajectory/` and
`grouped_by_trajectory/` contain the same two-panel plot for every episode.
The converter also removes 52 repeated annotation-boundary rows whose bird,
timestamp, observation ID, location, and behavioural stage are identical.

The criteria starter only loads and reports the prepared collection. It
contains a commented three-rule example to extend:

```bash
MPLCONFIGDIR=/tmp/hmmcma-matplotlib .venv/bin/python -m benchmarks.oystercatcher_criteria
```

For day-to-day application, `oystercatcher_application.py` is the smaller
method-selection entry point. It reuses the conversion/loading helpers and
switches between the reference labels, criteria, HMM, BCPA, and BCPA-HMM:

```bash
# Three grouped states with criteria (the default)
.venv/bin/python -m benchmarks.oystercatcher_application

# Five HMM states against the original label vocabulary
.venv/bin/python -m benchmarks.oystercatcher_application \
  --method hmm --labels original --num-states 5

# Four BCPA clusters with a different change-point penalty
.venv/bin/python -m benchmarks.oystercatcher_application \
  --method bcpa --num-states 4 --penalty 10
```

Every run receives its own directory under
`plots/oystercatcher/application/`, including annotated points, metrics,
feature summaries, a combined plot, per-episode plots, and one WGS84
Movebank-style `trajectory_collection.pickle` containing every episode. Pass
`--combined-only` to skip the per-episode plots. Criteria parameters can be
varied directly with `--inactive-radius`, `--travel-radius`,
`--heading-range`, `--max-foraging-hops`, and `--observation-variance`; use
`--run-name` to keep each CLI run in a separate directory. Criteria outputs
always use `0=inactive/maintenance`, `1=foraging`, and `2=flight/travel`, so
labels and plot colours remain comparable across runs.

An extensive class-aware parameter search across HMM, BCPA, BCPA-HMM, and
criteria segmentation is available separately:

```bash
MPLCONFIGDIR=/tmp/hmmcma-matplotlib \
  .venv/bin/python -m benchmarks.oystercatcher_parameter_search
```

It selects on macro state IoU with timestamp-aligned accuracy as a tie-breaker,
never DTW. Candidates compare persistence alone, velocity components, optional acceleration,
and speed plus turn angle; redundant speed/distance combinations are excluded. Outputs, complete candidate records, best plots, and one
all-episode Movebank-style pickle per family go to
`plots/oystercatcher/parameter_search/`; see its
`parameter_search_summary.md` for the methodology and results.

# Bettong Sifa visual benchmark

This benchmark filters `Sifa` (case-insensitively) from
`tests/Gardiner- Habitat.Perception.Bettongs.csv`, converts the fixes to a
Movebank-shaped CSV, and saves separate spatial/timeline plots for:

- the `states` ground truth (1/2/3 = resting/foraging/traveling);
- three HMM configurations;
- BCPA penalties 3, 8, and 15;
- hybrid BCPA-HMM penalties 3, 8, and 15, plus majority-vote smoothing;
- nine three-rule C++ criteria variations, including baseline,
  compact/wide-resting, relaxed-direction, speed-stability, and variants
  selected for accuracy, balanced accuracy, or minority-class recall.

Run it from the repository root:

```bash
MPLCONFIGDIR=/tmp/hmmcma-matplotlib .venv/bin/python -m benchmarks.bettong_sifa
```

Outputs go to `plots/bettong_sifa/` by default. `runs.json` records the exact
parameters and scores, and `sifa_movebank.csv` is the converted input. Every
plot title shows direct accuracy, balanced accuracy, and categorical DTW
similarity against the ground-truth `states` sequence.

The source coordinates are assumed to be GDA94 / MGA zone 55
(`EPSG:28355`). Override this if the dataset metadata specifies a different
CRS:

```bash
.venv/bin/python -m benchmarks.bettong_sifa --source-crs EPSG:32755
```

`--num-states` controls HMM, BCPA, and hybrid state counts and defaults to 3.
The semantic C++ criteria run is included only for three states, because its
rules explicitly represent resting, foraging, and traveling.

The criteria variations change the resting enclosing-disk radius, traveling
heading range, maximum foraging episode length, and optionally the permitted
within-segment speed range. Their exact numeric values are recorded in
`runs.json`.

Accuracy measures the timestamp-aligned fraction of matching labels. Balanced
accuracy averages recall across resting, foraging, and traveling so the common
foraging class cannot dominate the result. Categorical DTW uses zero cost for
matching labels and one for mismatches, allowing small boundary shifts without
treating numeric state IDs as continuous quantities.

After scoring all runs, the highest timestamp-aligned-accuracy result from
each method family is saved under `best_trajectory_collections/` as a pickled
MovingPandas `TrajectoryCollection`. These exports follow MoveApps conventions:
WGS84 geometry, an object-dtype `individual_local_identifier`, a
`timestamp_utc` index, underscore-style Movebank fields, and the predicted
`state`. Constant `benchmark_*` columns identify the winning run and scores.

# Changes against the pre-change Oystercatcher implementation

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hmmcma-matplotlib \
  .venv/bin/python -m benchmarks.oystercatcher_ablation
```

The [report](../docs/benchmarks/oystercatcher_main_dt/report.md) records fixed-budget
ablations on the dominant-cadence cohort, macro IoU/accuracy, coverage and both
hybrid label rules.
`runs.json`, `scores.csv`, `manifest.json`, interval counts, aligned predictions
and a standalone comparison figure are saved beside it. The frozen baseline is
versioned under `benchmarks/baselines/`; it includes pre-existing uncommitted code.
No result is presented as held-out validation, and missing terrain is not fabricated.

Select the hybrid rule in the application with
`--method bcpahmm --segment-state-method majority_vote`; the default is
`posterior_sum`. `--jump` controls the explicit PELT boundary grid.

All three Oystercatcher experiment entry points (`oystercatcher_ablation`,
`oystercatcher_application`, `oystercatcher_parameter_search`) now select the
main observation cadence first. Each retained block contains at least three
fixes. Two starting fixes per block provide direction history and are excluded
from every score. Excluded intervals are never joined into new movement steps.
HMM and hybrid fit one shared model across all retained blocks, respecting their
separate sequence boundaries. PELT clusters descriptors globally after detecting
boundaries within each block.

The default cadence is the median of the most populated tolerance group of
positive intervals, allowing 10% relative jitter plus one second. The exact
second mode is not used: for these data the main group is about ten minutes,
whereas the most frequent exact value is 16 seconds. Set the desired cadence
explicitly, for example:

```bash
.venv/bin/python -m benchmarks.oystercatcher_ablation --main-dt-seconds 600
```

`--sampling-rtol` and `--sampling-atol` configure the accepted band.
`selected_blocks.csv`, `scoring_cohort.csv` and the manifest document precisely
which observations enter the ablation. The old report under
`docs/benchmarks/oystercatcher_ablation/` describes the earlier mixed-rate run
and is retained as historical evidence; those numbers are not comparable to the
new cohort. Its original runner is archived as
`benchmarks/baselines/mixed_rate_ablation_runner.py.txt`.

# Blind selection of the number of states with AIC/BIC

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m benchmarks.state_count_selection
```

Fits K=1–6 independently with seeds 0/1/2 and 150 EM iterations, using the
existing dominant-cadence preprocessing and shared sequence-aware models.
Defaults: Gaussian acceleration/signed turn, Gaussian step/signed turn, and
zero-inflated gamma/von Mises Movement-HMM. `--config` (repeatable) also supports
scalar persistence, scalar turning velocity, and speed/turn. `--study` selects
studies; `--labels original` evaluates the original annotation vocabulary.
Bettong is excluded by default. Labels never determine the candidate range or
criterion minimum. Outputs include every candidate, convergence diagnostics,
per-study selected K, exact recovery rate, mean absolute count error, and
under/overestimation counts. Incomplete grids are flagged and excluded from
aggregate results. Output directories must be new to prevent overwriting runs.

The full study vocabulary is the primary reference; `cohort_reference_k` shows
which categories survive preprocessing. AIC/BIC describe latent model size,
which need not match biological annotation categories. Nonconverged finite
fits remain eligible and are explicitly flagged. These criteria apply to the
HMM likelihood; they do not select PELT/RBF boundaries, KMeans clusters or
rule-based states in this repository. See each generated `report.md` for limits.

# Preliminary plots of saved study results

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hmmcma-matplotlib \
  .venv/bin/python -m benchmarks.plot_study_interim
```

Reads existing `plots/hmm_studies/*/scores.csv` and
`plots/pelt_hybrid_studies/*/scores.csv`; fits no models. Produces PNG/PDF
parameter and per-state heatmaps, metric-specific and Macro-IoU winner
comparisons, fixed-configuration rankings, CSVs, a report, and `index.html`.
Native plots retain explicitly labelled smoke tests and label resolutions.
Direct comparisons exclude smoke tests and Bettong, match grouped state count,
and rescore saved raw predictions on the intersection of eligible known event
IDs within each study. Repeated effective configurations use the latest run,
not the highest score. Reported best scores are descriptive in-sample tuning.
