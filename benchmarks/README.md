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
