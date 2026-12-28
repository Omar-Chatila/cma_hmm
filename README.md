# hmmcma

Data-driven and criteria-based behavioural segmentation for
`movingpandas.TrajectoryCollection` objects.

Input collections are expected to expose their trajectory id through
MovingPandas and to contain projected coordinate columns `utm_x` and `utm_y`.
Timestamps are taken from the point index.

## Segmentation builder

Use one configuration shape when the method is selected by an experiment or
application setup:

```python
from hmmcma import SegmentationBuilder

hmm = SegmentationBuilder().hmm(states=3, features=("speed", "turn_angle")).build()
bcpa = SegmentationBuilder().bcpa(states=4, penalty=8, min_segment_size=3).build()
hybrid = SegmentationBuilder().bcpahmm(states=3, penalty=8).build()

result = hybrid.create().annotate(trajectory_collection)
```

The same builder accepts criteria rules:

```python
criteria = (
    SegmentationBuilder()
    .criteria(resting_rule, moving_rule, observation_variance=25)
    .build()
)
result = criteria.create().annotate(trajectory_collection)
```

```python
from hmmcma import BCPA, BCPAHMM, Feature, HMM, compare_state_feature_summaries

features = [Feature.PERSISTENCE_VELOCITY]

hmm = HMM(features=features, num_states=3)
bcpa = BCPA(features=features, penalty=10, num_clusters=3)
hybrid = BCPAHMM(features=features, penalty=10, num_states=3)

hmm_result = hmm.annotate(trajectory_collection)
bcpa_result = bcpa.annotate(trajectory_collection)
hybrid_result = hybrid.annotate(trajectory_collection)
```

All results contain `state`, `cluster`, `segment_id`, and `change_point`.
Data-driven results also contain their selected feature columns.

For gamma step lengths and circular von Mises turning angles, use
`MovementHMM(num_states=3).annotate(trajectory_collection)` or
`SegmentationBuilder().movement_hmm(states=3).build().create()`.
The model retains observed steps with undefined turns and supports an optional
zero-length point mass. Import it with `from hmmcma import MovementHMM`.
It uses projected distances in metres and signed turns in radians. Models are
fitted independently by sampling rate; the first fix in each block remains
unmodelled. Three states reproduce the segmentation configuration used by the
movement-reconstruction studies.

`BCPAHMM` fits the HMM normally, uses BCPA for temporal segment boundaries, and
assigns one HMM state to each BCPA segment. Segment state assignment uses
posterior probability sums by default; pass
`segment_state_method="majority_vote"` to use hard Viterbi states.

## Diagnostics

```python
metrics = hybrid.evaluate()
state_summary = hybrid.state_feature_summary(features=features)

comparison = compare_state_feature_summaries(
    {
        "hmm": hmm_result,
        "bcpa": bcpa_result,
        "hybrid": hybrid_result,
    },
    features=features,
)
```

`evaluate()` reports segment counts, segment lengths, state counts, transition
counts, change-point counts, and coverage. `state_feature_summary()` reports
`count`, `mean`, `median`, and `std` per selected feature and state.

```python
hybrid.plot("states.png")
```

## Criteria-based segmentation

The criteria engine from the former `segmentationcma` project is bundled into
this package and built from the same `pyproject.toml`. It accepts labelled
temporal and geometric rules but returns the same `AnnotationResult` as the
data-driven annotators:

```python
from hmmcma import CriterionAnnotator, CriterionConfig, SegmentationRule

resting = CriterionConfig.all_of(
    [
        CriterionConfig.minimum_duration(seconds=3600),
        CriterionConfig.disk(radius_metres=100),
    ]
)
criteria = CriterionAnnotator(
    [
        SegmentationRule("resting", resting),
        SegmentationRule("moving", CriterionConfig.speed(metres_per_second=5)),
    ]
)

criteria_result = criteria.annotate(trajectory_collection)
criteria.plot("criteria-states.png")
metrics = criteria.evaluate()
```

Criteria results add `segment_name`, which contains the rule label
(`resting`, `moving`, or `unclassified`). Numeric `state` values and
`metadata["state_names"]` make those labels compatible with the common plots
and metrics. Invalid rows and trajectories with fewer than three valid fixes
remain in the result with `state == -1`.

The old low-level `annotate_trajectory_csv` function and the
`segmentationcma` import path remain available for compatibility. See
[`docs/criteria-segmentation.md`](docs/criteria-segmentation.md) for all
criteria and CSV options.

## Legacy random-walks compatibility

`HMMStateAnnotator` and `hmmcma.preprocessing.ColumnConfig` remain available
for callers using GeoDataFrames with precomputed feature columns (including
`angular_diffusivity`). `annotate(gdf)` returns the historical four values:
annotated points, trajectory tuples, typical interval in minutes, and state
mapping metadata. Point states are zero-based; trajectory tuple states are
one-based. Rows excluded from fitting retain state `-1`.

```python
from hmmcma import HMMStateAnnotator
from hmmcma.preprocessing import ColumnConfig

columns = ColumnConfig(
    id_cols="individual_local_identifier",
    feature_cols=("speed", "angular_diffusivity"),
)
annotated, trajectories, interval, mapping = HMMStateAnnotator(
    columns=columns, num_states=2,
).annotate(gdf)
```

Install the fix from this checkout with `python -m pip install --upgrade .`.
After publishing it to the repository, existing environments can upgrade with
`python -m pip install --upgrade "hmmcma @ git+https://github.com/Omar-Chatila/cma_hmm"`.
The legacy tuple return format is retained; terrain and known redundant movement dimensions are rejected in both APIs.

## Sampling-aware movement features

The modern data-driven pipeline identifies intervals with approximately constant
sampling cadence before computing features. Defaults allow 10% relative jitter
plus one second (`sampling_rtol=0.1`, `sampling_atol=1.0`). The cadence is anchored
to the first interval of each block; sustained slower sampling is retained even
above five times the track median. Isolated long intervals still act as gaps.
Invalid fixes and duplicate timestamps are barriers. Features never span these
barriers; undefined features remain missing and unmodelled rows retain `state=-1`.

The default is time-normalized `persistence_velocity` in metres per second:
with clockwise-from-north heading change `theta`, it equals `speed*cos(theta)`.
`Feature.TURNING_VELOCITY` optionally adds the signed lateral component
`speed*sin(theta)`. The pair encodes speed and signed turning without adding
distance or an angle a second time. `Feature.ACCELERATION` optionally adds
backward change in speed per second (m/s²). Both additions are benchmarked
explicitly and are not assumed to improve classification. Another compact
alternative is `features=("speed", "turn_angle")`, with unsigned turn in radians.

`direction` is represented by `direction_sin`/`direction_cos` in models and
summaries. Both components preserve the unit-circle metric during feature
scaling. This is a Gaussian embedding, not a von-Mises emission model. Zero-step
headings are undefined; set `min_direction_distance` in metres to exclude
headings on steps below an accuracy-based threshold. No GPS accuracy is assumed
by default (`0.0` excludes only zero steps).

Terrain IDs are rejected. Known duplicate representations (`distance`+`speed`,
`angular_difference`+`turn_angle`, or the full velocity pair plus speed/angle)
are rejected with an explanation rather than silently overweighted.

HMM and hybrid fit separate models per sampling-rate group; the scaler is global.
State IDs are neutral ranks within each rate, not verified biological identities
across rates. Metadata retains each fitted model, cadence, selected seed,
convergence/stop information, scaler, and raw/ordered transition matrices.
`hmm_posterior_*` columns contain point posteriors in the ordered state basis.

`sequence_id` identifies a finite modelling sequence; `state_run_id` identifies
contiguous equal final labels and restarts at sequence barriers. HMM `segment_id`
now identifies state runs and `change_point` marks within-sequence state switches.
For PELT/hybrid, `segment_id` remains the detection segment, even when neighbouring
segments have the same state. The hybrid also preserves `raw_state`,
`raw_model_state`, `pelt_segment_id`, `aggregation_method` and segment posterior
shares. Both aggregation modes resolve ties by the smallest raw HMM index.
Posterior shares describe expected occupancy, not the probability of a constant
segment state. Empirical final-label transitions are stored separately from raw
HMM transition matrices.

`PELTClustering` and `PELTHMM` are descriptive aliases for `BCPA` and `BCPAHMM`;
`SegmentationBuilder().pelt_clustering(...)` and `.pelt_hmm(...)` expose the same
methods under explicit names. PELT uses RBF costs, explicit `jump=1`, per-sequence
scaling, and globally scaled mean/std/median segment descriptors without sums.
Penalty and minimum size still require validation for the intended dataset.

See the [reproducible Oystercatcher ablations](docs/benchmarks/oystercatcher_main_dt/report.md)
for per-change comparisons, coverage, both hybrid modes, and limitations.

The current Oystercatcher benchmark retains only the dominant observation
cadence. HMM and hybrid share one model across all retained blocks; the two
initial context fixes per block are excluded from every method's score.
`sampling_interval_seconds=<target>` fixes the accepted cadence band in the
modern annotators; `sampling_model_scope="shared"` fits one model across their
separate sequences. Sequence boundaries still prevent transitions across gaps.
The benchmark CLI accepts `--main-dt-seconds`, `--sampling-rtol` and
`--sampling-atol`. Its default chooses the median of the largest cadence group,
not the most frequent exact second. The earlier mixed-rate report is historical
and is not the comparison baseline for the new scores.
