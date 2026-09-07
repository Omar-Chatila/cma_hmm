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

features = [Feature.PERSISTENCE_VELOCITY, Feature.DISTANCE, Feature.TURN_ANGLE]

hmm = HMM(features=features, num_states=3)
bcpa = BCPA(features=features, penalty=10, num_clusters=3)
hybrid = BCPAHMM(features=features, penalty=10, num_states=3)

hmm_result = hmm.annotate(trajectory_collection)
bcpa_result = bcpa.annotate(trajectory_collection)
hybrid_result = hybrid.annotate(trajectory_collection)
```

All results contain `state`, `cluster`, `segment_id`, and `change_point`.
Data-driven results also contain their selected feature columns.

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
