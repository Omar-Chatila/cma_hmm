# Criteria-based trajectory segmentation

The preferred interface now accepts a `movingpandas.TrajectoryCollection` and
returns the same `hmmcma.AnnotationResult` as HMM and BCPA:

```python
from hmmcma import CriterionAnnotator, CriterionConfig, SegmentationRule

annotator = CriterionAnnotator(
    [
        SegmentationRule(
            "resting",
            CriterionConfig.all_of(
                [
                    CriterionConfig.minimum_duration(3600),
                    CriterionConfig.disk(100),
                ]
            ),
        ),
        SegmentationRule("moving", CriterionConfig.speed(5)),
    ]
)
result = annotator.annotate(trajectory_collection)
```

The output point GeoDataFrame has the shared columns `state`, `cluster`,
`segment_id`, and `change_point`, plus the semantic `segment_name` column.

## Legacy CSV interface

The low-level API accepts a study path and enum-backed criterion objects, then
returns the path of an annotated CSV:

```python
from hmmcma import (
    CriterionConfig,
    CsvAnnotationOptions,
    SegmentationRule,
    SegmentPreference,
    annotate_trajectory_csv,
)

rules = [
    SegmentationRule(
        "resting",
        CriterionConfig.all_of(
            [
                CriterionConfig.minimum_duration(3600),
                CriterionConfig.disk(100),
            ]
        ),
    ),
    SegmentationRule(
        "moving",
        CriterionConfig.speed(5),
        SegmentPreference.SHORTEST,
    ),
]
output = annotate_trajectory_csv("boars_utm.csv", rules)
```

By default, output is written beside the study as
`<study_name>_segmented.csv`. Set `CsvAnnotationOptions::outputPath` to choose
another location.

The expected study fields are:

- trajectory ID: `id`, `individual_local_identifier`, or
  `individual-local-identifier` (auto-detected);
- `timestamp`: numeric seconds or `YYYY-MM-DD HH:MM:SS.sss`;
- `utm_x` and `utm_y`: projected coordinates in metres.

Every input column and the original row order are preserved. The wrapper adds
one `segmentation` column. A value such as `3:resting` means segment 3 matched
the rule labeled `resting`. Invalid rows remain present with an empty value.

## Criterion API

All public criteria use `CriterionType` internally and have convenient Python
factories:

```python
C = CriterionConfig

C.minimum_hops(2)
C.maximum_hops(20)
C.minimum_duration(3600)              # seconds
C.speed(5.0)                          # metres/second
C.speed_with_outliers(5.0, 1)
C.turning_angle(90)                   # degrees
C.turning_angle_with_outliers(90, 1)
C.heading(90)                         # degrees
C.heading_with_outliers(90, 1)
C.heading_with_outlier_fraction(90, 0.2)  # fraction of inclusive segment fixes; circular range
C.disk(250)                           # radius in metres

C.all_of([C.minimum_duration(3600), C.disk(250)])
C.any_of([C.speed(2.0), C.disk(100)])
C.negate(C.speed(10.0))
```

`CriterionConfig` contains only an enum, numeric fields, and child configs.
`SegmentationRule` and `CsvAnnotationOptions` are similarly data-only.
