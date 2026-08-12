"""Compatibility imports for the former standalone segmentationcma package."""

from hmmcma.criteria import (
    CriteriaSegmentation,
    CriterionAnnotator,
    CriterionConfig,
    CriterionType,
    CsvAnnotationOptions,
    SegmentationRule,
    SegmentPreference,
    annotate_trajectory_csv,
)

__all__ = [
    "CriteriaSegmentation",
    "CriterionAnnotator",
    "CriterionConfig",
    "CriterionType",
    "CsvAnnotationOptions",
    "SegmentationRule",
    "SegmentPreference",
    "annotate_trajectory_csv",
]
