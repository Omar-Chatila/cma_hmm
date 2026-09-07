"""Data-driven and criteria-based trajectory segmentation tools."""

from .BCPA import BCPA
from .annotation import AnnotationResult, BaseAnnotator, compare_state_feature_summaries, state_feature_summary
from .criteria import (
    CriteriaSegmentation,
    CriterionAnnotator,
    CriterionConfig,
    CriterionType,
    CsvAnnotationOptions,
    SegmentationRule,
    SegmentPreference,
    annotate_trajectory_csv,
)
from .configuration import SegmentationBuilder, SegmentationConfig, SegmentationMethod
from .hybrid_annotation import BCPAHMM
from .plot import plot_segments, plot_states
from .preprocessing import Feature
from .state_annotation import HMM

__all__ = [
    "AnnotationResult",
    "BCPA",
    "BCPAHMM",
    "BaseAnnotator",
    "CriteriaSegmentation",
    "CriterionAnnotator",
    "CriterionConfig",
    "CriterionType",
    "CsvAnnotationOptions",
    "Feature",
    "HMM",
    "SegmentationRule",
    "SegmentationBuilder",
    "SegmentationConfig",
    "SegmentationMethod",
    "SegmentPreference",
    "annotate_trajectory_csv",
    "compare_state_feature_summaries",
    "plot_segments",
    "plot_states",
    "state_feature_summary",
]
