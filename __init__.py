"""Data-driven and criteria-based trajectory segmentation tools."""

from .BCPA import BCPA, PELTClustering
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
from .hybrid_annotation import BCPAHMM, PELTHMM
from .plot import plot_segments, plot_states
from .preprocessing import ColumnConfig, Feature
from .state_annotation import HMM, HMMStateAnnotator
from .movement_hmm import GammaVonMisesHMM, MovementHMM

__all__ = [
    "AnnotationResult",
    "BCPA",
    "BCPAHMM",
    "PELTClustering",
    "PELTHMM",
    "BaseAnnotator",
    "CriteriaSegmentation",
    "CriterionAnnotator",
    "CriterionConfig",
    "CriterionType",
    "CsvAnnotationOptions",
    "ColumnConfig",
    "Feature",
    "HMM",
    "HMMStateAnnotator",
    "GammaVonMisesHMM",
    "MovementHMM",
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
