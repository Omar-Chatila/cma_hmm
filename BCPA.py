"""Behavioural change point analysis on the shared trajectory pipeline."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import ruptures as rpt
from sklearn.cluster import KMeans

try:  # Support both package and repository-root imports.
    from .annotation import AnnotationResult, BaseAnnotator
    from .preprocessing import Feature, PreparedSequence, feature_matrix, normalise_features, model_feature_names, fit_feature_scaler
except ImportError:  # pragma: no cover - exercised by direct script usage
    from annotation import AnnotationResult, BaseAnnotator
    from preprocessing import Feature, PreparedSequence, feature_matrix, normalise_features, model_feature_names, fit_feature_scaler


def segment_features(values: np.ndarray, change_points: list[int]) -> list[tuple[int, int, np.ndarray]]:
    """Summarise each BCPA segment for downstream clustering."""
    summaries: list[tuple[int, int, np.ndarray]] = []
    start = 0
    for end in [*change_points, len(values)]:
        segment = values[start:end]
        if len(segment):
            summary = np.concatenate(
                (np.mean(segment, axis=0), np.std(segment, axis=0), np.median(segment, axis=0))
            )
            summaries.append((start, end, summary))
        start = end
    return summaries


class BCPA(BaseAnnotator):
    """Detect change points and cluster resulting behavioural segments.

    It accepts the same ``TrajectoryCollection`` and ``features`` arguments as
    :class:`state_annotation.HMM`, and returns the same
    :class:`annotation.AnnotationResult` type.
    """

    def __init__(
        self,
        features: Iterable[Feature | str] | None = None,
        penalty: float = 5.0,
        num_clusters: int = 3,
        min_segment_size: int = 3,
        max_gap_factor: float = 5.0,
        random_state: int | None = 0,
        jump: int = 1,
        sampling_rtol: float = 0.1,
        sampling_atol: float = 1.0,
        min_direction_distance: float = 0.0,
        sampling_interval_seconds: float | None = None,
        split_by_sampling: bool = True,
    ):
        super().__init__(features=features, max_gap_factor=max_gap_factor,
                         sampling_rtol=sampling_rtol, sampling_atol=sampling_atol,
                         min_direction_distance=min_direction_distance,
                         sampling_interval_seconds=sampling_interval_seconds,
                         split_by_sampling=split_by_sampling)
        if penalty <= 0:
            raise ValueError("penalty must be positive.")
        if num_clusters < 1 or min_segment_size < 1:
            raise ValueError("num_clusters and min_segment_size must be at least one.")
        self.penalty = penalty
        self.num_clusters = num_clusters
        self.min_segment_size = min_segment_size
        self.random_state = random_state
        if not isinstance(jump, int) or jump < 1:
            raise ValueError("jump must be a positive integer.")
        self.jump = jump

    def change_points(self, sequence: PreparedSequence) -> list[int]:
        values = feature_matrix(sequence, self.features)
        # PELT cannot form an internal segment at this size.  It is still a
        # valid single behavioural segment and will be clustered below.
        if len(values) < self.min_segment_size * 2:
            return []
        scaled = fit_feature_scaler(values, model_feature_names(self.features)).transform(values)
        breakpoints = rpt.Pelt(model="rbf", min_size=self.min_segment_size, jump=self.jump).fit(scaled).predict(pen=self.penalty)
        return [int(point) for point in breakpoints[:-1] if 0 < point < len(values)]

    def evaluation_metadata(self, annotation) -> dict:
        return {
            "configured_num_clusters": self.num_clusters,
            "bcpa_penalty": self.penalty,
            "bcpa_min_segment_size": self.min_segment_size,
            "pelt_jump": self.jump,
        }

    def annotate(self, trajectory_collection) -> AnnotationResult:
        prepared = self.prepare(trajectory_collection)
        self.initialise_annotations(prepared)
        feature_list = normalise_features(self.features)

        all_segments: list[tuple[PreparedSequence, int, int, int, np.ndarray]] = []
        change_points: dict[object, list] = defaultdict(list)
        next_segment_id = 0
        for sequence_index, sequence in enumerate(prepared.sequences):
            values = feature_matrix(sequence, feature_list)
            points = self.change_points(sequence)
            for point in points:
                change_points[sequence.trajectory_id].append(sequence.frame.iloc[point][prepared.time_col])
            for start, end, summary in segment_features(values, points):
                all_segments.append((sequence, sequence_index, start, end, summary))
                next_segment_id += 1

        labels_by_row: dict[int, int] = {}
        segment_by_row: dict[int, int] = {}
        change_by_row: set[int] = set()
        if all_segments:
            summaries = np.vstack([segment[4] for segment in all_segments])
            n_clusters = min(self.num_clusters, len(all_segments))
            # KMeans behaves sensibly for a single segment and avoids a GMM
            # covariance failure in that common edge case.
            descriptor_names = [f"{stat}:{name}" for stat in ("mean", "std", "median")
                                for name in model_feature_names(feature_list)]
            descriptor_scaler = fit_feature_scaler(summaries, descriptor_names)
            cluster_labels = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10).fit_predict(
                descriptor_scaler.transform(summaries)
            )
            for segment_id, ((sequence, _, start, end, _), label) in enumerate(zip(all_segments, cluster_labels)):
                row_ids = sequence.row_ids[start:end]
                for row_id in row_ids:
                    labels_by_row[int(row_id)] = int(label)
                    segment_by_row[int(row_id)] = segment_id
                if end < len(sequence.frame):
                    change_by_row.add(int(sequence.row_ids[end]))
        else:
            cluster_labels = np.array([], dtype=int)

        row_ids = prepared.points["_hmmcma_row_id"]
        labels = row_ids.map(labels_by_row).fillna(-1).astype(int)
        prepared.points["cluster"] = labels
        prepared.points["state"] = labels
        prepared.points["segment_id"] = row_ids.map(segment_by_row).fillna(-1).astype(int)
        prepared.points["change_point"] = row_ids.isin(change_by_row)

        self.add_state_runs(prepared)
        result = AnnotationResult(
            trajectory_collection=prepared.to_trajectory_collection(),
            labels=labels.to_numpy(),
            change_points=dict(change_points),
            metadata={
                "features": tuple(feature.value for feature in feature_list),
                "algorithm": "PELT/RBF with segment clustering",
                "pelt_jump": self.jump,
                "segment_statistics": ("mean", "std", "median"),
                "preprocessing": prepared.metadata,
                "scaling": "per-sequence PELT; global segment-descriptor clustering",
                "num_clusters": int(len(np.unique(cluster_labels))) if len(cluster_labels) else 0,
            },
        )
        return self.finalise_result(result)


# Descriptive name; BCPA remains a compatibility alias for existing callers.
PELTClustering = BCPA
