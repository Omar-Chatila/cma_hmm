"""BCPA-smoothed HMM annotation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import movingpandas as mpd
import numpy as np

try:  # Support both package and repository-root imports.
    from .annotation import AnnotationResult, BaseAnnotator
    from .BCPA import BCPA
    from .models import fit_sampling_models
    from .preprocessing import Feature, PreparedSequence, feature_matrix, normalise_features, model_feature_names
except ImportError:  # pragma: no cover - exercised by direct script usage
    from annotation import AnnotationResult, BaseAnnotator
    from BCPA import BCPA
    from models import fit_sampling_models
    from preprocessing import Feature, PreparedSequence, feature_matrix, normalise_features, model_feature_names


@dataclass
class _HybridSegment:
    sequence: PreparedSequence
    sequence_index: int
    start: int
    end: int
    segment_id: int

    @property
    def row_ids(self) -> np.ndarray:
        return self.sequence.row_ids[self.start : self.end]


class BCPAHMM(BaseAnnotator):
    """Fit an HMM normally, then smooth its states over BCPA segments.

    BCPA supplies temporal episode boundaries.  The HMM supplies behavioural
    state semantics.  Each BCPA segment receives one final state: by default,
    the HMM state with the largest summed posterior probability across that
    segment.
    """

    def __init__(
        self,
        features: Iterable[Feature | str] | None = None,
        penalty: float = 5.0,
        min_segment_size: int = 3,
        num_states: int = 3,
        scale: bool = True,
        segment_state_method: str = "posterior_sum",
        max_gap_factor: float = 5.0,
        n_iter: int = 500,
        random_seeds=range(10),
        jump: int = 1,
        sampling_rtol: float = 0.1,
        sampling_atol: float = 1.0,
        min_direction_distance: float = 0.0,
        sampling_interval_seconds: float | None = None,
        sampling_model_scope: str = "by_rate",
    ):
        super().__init__(features=features, max_gap_factor=max_gap_factor,
                         sampling_rtol=sampling_rtol, sampling_atol=sampling_atol,
                         min_direction_distance=min_direction_distance,
                         sampling_interval_seconds=sampling_interval_seconds)
        if num_states < 1:
            raise ValueError("num_states must be at least one.")
        if penalty <= 0:
            raise ValueError("penalty must be positive.")
        if min_segment_size < 1:
            raise ValueError("min_segment_size must be at least one.")
        valid_methods = {"posterior_sum", "majority_vote"}
        if segment_state_method not in valid_methods:
            choices = ", ".join(sorted(valid_methods))
            raise ValueError(f"segment_state_method must be one of: {choices}")
        if not isinstance(jump, int) or jump < 1:
            raise ValueError("jump must be a positive integer.")
        self.jump = jump
        self.penalty = penalty
        self.min_segment_size = min_segment_size
        self.num_states = num_states
        self.scale = scale
        self.segment_state_method = segment_state_method
        self.n_iter = n_iter
        self.random_seeds = tuple(random_seeds)
        if sampling_model_scope not in {"shared", "by_rate"}:
            raise ValueError("sampling_model_scope must be 'shared' or 'by_rate'.")
        self.sampling_model_scope = sampling_model_scope

    def _bcpa(self) -> BCPA:
        return BCPA(
            features=self.features,
            penalty=self.penalty,
            num_clusters=self.num_states,
            min_segment_size=self.min_segment_size,
            max_gap_factor=self.max_gap_factor,
            jump=self.jump, sampling_rtol=self.sampling_rtol, sampling_atol=self.sampling_atol,
            min_direction_distance=self.min_direction_distance,
        )

    def evaluation_metadata(self, annotation) -> dict:
        return {
            "configured_num_states": self.num_states,
            "bcpa_penalty": self.penalty,
            "bcpa_min_segment_size": self.min_segment_size,
            "segment_state_method": self.segment_state_method,
            "pelt_jump": self.jump,
        }

    def _bcpa_segments(self, sequences: list[PreparedSequence], time_col: str) -> tuple[list[_HybridSegment], dict]:
        segmenter = self._bcpa()
        change_points: dict[object, list] = defaultdict(list)
        segments: list[_HybridSegment] = []
        next_segment_id = 0

        for sequence_index, sequence in enumerate(sequences):
            points = segmenter.change_points(sequence)
            for point in points:
                change_points[sequence.trajectory_id].append(sequence.frame.iloc[point][time_col])

            start = 0
            for end in [*points, len(sequence.frame)]:
                if end > start:
                    segments.append(
                        _HybridSegment(
                            sequence=sequence,
                            sequence_index=sequence_index,
                            start=start,
                            end=end,
                            segment_id=next_segment_id,
                        )
                    )
                    next_segment_id += 1
                start = end

        return segments, dict(change_points)

    def annotate(self, trajectory_collection: mpd.TrajectoryCollection) -> AnnotationResult:
        prepared = self.prepare(trajectory_collection)
        self.initialise_annotations(prepared)
        feature_list = normalise_features(self.features)

        arrays = [feature_matrix(sequence, feature_list) for sequence in prepared.sequences]
        if not arrays:
            raise ValueError("No feature-complete trajectory sequences are available.")
        segments, change_points = self._bcpa_segments(prepared.sequences, prepared.time_col)
        if not segments:
            raise ValueError("No BCPA segments with valid UTM observations are available.")

        names = model_feature_names(feature_list)
        ordering = names.index("speed") if "speed" in names else 0
        fits, fit_metadata = fit_sampling_models(
            arrays, prepared.sequences, self.num_states, self.n_iter, self.random_seeds,
            self.scale, self.sampling_rtol, self.sampling_atol, ordering, feature_names=names,
            sampling_model_scope=self.sampling_model_scope)
        point_states, point_posteriors = {}, {}
        raw_by_row, model_raw_by_row, group_by_row = {}, {}, {}
        posterior_by_row = {}
        for i, (model, values, mapping, group_id) in fits.items():
            point_states[i] = model.predict(values)
            point_posteriors[i] = model.predict_proba(values)
            order = sorted(mapping, key=mapping.get)
            for row_id, state, posterior in zip(prepared.sequences[i].row_ids,
                                                point_states[i], point_posteriors[i]):
                raw_by_row[int(row_id)] = mapping[int(state)]
                model_raw_by_row[int(row_id)] = int(state)
                group_by_row[int(row_id)] = group_id
                posterior_by_row[int(row_id)] = posterior[order]
        labels_by_row, segment_by_row, segment_states, segment_shares = {}, {}, {}, {}
        change_by_row = set()
        for segment in segments:
            i = segment.sequence_index
            if i not in fits:
                continue
            mapping = fits[i][2]
            posteriors = point_posteriors[i][segment.start:segment.end]
            segment_state = self._segment_state(point_states[i][segment.start:segment.end], posteriors)
            label = mapping[segment_state]
            segment_states[segment.segment_id] = label
            order = sorted(mapping, key=mapping.get)
            segment_shares[segment.segment_id] = posteriors.mean(axis=0)[order].tolist()
            for row_id in segment.row_ids:
                labels_by_row[int(row_id)] = label
                segment_by_row[int(row_id)] = segment.segment_id
            if segment.end < len(segment.sequence.frame):
                change_by_row.add(int(segment.sequence.row_ids[segment.end]))
        row_ids = prepared.points["_hmmcma_row_id"]
        labels = row_ids.map(labels_by_row).fillna(-1).astype(int)
        prepared.points["state"] = labels
        prepared.points["cluster"] = labels
        prepared.points["raw_state"] = row_ids.map(raw_by_row).fillna(-1).astype(int)
        prepared.points["raw_model_state"] = row_ids.map(model_raw_by_row).fillna(-1).astype(int)
        prepared.points["sampling_group_id"] = row_ids.map(group_by_row).fillna(-1).astype(int)
        prepared.points["segment_id"] = row_ids.map(segment_by_row).fillna(-1).astype(int)
        prepared.points["pelt_segment_id"] = prepared.points["segment_id"]
        prepared.points["aggregation_method"] = self.segment_state_method
        prepared.points["change_point"] = row_ids.isin(change_by_row)
        for state in range(self.num_states):
            prepared.points[f"hmm_posterior_{state}"] = row_ids.map(
                {row: posterior[state] for row, posterior in posterior_by_row.items()})
            prepared.points[f"segment_posterior_share_{state}"] = prepared.points["segment_id"].map(
                {segment: share[state] for segment, share in segment_shares.items()})
        self.add_state_runs(prepared)
        result = AnnotationResult(
            trajectory_collection=prepared.to_trajectory_collection(), labels=labels.to_numpy(),
            change_points=change_points,
            metadata={"features": tuple(f.value for f in feature_list),
                      "algorithm": "Hybrid PELT-HMM annotation", "bcpa_penalty": self.penalty,
                      "bcpa_min_segment_size": self.min_segment_size, "pelt_jump": self.jump,
                      "bcpa_num_segments": len(segments), "segment_state_method": self.segment_state_method,
                      "segment_states": segment_states, "segment_posterior_shares": segment_shares,
                      "tie_break": "smallest raw HMM state index",
                      "posterior_share_interpretation": "expected pointwise occupancy, not constant-segment probability",
                      "state_names": {s: f"state_{s}" for s in range(self.num_states)},
                      "preprocessing": prepared.metadata, **fit_metadata})
        return self.finalise_result(result)

    def _segment_state(self, states: np.ndarray, posteriors: np.ndarray) -> int:
        if self.segment_state_method == "majority_vote":
            counts = np.bincount(states.astype(int), minlength=self.num_states)
            return int(np.argmax(counts))
        posterior_sums = posteriors.sum(axis=0)
        return int(np.argmax(posterior_sums))



PELTHMM = BCPAHMM
