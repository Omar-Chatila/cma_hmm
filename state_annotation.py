"""HMM behavioural annotation using the shared UTM preprocessing pipeline."""

from __future__ import annotations

from typing import Iterable

import geopandas as gpd
import pandas as pd
import movingpandas as mpd
import numpy as np
from sklearn.preprocessing import StandardScaler

try:  # Support both package and repository-root imports.
    from .annotation import AnnotationResult, BaseAnnotator
    from .models import fit_gaussian_hmm
    from .preprocessing import ColumnConfig, Feature, feature_matrix, normalise_features
except ImportError:  # pragma: no cover - exercised by direct script usage
    from annotation import AnnotationResult, BaseAnnotator
    from models import fit_gaussian_hmm
    from preprocessing import ColumnConfig, Feature, feature_matrix, normalise_features


class HMM(BaseAnnotator):
    """Annotate trajectories with a Gaussian HMM.

    It receives a ``TrajectoryCollection`` and a list of :class:`Feature`
    values, runs the shared UTM feature calculation and gap splitting, and
    returns an :class:`annotation.AnnotationResult`.
    """

    def __init__(
        self,
        features: Iterable[Feature | str] | None = None,
        num_states: int = 3,
        scale: bool = True,
        max_gap_factor: float = 5.0,
        n_iter: int = 500,
        random_seeds=range(10),
    ):
        super().__init__(features=features, max_gap_factor=max_gap_factor)
        if num_states < 1:
            raise ValueError("num_states must be at least one.")
        self.num_states = num_states
        self.scale = scale
        self.n_iter = n_iter
        self.random_seeds = tuple(random_seeds)

    def evaluation_segment_basis(self) -> str:
        return "state_run"

    def evaluation_metadata(self, annotation) -> dict:
        return {"configured_num_states": self.num_states}

    def annotate(self, trajectory_collection: mpd.TrajectoryCollection) -> AnnotationResult:
        prepared = self.prepare(trajectory_collection)
        self.initialise_annotations(prepared)
        feature_list = normalise_features(self.features)
        arrays = [feature_matrix(sequence, feature_list) for sequence in prepared.sequences]
        if not arrays:
            raise ValueError("No sequences with at least two valid UTM observations are available.")

        scaler = StandardScaler().fit(np.vstack(arrays)) if self.scale else None
        model_arrays = [scaler.transform(array) for array in arrays] if scaler is not None else arrays
        model, fit_metadata = fit_gaussian_hmm(
            model_arrays,
            n_components=self.num_states,
            n_iter=self.n_iter,
            random_seeds=self.random_seeds,
        )

        # Stable ordering is especially helpful for interpretation.  If speed
        # was not selected, fall back to the first requested feature.
        ordering_index = feature_list.index(Feature.SPEED) if Feature.SPEED in feature_list else 0
        raw_stacked = np.vstack(model_arrays)
        raw_states = model.predict(raw_stacked, [len(array) for array in model_arrays])
        state_values = []
        for state in range(self.num_states):
            values = raw_stacked[raw_states == state, ordering_index]
            # A fitted HMM can leave a state unvisited on short data.  Keep its
            # label deterministic by sorting such states last.
            state_values.append(float(np.mean(values)) if len(values) else float("inf"))
        order = np.argsort(state_values)
        mapping = {int(old): int(new) for new, old in enumerate(order)}

        labels_by_row: dict[int, int] = {}
        segment_by_row: dict[int, int] = {}
        for segment_id, (sequence, values) in enumerate(zip(prepared.sequences, model_arrays)):
            states = model.predict(values)
            for row_id, state in zip(sequence.row_ids, states):
                labels_by_row[int(row_id)] = mapping[int(state)]
                segment_by_row[int(row_id)] = segment_id

        row_ids = prepared.points["_hmmcma_row_id"]
        labels = row_ids.map(labels_by_row).fillna(-1).astype(int)
        prepared.points["state"] = labels
        prepared.points["cluster"] = labels
        prepared.points["segment_id"] = row_ids.map(segment_by_row).fillna(-1).astype(int)
        # HMM has no change-point estimation, but the common column remains so
        # HMM and BCPA output can be consumed interchangeably.
        prepared.points["change_point"] = False

        state_names = {state: f"state_{state}" for state in range(self.num_states)}
        if Feature.SPEED in feature_list and self.num_states == 3:
            state_names = {0: "resting", 1: "foraging", 2: "traveling"}
        result = AnnotationResult(
            trajectory_collection=prepared.to_trajectory_collection(),
            labels=labels.to_numpy(),
            change_points={},
            metadata={
                "features": tuple(feature.value for feature in feature_list),
                "model_state_mapping": mapping,
                "state_values": state_values,
                "state_names": state_names,
                "scaler": scaler,
                **fit_metadata,
            },
        )
        return self.finalise_result(result)


class HMMStateAnnotator:
    """Backward-compatible HMM for GeoDataFrames with precomputed features.

    Returns ``(annotated, trajectories, interval_minutes, state_mapping)``.
    States are zero-based in the frame and one-based in trajectory tuples,
    matching the historical random-walks interface. Unmodelled rows get -1.
    Use :class:`HMM` for the TrajectoryCollection/AnnotationResult interface.
    """

    def __init__(self, columns: ColumnConfig, scale=True, num_states=3,
                 max_gap_factor=5.0, n_iter=500, random_seeds=range(10)):
        if num_states < 1:
            raise ValueError("num_states must be at least one.")
        if max_gap_factor <= 0:
            raise ValueError("max_gap_factor must be positive.")
        self.columns = columns
        self.scale = scale
        self.num_states = num_states
        self.max_gap_factor = max_gap_factor
        self.n_iter = n_iter
        self.random_seeds = tuple(random_seeds)

    def annotate(self, gdf: gpd.GeoDataFrame):
        columns = self.columns
        features = [f.value if isinstance(f, Feature) else f for f in columns.feature_cols]
        if not features:
            raise ValueError("At least one feature must be selected.")
        points = gdf.reset_index(drop=True).copy()
        if columns.time_col not in points:
            if not isinstance(gdf.index, pd.DatetimeIndex):
                raise ValueError(f"Missing timestamp column {columns.time_col!r} or DatetimeIndex.")
            points[columns.time_col] = gdf.index.to_numpy()
        required = [columns.id_col, columns.geom_col, *features]
        missing = [name for name in required if name not in points]
        if missing:
            raise ValueError(f"Missing input columns: {', '.join(missing)}")
        points[columns.time_col] = pd.to_datetime(points[columns.time_col])
        valid = points.dropna(subset=[columns.id_col, columns.time_col, columns.geom_col])
        sequences = []
        for _, group in valid.groupby(columns.id_col, sort=False):
            group = group.sort_values(columns.time_col, kind="stable")
            deltas = group[columns.time_col].diff().dt.total_seconds()
            positive = deltas[deltas > 0]
            threshold = positive.median() * self.max_gap_factor
            boundaries = [0, *np.flatnonzero((deltas > threshold).to_numpy()), len(group)]
            sequences.extend(group.iloc[a:b].copy() for a, b in zip(boundaries, boundaries[1:]) if b-a >= 2)
        arrays = [seq[features].fillna(0.0).to_numpy(dtype=float) for seq in sequences]
        if not arrays:
            raise ValueError("No valid trajectory sequences are available for HMM fitting.")
        if self.scale:
            scaler = StandardScaler().fit(np.vstack(arrays))
            arrays = [scaler.transform(array) for array in arrays]
        model, _ = fit_gaussian_hmm(arrays, n_components=self.num_states,
                                    n_iter=self.n_iter, random_seeds=self.random_seeds)
        stacked = np.vstack(arrays)
        raw_states = model.predict(stacked, [len(array) for array in arrays])
        ordering_index = features.index("speed") if "speed" in features else 0
        state_speeds = []
        for state in range(self.num_states):
            values = stacked[raw_states == state, ordering_index]
            state_speeds.append(float(values.mean()) if len(values) else float("inf"))
        order = np.argsort(state_speeds)
        mapping = {int(old): int(new) for new, old in enumerate(order)}
        labels = np.full(len(points), -1, dtype=int)
        trajectories = {}
        for seq, array in zip(sequences, arrays):
            states = np.array([mapping[int(state)] for state in model.predict(array)])
            labels[seq.index.to_numpy()] = states
            for (_, row), state in zip(seq.iterrows(), states):
                geom = row[columns.geom_col]
                trajectories.setdefault(row[columns.id_col], []).append(
                    (int(geom.x), int(geom.y), row[columns.time_col], int(state) + 1)
                )
        intervals = []
        for entries in trajectories.values():
            entries.sort(key=lambda entry: entry[2])
            minutes = [((b[2] - a[2]).total_seconds() + 0.5) // 60 for a, b in zip(entries, entries[1:])]
            if minutes:
                intervals.append(pd.Series(minutes).value_counts().index[0])
        interval = float(np.median(intervals)) if intervals else None
        points["state"] = labels
        annotated = gpd.GeoDataFrame(points, geometry=columns.geom_col, crs=gdf.crs).set_index(columns.time_col)
        state_names = {state: f"state_{state}" for state in range(self.num_states)}
        if self.num_states == 3:
            state_names = {0: "resting", 1: "foraging", 2: "traveling"}
        return annotated, trajectories, interval, {
            "model_state_mapping": mapping, "state_speeds": state_speeds,
            "order": order, "state_names": state_names,
        }
