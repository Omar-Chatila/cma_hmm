"""HMM behavioural annotation using the shared UTM preprocessing pipeline."""

from __future__ import annotations

from typing import Iterable
from time import perf_counter

import geopandas as gpd
import pandas as pd
import movingpandas as mpd
import numpy as np
from sklearn.preprocessing import StandardScaler

try:  # Support both package and repository-root imports.
    from .annotation import AnnotationResult, BaseAnnotator
    from .models import fit_gaussian_hmm, fit_sampling_models
    from .preprocessing import ColumnConfig, Feature, feature_matrix, normalise_features, model_feature_names
except ImportError:  # pragma: no cover - exercised by direct script usage
    from annotation import AnnotationResult, BaseAnnotator
    from models import fit_gaussian_hmm, fit_sampling_models
    from preprocessing import ColumnConfig, Feature, feature_matrix, normalise_features, model_feature_names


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
        sampling_rtol: float = 0.1,
        sampling_atol: float = 1.0,
        min_direction_distance: float = 0.0,
        sampling_interval_seconds: float | None = None,
        sampling_model_scope: str = "by_rate",
        split_by_sampling: bool = True,
    ):
        super().__init__(features=features, max_gap_factor=max_gap_factor,
                         sampling_rtol=sampling_rtol, sampling_atol=sampling_atol,
                         min_direction_distance=min_direction_distance,
                         sampling_interval_seconds=sampling_interval_seconds,
                         split_by_sampling=split_by_sampling)
        if num_states < 1:
            raise ValueError("num_states must be at least one.")
        self.num_states = num_states
        self.scale = scale
        self.n_iter = n_iter
        self.random_seeds = tuple(random_seeds)
        if sampling_model_scope not in {"shared", "by_rate"}:
            raise ValueError("sampling_model_scope must be 'shared' or 'by_rate'.")
        self.sampling_model_scope = sampling_model_scope

    def evaluation_segment_basis(self) -> str:
        return "state_run"

    def evaluation_metadata(self, annotation) -> dict:
        return {"configured_num_states": self.num_states}

    def observation_arrays(self, prepared):
        return [feature_matrix(sequence, self.features) for sequence in prepared.sequences]

    def fit_models(self, arrays, sequences):
        names = model_feature_names(self.features)
        ordering = names.index("speed") if "speed" in names else 0
        return fit_sampling_models(
            arrays, sequences, self.num_states, self.n_iter, self.random_seeds,
            self.scale, self.sampling_rtol, self.sampling_atol, ordering, feature_names=names,
            sampling_model_scope=self.sampling_model_scope)

    def annotate(self, trajectory_collection: mpd.TrajectoryCollection) -> AnnotationResult:
        started = perf_counter()
        print("[HMM] preprocessing starting", flush=True)
        prepared = self.prepare(trajectory_collection)
        print(f"[HMM] preprocessing finished: points={len(prepared.points)} "
              f"sequences={len(prepared.sequences)} elapsed={perf_counter() - started:.2f}s", flush=True)
        self.initialise_annotations(prepared)
        feature_list = normalise_features(self.features)
        arrays = self.observation_arrays(prepared)
        if not arrays:
            raise ValueError("No feature-complete trajectory sequences are available.")

        print("[HMM] model fitting starting", flush=True)
        fits, fit_metadata = self.fit_models(arrays, prepared.sequences)
        print("[HMM] model fitting finished; prediction and posteriors starting", flush=True)
        labels_by_row, raw_by_row, group_by_row = {}, {}, {}
        posterior_by_row = {}
        for i, sequence in enumerate(prepared.sequences):
            if i not in fits:
                continue
            if i == 0 or i % 100 == 0 or i == len(prepared.sequences) - 1:
                print(f"[HMM] predicting sequence={i + 1}/{len(prepared.sequences)} "
                      f"observations={len(sequence.row_ids)}", flush=True)
            model, values, mapping, group_id = fits[i]
            states = model.predict(values)
            posteriors = model.predict_proba(values)
            for row_id, state, posterior in zip(sequence.row_ids, states, posteriors):
                labels_by_row[int(row_id)] = mapping[int(state)]
                raw_by_row[int(row_id)] = int(state)
                group_by_row[int(row_id)] = group_id
                posterior_by_row[int(row_id)] = posterior[sorted(mapping, key=mapping.get)]
        print("[HMM] prediction finished; attaching labels and posteriors", flush=True)
        row_ids = prepared.points["_hmmcma_row_id"]
        labels = row_ids.map(labels_by_row).fillna(-1).astype(int)
        prepared.points["state"] = labels
        prepared.points["cluster"] = labels
        prepared.points["raw_state"] = labels
        prepared.points["raw_model_state"] = row_ids.map(raw_by_row).fillna(-1).astype(int)
        prepared.points["sampling_group_id"] = row_ids.map(group_by_row).fillna(-1).astype(int)
        for state in range(self.num_states):
            prepared.points[f"hmm_posterior_{state}"] = row_ids.map(
                {row: posterior[state] for row, posterior in posterior_by_row.items()})
        print("[HMM] building state runs", flush=True)
        self.add_state_runs(prepared)
        prepared.points["segment_id"] = prepared.points["state_run_id"]
        changes = {}
        for trajectory_id, group in prepared.points.groupby(prepared.id_col, sort=False):
            internal = ((group["state_run_id"] != group["state_run_id"].shift())
                        & (group["sequence_id"] == group["sequence_id"].shift())
                        & (group["state"] >= 0) & (group["state"].shift() >= 0))
            prepared.points.loc[group.index, "change_point"] = internal.to_numpy()
            changes[trajectory_id] = group.loc[internal, prepared.time_col].tolist()
        print("[HMM] rebuilding annotated trajectory collection", flush=True)
        result = AnnotationResult(
            trajectory_collection=prepared.to_trajectory_collection(), labels=labels.to_numpy(),
            change_points=changes,
            metadata={"features": tuple(f.value for f in feature_list),
                      "state_names": {s: f"state_{s}" for s in range(self.num_states)},
                      "preprocessing": prepared.metadata, **fit_metadata})
        print("[HMM] annotation built; evaluation starting", flush=True)
        result = self.finalise_result(result)
        print(f"[HMM] annotation and evaluation finished in {perf_counter() - started:.2f}s", flush=True)
        return result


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
        # Custom precomputed columns remain supported, but environmental IDs and
        # known duplicate movement dimensions obey the modern feature policy.
        known = [f for f in columns.feature_cols if getattr(f, "value", str(f)) in {v.value for v in Feature}]
        if known:
            normalise_features(known)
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
