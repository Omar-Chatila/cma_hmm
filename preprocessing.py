"""Shared trajectory preparation for behavioural annotation methods.

Annotators operate on :class:`movingpandas.TrajectoryCollection` objects. The
trajectory collection supplies trajectory ids and timestamps; movement features
are calculated from canonical projected coordinate columns ``utm_x`` and
``utm_y``. The original geometry is retained in the returned collection.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd


PROJECTED_X_COL = "utm_x"
PROJECTED_Y_COL = "utm_y"
INTERNAL_TIME_COL = "_hmmcma_time"


class Feature(str, Enum):
    """Movement features available to the annotators."""

    DISTANCE = "distance"
    SPEED = "speed"
    DIRECTION = "direction"
    ANGULAR_DIFFERENCE = "angular_difference"
    TURN_ANGLE = "turn_angle"
    SIGNED_TURN_ANGLE = "signed_turn_angle"
    PERSISTENCE_VELOCITY = "persistence_velocity"
    TURNING_VELOCITY = "turning_velocity"
    ACCELERATION = "acceleration"
    TERRAIN = "terrain"  # Retained only to give old callers an explicit error.


# Compact movement baseline. Additional dimensions are explicit ablations,
# rather than assumed improvements over persistence alone.
DEFAULT_FEATURES = (Feature.PERSISTENCE_VELOCITY,)


@dataclass
class ColumnConfig:
    """Column names for the legacy GeoDataFrame HMM interface.

    Feature columns are precomputed by the caller, including custom features
    such as ``angular_diffusivity``. The modern ``HMM`` API uses ``Feature``.
    """

    id_cols: str = "individual-local-identifier"
    time_col: str = "timestamp"
    geom_col: str = "geometry"
    provided_dir_col: str = "direction"
    feature_cols: Sequence[Feature | str] = DEFAULT_FEATURES

    @property
    def id_col(self) -> str:
        return self.id_cols


@dataclass
class PreparedSequence:
    """One contiguous, feature-complete portion of an individual's track."""

    trajectory_id: object
    frame: pd.DataFrame
    sampling_interval_seconds: float | None = None
    sampling_block_id: int = -1

    @property
    def row_ids(self) -> np.ndarray:
        return self.frame["_hmmcma_row_id"].to_numpy()


@dataclass
class PreparedTrajectories:
    """Common input and output carrier for annotation methods."""

    points: gpd.GeoDataFrame
    sequences: list[PreparedSequence]
    id_col: str
    time_col: str
    index_name: str | None
    geometry_col: str
    crs: object
    metadata: dict | None = None

    def to_trajectory_collection(self) -> mpd.TrajectoryCollection:
        """Build an annotated collection without exposing implementation keys."""
        output = self.points.drop(columns=[c for c in self.points if c.startswith("_hmmcma_") and c != self.time_col], errors="ignore").copy()
        output = gpd.GeoDataFrame(output, geometry=self.geometry_col, crs=self.crs)
        output = output.set_index(self.time_col)
        output.index.name = self.index_name
        return mpd.TrajectoryCollection(output, traj_id_col=self.id_col)


def normalise_features(features: Iterable[Feature | str] | Feature | str | None) -> tuple[Feature, ...]:
    """Validate feature input while accepting enum members and their strings."""
    if features is None:
        return DEFAULT_FEATURES
    if isinstance(features, (Feature, str)):
        features = (features,)

    result = []
    for feature in features:
        try:
            value = feature if isinstance(feature, Feature) else Feature(feature)
        except ValueError as exc:
            valid = ", ".join(item.value for item in Feature)
            raise ValueError(f"Unknown feature {feature!r}. Choose from: {valid}") from exc
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("At least one feature must be selected.")
    if Feature.TERRAIN in result:
        raise ValueError("Terrain class IDs are not movement features; remove 'terrain'.")
    for pair in ((Feature.DISTANCE, Feature.SPEED),
                 (Feature.ANGULAR_DIFFERENCE, Feature.TURN_ANGLE),
                 (Feature.SIGNED_TURN_ANGLE, Feature.TURN_ANGLE),
                 (Feature.SIGNED_TURN_ANGLE, Feature.ANGULAR_DIFFERENCE)):
        if set(pair).issubset(result):
            raise ValueError(f"Redundant features: choose one of {pair[0].value} and {pair[1].value}.")
    if Feature.PERSISTENCE_VELOCITY in result and set(result).intersection(
            {Feature.SPEED, Feature.DISTANCE}) and set(result).intersection(
            {Feature.TURN_ANGLE, Feature.ANGULAR_DIFFERENCE, Feature.SIGNED_TURN_ANGLE}):
        raise ValueError("Redundant features: persistence is already derived from speed and turn angle.")
    if {Feature.PERSISTENCE_VELOCITY, Feature.TURNING_VELOCITY}.issubset(result):
        if set(result).intersection({Feature.DISTANCE, Feature.SPEED, Feature.TURN_ANGLE,
                                     Feature.ANGULAR_DIFFERENCE, Feature.SIGNED_TURN_ANGLE}):
            raise ValueError("Persistence/turning velocity already encode speed and turning; choose one representation.")
    return tuple(result)


def _resolve_trajectory_id(trajectory_collection: mpd.TrajectoryCollection, points: gpd.GeoDataFrame) -> str:
    id_col = trajectory_collection.get_traj_id_col()
    if not id_col or id_col not in points.columns:
        raise ValueError("The trajectory collection must expose a trajectory id column.")
    return id_col


def fit_feature_scaler(values: np.ndarray, feature_names: Sequence[str]):
    """Standardise linear dimensions while preserving the unit-circle metric."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(values)
    for index, name in enumerate(feature_names):
        if name.split(":")[-1] in {"direction_sin", "direction_cos"}:
            scaler.mean_[index] = 0.0
            scaler.scale_[index] = 1.0
    return scaler


def model_feature_names(features=None) -> tuple[str, ...]:
    """Absolute headings use a unit-circle embedding, never linear degrees."""
    return tuple(name for feature in normalise_features(features)
                 for name in (("direction_sin", "direction_cos")
                              if feature is Feature.DIRECTION else (feature.value,)))


def _movement_features(frame: pd.DataFrame, time_col: str, min_direction_distance: float) -> pd.DataFrame:
    """Backward-looking steps. First steps and undefined directions remain NaN.

    Heading is clockwise from north. Signed turn is current minus previous
    heading in [-pi, pi); persistence = speed*cos(turn), lateral/turning
    velocity = speed*sin(turn). Both velocities have units m/s.
    """
    frame = frame.copy()
    blocks = frame["sampling_block_id"]
    grouped = frame.groupby(blocks, sort=False)
    first = blocks.ne(blocks.shift()).to_numpy()
    dx = grouped["_hmmcma_x"].diff().to_numpy(float)
    dy = grouped["_hmmcma_y"].diff().to_numpy(float)
    dt = grouped[time_col].diff().dt.total_seconds().to_numpy(float)
    distance = np.hypot(dx, dy)
    speed = distance / dt
    direction = np.arctan2(dx, dy)
    direction[~(distance > min_direction_distance)] = np.nan
    previous = np.roll(direction, 1)
    previous[first] = np.nan
    turn = (direction - previous + np.pi) % (2 * np.pi) - np.pi
    frame["distance"] = distance
    frame["speed"] = speed
    frame["direction"] = np.rad2deg(direction) % 360
    frame["direction_sin"] = np.sin(direction)
    frame["direction_cos"] = np.cos(direction)
    # Both unsigned aliases express the same quantity, in radians/degrees.
    frame["turn_angle"] = np.abs(turn)
    frame["signed_turn_angle"] = turn
    frame["angular_difference"] = np.rad2deg(np.abs(turn))
    frame["persistence_velocity"] = speed * np.cos(turn)
    frame["turning_velocity"] = speed * np.sin(turn)
    # A stationary current step projects to zero if a previous direction exists.
    stationary = (distance == 0) & np.isfinite(previous)
    frame.loc[stationary, ["persistence_velocity", "turning_velocity"]] = 0.0
    frame["acceleration"] = pd.Series(speed, index=frame.index).groupby(blocks, sort=False).diff() / dt
    return frame


def _sampling_blocks(frame, time_col, max_gap_factor, sampling_rtol, sampling_atol, sampling_interval_seconds=None):
    """Partition intervals around an anchored cadence, allowing clock jitter.

    Each block includes its preceding fix as a feature anchor only. No step,
    direction or acceleration is borrowed from a preceding sampling block.
    Anchoring the tolerance prevents gradual drift from joining unlike rates.
    Single-interval blocks are retained; no interpolation is performed.
    """
    if len(frame) < 2:
        return
    dt = frame[time_col].diff().dt.total_seconds().to_numpy(float)
    positive = dt[dt > 0]
    if not len(positive):
        return
    if sampling_interval_seconds is not None:
        matching = np.isfinite(dt) & (dt > 0) & (
            np.abs(dt - sampling_interval_seconds) <= sampling_atol + sampling_rtol * sampling_interval_seconds)
        positions = np.flatnonzero(matching)
        for run in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
            if len(run):
                yield frame.iloc[run[0] - 1:run[-1] + 1].copy()
        return
    gap_limit = np.median(positive) * max_gap_factor
    isolated_gap = np.zeros(len(dt), dtype=bool)
    for i in range(1, len(dt)):
        neighbours = [dt[j] for j in (i - 1, i + 1) if 1 <= j < len(dt)]
        supported = any(abs(dt[i] - other) <= sampling_atol + sampling_rtol * dt[i]
                        for other in neighbours)
        isolated_gap[i] = dt[i] > gap_limit and not supported
    start, cadence = None, None
    for i in range(1, len(frame)):
        interval = dt[i]
        if not np.isfinite(interval) or interval <= 0 or isolated_gap[i]:
            if start is not None:
                yield frame.iloc[start - 1:i].copy()
            start, cadence = None, None
            continue
        if start is None:
            start, cadence = i, interval
        elif abs(interval - cadence) > sampling_atol + sampling_rtol * cadence:
            yield frame.iloc[start - 1:i].copy()
            start, cadence = i, interval
    if start is not None:
        yield frame.iloc[start - 1:].copy()


def prepare_trajectory_collection(
    trajectory_collection: mpd.TrajectoryCollection,
    features: Iterable[Feature | str] | Feature | str | None = None,
    max_gap_factor: float = 5.0,
    sampling_rtol: float = 0.1,
    sampling_atol: float = 1.0,
    min_direction_distance: float = 0.0,
    sampling_interval_seconds: float | None = None,
    split_by_sampling: bool = True,
) -> PreparedTrajectories:
    """Prepare cadence-homogeneous, contiguous, finite movement sequences.

    With split_by_sampling=False, keep each valid trajectory run intact, including
    irregular intervals and long gaps; actual elapsed seconds define velocities.
    Invalid fixes are barriers, never dropped before calculating movement.
    max_gap_factor remains an additional gap guard; rate changes below that
    factor also split. Tolerances are relative and seconds, respectively.
    """
    for name, value in (("max_gap_factor", max_gap_factor), ("sampling_rtol", sampling_rtol),
                        ("sampling_atol", sampling_atol), ("min_direction_distance", min_direction_distance)):
        if not np.isfinite(value) or value < 0 or (name == "max_gap_factor" and value == 0):
            raise ValueError(f"{name} must be finite and {'positive' if name == 'max_gap_factor' else 'non-negative'}.")
    if sampling_interval_seconds is not None and (not np.isfinite(sampling_interval_seconds) or sampling_interval_seconds <= 0):
        raise ValueError("sampling_interval_seconds must be finite and positive.")
    if not isinstance(split_by_sampling, bool):
        raise ValueError("split_by_sampling must be boolean.")
    if not split_by_sampling and sampling_interval_seconds is not None:
        raise ValueError("An explicit sampling interval requires split_by_sampling=True.")
    features = normalise_features(features)
    names = model_feature_names(features)
    print("[hmmcma] preprocessing: collecting fixes", flush=True)
    source = trajectory_collection.to_point_gdf().copy()
    id_col = _resolve_trajectory_id(trajectory_collection, source)
    geometry_col = source.geometry.name
    points = source.reset_index(drop=True).copy()
    points[INTERNAL_TIME_COL] = pd.to_datetime(source.index.to_numpy())
    points["_hmmcma_row_id"] = np.arange(len(points), dtype=int)
    for column in (PROJECTED_X_COL, PROJECTED_Y_COL):
        if column not in points:
            raise ValueError(f"Required projected coordinate column {column!r} is missing.")
    points["_hmmcma_x"] = pd.to_numeric(points[PROJECTED_X_COL], errors="coerce")
    points["_hmmcma_y"] = pd.to_numeric(points[PROJECTED_Y_COL], errors="coerce")
    calculated_names = [f.value for f in Feature if f is not Feature.TERRAIN] + ["direction_sin", "direction_cos"]
    for name in calculated_names:
        points[name] = np.nan
    points["sampling_block_id"] = -1
    points["sampling_interval_seconds"] = np.nan
    points["sequence_id"] = -1
    sequences, block_records, blocks = [], [], []
    next_block = 0
    print(f"[hmmcma] preprocessing: splitting {len(points)} fixes into sampling blocks", flush=True)
    for trajectory_id, group in points.groupby(id_col, sort=False):
        # MovingPandas orders fixes already. Keep invalid fixes in place as barriers.
        usable = (np.isfinite(group[["_hmmcma_x", "_hmmcma_y"]]).all(axis=1)
                  & group[INTERNAL_TIME_COL].notna()
                  & ~group[INTERNAL_TIME_COL].duplicated(keep=False))
        run_id = (~usable).cumsum()
        for _, run in group.loc[usable].groupby(run_id[usable], sort=False):
            candidates = (_sampling_blocks(run, INTERNAL_TIME_COL, max_gap_factor, sampling_rtol, sampling_atol,
                                           sampling_interval_seconds) if split_by_sampling else [run.copy()])
            for block in candidates:
                if len(block) < 2:
                    continue
                cadence = float(block[INTERNAL_TIME_COL].diff().dt.total_seconds().median())
                block["sampling_block_id"] = next_block
                block["sampling_interval_seconds"] = cadence
                blocks.append(block)
                block_records.append({"sampling_block_id": next_block, "trajectory_id": str(trajectory_id),
                                      "interval_seconds": cadence, "num_steps": len(block) - 1})
                next_block += 1
    print(f"[hmmcma] preprocessing: {len(blocks)} sampling blocks; movement features starting", flush=True)
    if blocks:
        # Batch derivatives avoid thousands of per-block DataFrame operations.
        # Repeated anchor rows have distinct block identities and are discarded
        # before attaching features to original rows.
        values = _movement_features(pd.concat(blocks, ignore_index=True), INTERNAL_TIME_COL,
                                    min_direction_distance)
        observations = values.loc[values["sampling_block_id"].eq(values["sampling_block_id"].shift())].copy()
        row_ids = observations["_hmmcma_row_id"].to_numpy(int)
        attached = [*calculated_names, "sampling_block_id", "sampling_interval_seconds"]
        points.loc[row_ids, attached] = observations[attached].to_numpy()
        finite = np.isfinite(observations[list(names)].to_numpy(float)).all(axis=1)
        new_block = observations["sampling_block_id"].ne(observations["sampling_block_id"].shift()).to_numpy()
        finite_runs = np.cumsum(~finite | new_block)
        for _, selected in observations.loc[finite].groupby(finite_runs[finite], sort=False):
            sequence_id = len(sequences)
            points.loc[selected["_hmmcma_row_id"].to_numpy(int), "sequence_id"] = sequence_id
            sequences.append(PreparedSequence(
                selected[id_col].iloc[0], selected.copy(),
                float(selected["sampling_interval_seconds"].iloc[0]),
                int(selected["sampling_block_id"].iloc[0])))
    print(f"[hmmcma] preprocessing: movement features finished; {len(sequences)} sequences", flush=True)
    return PreparedTrajectories(
        points=gpd.GeoDataFrame(points, geometry=geometry_col, crs=source.crs),
        sequences=sequences, id_col=id_col, time_col=INTERNAL_TIME_COL,
        index_name=source.index.name, geometry_col=geometry_col, crs=source.crs,
        metadata={"sampling_strategy": ("unfiltered" if not split_by_sampling else
                                        "target_rate" if sampling_interval_seconds is not None else "constant_rate"),
                  "target_sampling_interval_seconds": sampling_interval_seconds, "sampling_rtol": sampling_rtol,
                  "sampling_atol_seconds": sampling_atol, "max_gap_factor": max_gap_factor,
                  "min_direction_distance_metres": min_direction_distance,
                  "sampling_blocks": block_records, "model_features": names,
                  "feature_units": {"speed": "m/s", "persistence_velocity": "m/s",
                                    "turning_velocity": "m/s", "acceleration": "m/s^2",
                                    "distance": "metres", "signed_turn_angle": "radians",
                                    "turn_angle": "radians", "direction": "degrees"}},
    )


def feature_matrix(sequence: PreparedSequence, features=None) -> np.ndarray:
    """Return only finite modelling observations; never impute missing movement."""
    matrix = sequence.frame[list(model_feature_names(features))].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Prepared sequence contains non-finite movement features.")
    return matrix
