"""Criteria-based trajectory segmentation using the bundled C++ engine."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd

try:  # Support both package and repository-root imports.
    from ._segmentation_core import (
        CriterionConfig,
        CriterionType,
        CsvAnnotationOptions,
        SegmentationRule,
        SegmentPreference,
        annotate_trajectory_csv,
    )
    from .annotation import AnnotationResult, BaseAnnotator
except ImportError:  # pragma: no cover - direct repository-root usage
    try:
        from _segmentation_core import (  # type: ignore[no-redef]
            CriterionConfig,
            CriterionType,
            CsvAnnotationOptions,
            SegmentationRule,
            SegmentPreference,
            annotate_trajectory_csv,
        )
    except ModuleNotFoundError:
        from hmmcma._segmentation_core import (  # type: ignore[no-redef]
            CriterionConfig,
            CriterionType,
            CsvAnnotationOptions,
            SegmentationRule,
            SegmentPreference,
            annotate_trajectory_csv,
        )
    from annotation import AnnotationResult, BaseAnnotator


SEGMENT_NAME_COLUMN = "segment_name"
_ROW_ID = "_hmmcma_row_id"
_TRAJECTORY_ID = "_hmmcma_trajectory_id"
_TIMESTAMP = "_hmmcma_timestamp"
_X = "_hmmcma_x"
_Y = "_hmmcma_y"
_RAW_SEGMENT = "_hmmcma_segmentation"


class CriterionAnnotator(BaseAnnotator):
    """Apply labelled geometric/temporal criteria to a trajectory collection.

    The compiled criteria engine assigns every valid point a segment and one
    semantic rule label. Its output is adapted to the common
    :class:`AnnotationResult` used by HMM, BCPA, and BCPAHMM.
    """

    def __init__(
        self,
        rules: Iterable[SegmentationRule],
        observation_variance: float = 25.0,
        x_col: str = "utm_x",
        y_col: str = "utm_y",
    ):
        super().__init__(features=None)
        self.rules = tuple(rules)
        if not self.rules:
            raise ValueError("At least one segmentation rule is required.")
        labels = [rule.label for rule in self.rules]
        if len(set(labels)) != len(labels):
            raise ValueError("Segmentation rule labels must be unique.")
        if "unclassified" in labels:
            raise ValueError("'unclassified' is reserved for points that match no rule.")
        if not np.isfinite(observation_variance) or observation_variance < 0:
            raise ValueError("observation_variance must be finite and non-negative.")
        if not x_col or not y_col:
            raise ValueError("x_col and y_col cannot be empty.")
        self.observation_variance = float(observation_variance)
        self.x_col = x_col
        self.y_col = y_col

    def evaluation_metadata(self, annotation) -> dict:
        return {
            "configured_num_rules": len(self.rules),
            "observation_variance": self.observation_variance,
            "rule_labels": tuple(rule.label for rule in self.rules),
        }

    def annotate(self, trajectory_collection: mpd.TrajectoryCollection) -> AnnotationResult:
        source = trajectory_collection.to_point_gdf().copy()
        id_col = trajectory_collection.get_traj_id_col()
        if not id_col or id_col not in source.columns:
            raise ValueError("The trajectory collection must expose a trajectory id column.")
        missing = [column for column in (self.x_col, self.y_col) if column not in source.columns]
        if missing:
            raise ValueError(f"Required coordinate columns are missing: {', '.join(missing)}")

        index_name = source.index.name
        geometry_col = source.geometry.name
        points = source.reset_index(drop=True).copy()
        points[_ROW_ID] = np.arange(len(points), dtype=int)
        timestamps = pd.DatetimeIndex(source.index)
        engine_timestamps = pd.to_datetime(source.index.to_numpy(), errors="coerce", utc=True)

        engine_input = pd.DataFrame(
            {
                _ROW_ID: points[_ROW_ID],
                _TRAJECTORY_ID: points[id_col],
                _TIMESTAMP: self._epoch_seconds(engine_timestamps),
                _X: pd.to_numeric(points[self.x_col], errors="coerce"),
                _Y: pd.to_numeric(points[self.y_col], errors="coerce"),
            }
        )
        raw_annotations = self._run_engine(engine_input)
        annotations = raw_annotations.set_index(_ROW_ID)[_RAW_SEGMENT]
        parsed = points[_ROW_ID].map(annotations).map(self._parse_annotation)

        points["segment_id"] = parsed.map(lambda value: value[0]).astype(int)
        points[SEGMENT_NAME_COLUMN] = parsed.map(lambda value: value[1]).astype("string")
        state_by_name = {"unclassified": 0}
        state_by_name.update({rule.label: index for index, rule in enumerate(self.rules, start=1)})
        points["state"] = points[SEGMENT_NAME_COLUMN].map(state_by_name).fillna(-1).astype(int)
        points["cluster"] = points["state"]

        change_points, change_rows = self._change_points(points, id_col, timestamps)
        points["change_point"] = points[_ROW_ID].isin(change_rows)
        labels = points["state"].to_numpy()

        output = points.drop(columns=[_ROW_ID], errors="ignore")
        output = gpd.GeoDataFrame(output, geometry=geometry_col, crs=source.crs)
        output.index = source.index.copy()
        output.index.name = index_name
        collection = mpd.TrajectoryCollection(output, traj_id_col=id_col)
        state_names = {0: "unclassified"}
        state_names.update({index: rule.label for index, rule in enumerate(self.rules, start=1)})
        result = AnnotationResult(
            trajectory_collection=collection,
            labels=labels,
            change_points=dict(change_points),
            metadata={
                "method": "criteria",
                "state_names": state_names,
                "rule_labels": tuple(rule.label for rule in self.rules),
                "observation_variance": self.observation_variance,
                "x_col": self.x_col,
                "y_col": self.y_col,
            },
        )
        result.metadata["evaluation"] = self.evaluate(result)
        self.last_result = result
        return result

    def _run_engine(self, engine_input: pd.DataFrame) -> pd.DataFrame:
        with TemporaryDirectory(prefix="hmmcma-criteria-") as directory:
            input_path = Path(directory) / "trajectory.csv"
            output_path = Path(directory) / "annotated.csv"
            engine_input.to_csv(input_path, index=False)

            options = CsvAnnotationOptions()
            options.output_path = str(output_path)
            options.id_column = _TRAJECTORY_ID
            options.timestamp_column = _TIMESTAMP
            options.x_column = _X
            options.y_column = _Y
            options.output_column = _RAW_SEGMENT
            options.observation_variance = self.observation_variance
            annotate_trajectory_csv(str(input_path), list(self.rules), options)
            return pd.read_csv(output_path, usecols=[_ROW_ID, _RAW_SEGMENT])

    @staticmethod
    def _epoch_seconds(timestamps: pd.DatetimeIndex) -> pd.Series:
        values = pd.Series(np.nan, index=range(len(timestamps)), dtype=float)
        valid = ~timestamps.isna()
        if valid.any():
            values.loc[valid] = (timestamps[valid] - pd.Timestamp(0, tz=timestamps.tz)).total_seconds().to_numpy()
        return values

    @staticmethod
    def _parse_annotation(value) -> tuple[int, str | None]:
        if pd.isna(value):
            return -1, None
        segment, separator, name = str(value).partition(":")
        if not separator:
            raise ValueError(f"Unexpected criteria engine annotation: {value!r}")
        return int(segment) - 1, name

    @staticmethod
    def _change_points(
        points: pd.DataFrame,
        id_col: str,
        timestamps: pd.DatetimeIndex,
    ) -> tuple[dict[object, list], set[int]]:
        ordered = points[[_ROW_ID, id_col, "segment_id"]].copy()
        ordered["_time"] = timestamps
        ordered = ordered.sort_values([id_col, "_time", _ROW_ID], kind="mergesort")
        changes: dict[object, list] = defaultdict(list)
        rows: set[int] = set()
        for trajectory_id, group in ordered.groupby(id_col, sort=False, dropna=False):
            valid = group[group["segment_id"] >= 0]
            is_change = valid["segment_id"].ne(valid["segment_id"].shift()) & valid["segment_id"].shift().notna()
            for _, row in valid.loc[is_change].iterrows():
                rows.add(int(row[_ROW_ID]))
                changes[trajectory_id].append(row["_time"])
        return changes, rows


# A concise alias for users who think of this method as segmentation rather
# than behavioural annotation.
CriteriaSegmentation = CriterionAnnotator


__all__ = [
    "CriteriaSegmentation",
    "CriterionAnnotator",
    "CriterionConfig",
    "CriterionType",
    "CsvAnnotationOptions",
    "SEGMENT_NAME_COLUMN",
    "SegmentationRule",
    "SegmentPreference",
    "annotate_trajectory_csv",
]
