from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd

from hmmcma import (
    AnnotationResult,
    CriterionAnnotator,
    CriterionConfig,
    CsvAnnotationOptions,
    SegmentationRule,
    annotate_trajectory_csv,
)


def trajectory_collection() -> mpd.TrajectoryCollection:
    times = pd.date_range("2024-01-01", periods=7, freq="min", name="timestamp")
    frame = gpd.GeoDataFrame(
        {
            "animal_id": ["fox"] * 7,
            "utm_x": [0.0, 1.0, 2.0, 20.0, 21.0, 22.0, 23.0],
            "utm_y": [0.0] * 7,
        },
        geometry=gpd.points_from_xy(
            [0.0, 1.0, 2.0, 20.0, 21.0, 22.0, 23.0],
            [0.0] * 7,
        ),
        index=times,
        crs="EPSG:32632",
    )
    return mpd.TrajectoryCollection(frame, traj_id_col="animal_id")


def mixed_trajectory_collection() -> mpd.TrajectoryCollection:
    times = pd.to_datetime(
        [
            "2024-01-01 00:00:00",
            "2024-01-01 00:01:00",
            "2024-01-01 00:02:00",
            "2024-01-01 00:03:00",
            "2024-01-02 00:00:00",
            "2024-01-02 00:01:00",
        ]
    )
    frame = gpd.GeoDataFrame(
        {
            "animal_id": ["fox"] * 4 + ["hare"] * 2,
            "utm_x": [0.0, 1.0, 2.0, 3.0, 10.0, 11.0],
            "utm_y": [0.0] * 6,
        },
        geometry=gpd.points_from_xy([0.0, 1.0, 2.0, 3.0, 10.0, 11.0], [0.0] * 6),
        index=pd.DatetimeIndex(times, name="timestamp"),
        crs="EPSG:32632",
    )
    return mpd.TrajectoryCollection(frame, traj_id_col="animal_id")


class CriterionAnnotatorTest(unittest.TestCase):
    def test_returns_common_result_with_semantic_names(self):
        annotator = CriterionAnnotator(
            [SegmentationRule("episode", CriterionConfig.minimum_hops(1))]
        )

        result = annotator.annotate(trajectory_collection())
        points = result.trajectory_collection.to_point_gdf()

        self.assertIsInstance(result, AnnotationResult)
        self.assertEqual(len(result.labels), len(points))
        self.assertTrue(
            {"state", "cluster", "segment_id", "change_point", "segment_name"}
            <= set(points.columns)
        )
        self.assertTrue(np.array_equal(result.labels, points["state"].to_numpy()))
        self.assertEqual(result.metadata["state_names"][1], "episode")
        self.assertEqual(annotator.evaluate()["total_points"], 7)

    def test_segments_trajectories_independently_and_retains_short_tracks(self):
        annotator = CriterionAnnotator(
            [SegmentationRule("episode", CriterionConfig.minimum_hops(1))]
        )

        result = annotator.annotate(mixed_trajectory_collection())
        points = result.trajectory_collection.to_point_gdf()
        fox = points[points["animal_id"] == "fox"]
        hare = points[points["animal_id"] == "hare"]

        self.assertTrue((fox["state"] >= 0).all())
        self.assertTrue((hare["state"] == -1).all())
        self.assertTrue(hare["segment_name"].isna().all())
        self.assertEqual(len(points), 6)

    def test_uses_shared_plot(self):
        annotator = CriterionAnnotator(
            [SegmentationRule("episode", CriterionConfig.minimum_hops(1))]
        )
        annotator.annotate(trajectory_collection())

        with TemporaryDirectory() as directory:
            output = Path(directory) / "criteria.png"
            annotator.plot(output)
            self.assertGreater(output.stat().st_size, 0)

    def test_shared_plot_can_write_each_trajectory_separately(self):
        annotator = CriterionAnnotator(
            [SegmentationRule("episode", CriterionConfig.minimum_hops(1))]
        )
        result = annotator.annotate(mixed_trajectory_collection())

        with TemporaryDirectory() as directory:
            output = Path(directory) / "combined.png"
            individual = Path(directory) / "by_trajectory"
            annotator.plot(
                output,
                annotation=result,
                per_trajectory_dir=individual,
            )

            self.assertGreater(output.stat().st_size, 0)
            self.assertEqual(
                {path.name for path in individual.glob("*.png")},
                {"fox.png", "hare.png"},
            )
            self.assertTrue(all(path.stat().st_size > 0 for path in individual.glob("*.png")))

    def test_legacy_csv_api_is_still_available(self):
        source = trajectory_collection().to_point_gdf().copy()
        source["timestamp"] = source.index

        with TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.csv"
            output_path = Path(directory) / "output.csv"
            source.to_csv(input_path, index=False)
            options = CsvAnnotationOptions()
            options.output_path = str(output_path)
            options.id_column = "animal_id"
            annotate_trajectory_csv(
                str(input_path),
                [SegmentationRule("episode", CriterionConfig.minimum_hops(1))],
                options,
            )
            annotated = pd.read_csv(output_path)

        self.assertIn("segmentation", annotated.columns)
        self.assertTrue(annotated["segmentation"].str.endswith(":episode").all())

    def test_former_package_import_path_is_compatible(self):
        from segmentationcma import CriterionAnnotator as CompatibilityAnnotator
        from segmentationcma import CriterionConfig as CompatibilityConfig

        self.assertIs(CompatibilityAnnotator, CriterionAnnotator)
        self.assertIs(CompatibilityConfig, CriterionConfig)


if __name__ == "__main__":
    unittest.main()
