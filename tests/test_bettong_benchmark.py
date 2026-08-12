from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import pickle
import unittest

import pandas as pd

from benchmarks.bettong_sifa import (
    DEFAULT_INPUT,
    as_moveapps_trajectory_collection,
    benchmark_runs,
    categorical_dtw_similarity,
    convert_bettong_to_movebank,
    criteria_benchmark_runs,
    ground_truth_annotation,
    load_movebank_collection,
    state_sequence_scores,
)
from hmmcma.plot import _runs


class BettongBenchmarkTest(unittest.TestCase):
    def test_conversion_preserves_sifa_truth_and_exact_seconds(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sifa.csv"
            converted = convert_bettong_to_movebank(DEFAULT_INPUT, path)

            self.assertEqual(len(converted), 697)
            self.assertEqual(converted["event-id"].nunique(), 697)
            self.assertEqual(set(converted["states"]), {1, 2, 3})
            self.assertEqual(converted.iloc[0]["timestamp"], "2016-06-29 18:59:57.000")
            self.assertTrue(path.is_file())

    def test_ground_truth_is_zero_based_and_named(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sifa.csv"
            convert_bettong_to_movebank(DEFAULT_INPUT, path)
            result = ground_truth_annotation(load_movebank_collection(path))

            self.assertEqual(set(result.labels), {0, 1, 2})
            self.assertEqual(result.metadata["state_names"][0], "resting")
            self.assertEqual(result.metadata["state_names"][2], "traveling")

    def test_parameter_grid_and_non_three_state_mode(self):
        runs = benchmark_runs(num_states=3, n_iter=2, random_seed_count=1)
        self.assertEqual(len(runs), 19)
        self.assertEqual(sum(run.family == "HMM" for run in runs), 3)
        self.assertEqual(sum(run.family == "BCPA" for run in runs), 3)
        self.assertEqual(sum(run.family == "BCPAHMM" for run in runs), 4)
        self.assertEqual(sum(run.family == "CriterionAnnotator" for run in runs), 9)

        other = benchmark_runs(num_states=4, n_iter=2, random_seed_count=1)
        self.assertFalse(any(run.family == "CriterionAnnotator" for run in other))

    def test_each_criteria_variation_produces_all_three_behaviours(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sifa.csv"
            convert_bettong_to_movebank(DEFAULT_INPUT, path)
            collection = load_movebank_collection(path)

            for run in criteria_benchmark_runs():
                with self.subTest(run=run.name):
                    points = run.make_annotator().annotate(
                        collection
                    ).trajectory_collection.to_point_gdf()
                    self.assertEqual(
                        set(points["segment_name"]),
                        {"resting", "foraging", "traveling"},
                    )

    def test_state_scores_include_boundary_tolerant_dtw(self):
        reference = pd.Series([0, 0, 1, 1, 2, 2]).to_numpy()
        shifted = pd.Series([0, 0, 0, 1, 1, 2]).to_numpy()

        scores = state_sequence_scores(reference, shifted)

        self.assertAlmostEqual(scores["accuracy"], 4 / 6)
        self.assertAlmostEqual(scores["balanced_accuracy"], 2 / 3)
        self.assertGreater(scores["dtw_similarity"], scores["accuracy"])
        self.assertEqual(categorical_dtw_similarity(reference, reference), 1.0)

    def test_moveapps_export_round_trips_with_expected_schema(self):
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "sifa.csv"
            pickle_path = Path(directory) / "annotated.pickle"
            convert_bettong_to_movebank(DEFAULT_INPUT, csv_path)
            truth = ground_truth_annotation(load_movebank_collection(csv_path))
            scores = state_sequence_scores(truth.labels, truth.labels)
            collection = as_moveapps_trajectory_collection(
                truth, "ground_truth", "test", scores
            )
            with pickle_path.open("wb") as output:
                pickle.dump(collection, output, protocol=pickle.HIGHEST_PROTOCOL)
            with pickle_path.open("rb") as source:
                loaded = pickle.load(source)

            points = loaded.to_point_gdf()
            self.assertEqual(loaded.get_traj_id_col(), "individual_local_identifier")
            self.assertEqual(points.index.name, "timestamp_utc")
            self.assertEqual(str(points.crs), "EPSG:4326")
            self.assertEqual(points["individual_local_identifier"].dtype, object)
            self.assertTrue(
                {"event_id", "timestamp", "states", "state", "benchmark_accuracy"}
                <= set(points.columns)
            )

    def test_plot_run_extends_through_the_last_observation(self):
        timestamps = pd.date_range("2024-01-01", periods=3, freq="15min")
        frame = pd.DataFrame({"time": timestamps, "state": [1, 1, 1]})

        [(state, start, end)] = list(_runs(frame, "time"))

        self.assertEqual(state, 1)
        self.assertEqual(start, timestamps[0])
        self.assertEqual(end, timestamps[-1] + pd.Timedelta(minutes=15))


if __name__ == "__main__":
    unittest.main()
