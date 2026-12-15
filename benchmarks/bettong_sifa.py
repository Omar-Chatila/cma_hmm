"""Visual benchmark of hmmcma segmentation methods on the bettong Sifa.

The source data uses projected ``x``/``y`` fields and separate date/time
fields.  This module first writes a Movebank-shaped CSV, then creates one plot
for the ground truth and for every configured segmentation run.

No accuracy scores are calculated yet.  The point of this first benchmark
stage is to make the segmentations easy to inspect before deciding how labels,
boundaries, and class imbalance should be evaluated.
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd

from hmmcma import (
    AnnotationResult,
    BCPA,
    BCPAHMM,
    CriterionAnnotator,
    CriterionConfig,
    Feature,
    HMM,
    SegmentationRule,
    SegmentPreference,
    plot_states,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "tests" / "Gardiner- Habitat.Perception.Bettongs.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "plots" / "bettong_sifa"
DEFAULT_SOURCE_CRS = "EPSG:28355"  # GDA94 / MGA zone 55
ID_COLUMN = "individual-local-identifier"
STATE_NAMES = {0: "resting", 1: "foraging", 2: "traveling"}


@dataclass(frozen=True)
class BenchmarkRun:
    """One named annotator configuration."""

    name: str
    family: str
    parameters: dict
    make_annotator: Callable[[], object]


def convert_bettong_to_movebank(
    source_path: str | Path,
    output_path: str | Path,
    individual: str = "Sifa",
    source_crs: str = DEFAULT_SOURCE_CRS,
) -> pd.DataFrame:
    """Filter one bettong and write a Movebank-shaped CSV.

    The original timestamps have no timezone metadata, so the converted
    ``timestamp`` values remain timezone-naive rather than being incorrectly
    declared as UTC.  Projected coordinates are retained because hmmcma uses
    them for movement calculations.
    """

    source_path = Path(source_path)
    output_path = Path(output_path)
    raw = pd.read_csv(source_path, encoding="utf-8-sig", low_memory=False)
    required = {"ID", "x", "y", "states", "date", "time"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Source CSV is missing columns: {', '.join(missing)}")

    matches = raw["ID"].astype("string").str.casefold() == individual.casefold()
    selected = raw.loc[matches].copy()
    if selected.empty:
        available = ", ".join(sorted(raw["ID"].dropna().astype(str).unique()))
        raise ValueError(f"No bettong named {individual!r}. Available IDs: {available}")

    selected["_source_row"] = selected.index.astype(int)
    selected["timestamp"] = pd.to_datetime(
        selected["date"].astype(str) + " " + selected["time"].astype(str),
        format="%m/%d/%y %H:%M:%S",
        errors="raise",
    )
    selected["utm_x"] = pd.to_numeric(selected["x"], errors="raise")
    selected["utm_y"] = pd.to_numeric(selected["y"], errors="raise")
    selected["states"] = pd.to_numeric(selected["states"], errors="raise").astype(int)
    selected = selected.sort_values(["timestamp", "_source_row"], kind="mergesort")

    projected = gpd.GeoDataFrame(
        selected,
        geometry=gpd.points_from_xy(selected["utm_x"], selected["utm_y"]),
        crs=source_crs,
    )
    geographic = projected.to_crs("EPSG:4326")
    identifier = selected["ID"].astype(str).str.casefold()
    converted = pd.DataFrame(
        {
            "event-id": identifier + "-" + selected["_source_row"].astype(str),
            "timestamp": selected["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S.000"),
            "location-long": geographic.geometry.x.to_numpy(),
            "location-lat": geographic.geometry.y.to_numpy(),
            ID_COLUMN: identifier.to_numpy(),
            "utm_x": selected["utm_x"].to_numpy(),
            "utm_y": selected["utm_y"].to_numpy(),
            "utm-crs": source_crs,
            "states": selected["states"].to_numpy(),
            "site": selected["site"].to_numpy() if "site" in selected else np.nan,
            "sex": selected["sex"].to_numpy() if "sex" in selected else np.nan,
            "vegetation-index": selected["VegIndex"].to_numpy()
            if "VegIndex" in selected
            else np.nan,
            "altitude": selected["altitude"].to_numpy()
            if "altitude" in selected
            else np.nan,
            "edge": selected["edge"].to_numpy() if "edge" in selected else np.nan,
            "cover": selected["cover"].to_numpy() if "cover" in selected else np.nan,
        }
    )
    if converted["event-id"].duplicated().any():
        raise ValueError("Generated Movebank event IDs are not unique.")
    if not set(converted["states"].unique()).issubset({1, 2, 3}):
        raise ValueError("Expected ground-truth states to contain only 1, 2, and 3.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    converted.to_csv(output_path, index=False)
    return converted


def load_movebank_collection(
    path: str | Path, source_crs: str = DEFAULT_SOURCE_CRS
) -> mpd.TrajectoryCollection:
    """Load the converted CSV into the collection expected by hmmcma."""

    frame = pd.read_csv(path)
    required = {"timestamp", ID_COLUMN, "utm_x", "utm_y", "states"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Converted CSV is missing columns: {', '.join(missing)}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    frame[ID_COLUMN] = frame[ID_COLUMN].astype(object)
    frame = frame.sort_values([ID_COLUMN, "timestamp"], kind="mergesort")
    points = gpd.GeoDataFrame(
        frame,
        geometry=gpd.points_from_xy(frame["utm_x"], frame["utm_y"]),
        crs=source_crs,
    )
    return mpd.TrajectoryCollection(points, traj_id_col=ID_COLUMN, t="timestamp")


def ground_truth_annotation(collection: mpd.TrajectoryCollection) -> AnnotationResult:
    """Adapt the source ``states`` column to the common zero-based result."""

    points = collection.to_point_gdf().copy()
    raw_states = pd.to_numeric(points["states"], errors="raise").astype(int)
    points["state"] = raw_states.map({1: 0, 2: 1, 3: 2}).fillna(-1).astype(int)
    points["cluster"] = points["state"]

    id_col = collection.get_traj_id_col()
    ordered = points.reset_index().sort_values([id_col, "timestamp"], kind="mergesort")
    is_change = ordered.groupby(id_col, sort=False)["state"].transform(
        lambda values: values.ne(values.shift())
    )
    is_first = ordered.groupby(id_col, sort=False).cumcount().eq(0)
    ordered["change_point"] = is_change & ~is_first
    ordered["segment_id"] = (is_change.cumsum() - 1).astype(int)
    ordered = ordered.set_index("timestamp").reindex(points.index)
    points["change_point"] = ordered["change_point"].astype(bool)
    points["segment_id"] = ordered["segment_id"].astype(int)

    truth_collection = mpd.TrajectoryCollection(points, traj_id_col=id_col)
    changes = {
        trajectory_id: list(frame.index)
        for trajectory_id, frame in points.loc[points["change_point"]].groupby(
            id_col, sort=False
        )
    }
    return AnnotationResult(
        trajectory_collection=truth_collection,
        labels=points["state"].to_numpy(),
        change_points=changes,
        metadata={
            "method": "ground_truth",
            "source_column": "states",
            "source_state_mapping": {1: "resting", 2: "foraging", 3: "traveling"},
            "state_names": STATE_NAMES,
        },
    )


def _order_bcpa_states_by_speed(result: AnnotationResult) -> AnnotationResult:
    """Give arbitrary BCPA cluster IDs consistent behavioural display labels."""

    points = result.trajectory_collection.to_point_gdf().copy()
    modelled = points[points["state"] >= 0]
    speed_order = (
        modelled.groupby("state")[Feature.SPEED.value]
        .median()
        .sort_values(kind="mergesort")
        .index
        .tolist()
    )
    mapping = {int(old): new for new, old in enumerate(speed_order)}
    points["state"] = points["state"].map(lambda state: mapping.get(int(state), -1)).astype(int)
    points["cluster"] = points["state"]
    collection = mpd.TrajectoryCollection(
        points, traj_id_col=result.trajectory_collection.get_traj_id_col()
    )
    metadata = dict(result.metadata)
    metadata["benchmark_state_mapping"] = mapping
    metadata["state_names"] = {
        state: STATE_NAMES.get(state, f"state_{state}") for state in mapping.values()
    }
    return AnnotationResult(
        trajectory_collection=collection,
        labels=points["state"].to_numpy(),
        change_points=result.change_points,
        metadata=metadata,
    )


def _semantic_criteria_states(result: AnnotationResult) -> AnnotationResult:
    """Map criteria labels onto the same 0/1/2 colours as the other methods."""

    points = result.trajectory_collection.to_point_gdf().copy()
    mapping = {name: state for state, name in STATE_NAMES.items()}
    points["state"] = points["segment_name"].map(mapping).fillna(-1).astype(int)
    points["cluster"] = points["state"]
    collection = mpd.TrajectoryCollection(
        points, traj_id_col=result.trajectory_collection.get_traj_id_col()
    )
    metadata = dict(result.metadata)
    metadata["state_names"] = STATE_NAMES
    return AnnotationResult(
        trajectory_collection=collection,
        labels=points["state"].to_numpy(),
        change_points=result.change_points,
        metadata=metadata,
    )


def categorical_dtw_similarity(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return a 0-1 DTW similarity using categorical match/mismatch cost.

    Unlike numeric DTW, state IDs are not treated as quantities: every unequal
    pair costs one, regardless of whether the labels are 0/1 or 0/2.  The
    warping makes this score tolerant of slightly shifted state boundaries.
    """

    reference = np.asarray(reference, dtype=int)
    candidate = np.asarray(candidate, dtype=int)
    if reference.ndim != 1 or candidate.ndim != 1:
        raise ValueError("DTW inputs must be one-dimensional state sequences.")
    if len(reference) == 0 or len(candidate) == 0:
        raise ValueError("DTW inputs cannot be empty.")

    previous = np.full(len(candidate) + 1, np.inf)
    previous[0] = 0.0
    for reference_state in reference:
        current = np.full(len(candidate) + 1, np.inf)
        for index, candidate_state in enumerate(candidate, start=1):
            mismatch = float(reference_state != candidate_state)
            current[index] = mismatch + min(
                previous[index], current[index - 1], previous[index - 1]
            )
        previous = current
    normaliser = float(max(len(reference), len(candidate)))
    return max(0.0, 1.0 - float(previous[-1]) / normaliser)


def state_sequence_scores(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Score aligned predicted states, including class-balanced recall."""

    reference = np.asarray(reference, dtype=int)
    candidate = np.asarray(candidate, dtype=int)
    if reference.shape != candidate.shape or reference.ndim != 1:
        raise ValueError(
            "Aligned state sequences must be one-dimensional and equal length."
        )
    valid = reference >= 0
    if not valid.any():
        raise ValueError("The reference contains no modelled states.")
    reference = reference[valid]
    candidate = candidate[valid]
    state_ids = sorted(np.unique(reference).tolist())
    recalls = {
        int(state): float(np.mean(candidate[reference == state] == state))
        for state in state_ids
    }
    return {
        "num_points": int(len(reference)),
        "coverage": float(np.mean(candidate >= 0)),
        "accuracy": float(np.mean(reference == candidate)),
        "balanced_accuracy": float(np.mean(list(recalls.values()))),
        "dtw_similarity": categorical_dtw_similarity(reference, candidate),
        "per_state_recall": recalls,
    }


def annotation_match_scores(
    reference: AnnotationResult, candidate: AnnotationResult
) -> dict:
    """Align two benchmark results by Movebank event ID and score their states."""

    reference_points = reference.trajectory_collection.to_point_gdf().copy()
    candidate_points = candidate.trajectory_collection.to_point_gdf().copy()
    key = "event-id"
    if key not in reference_points or key not in candidate_points:
        raise ValueError("Benchmark scoring requires the preserved Movebank 'event-id'.")
    if (
        reference_points[key].duplicated().any()
        or candidate_points[key].duplicated().any()
    ):
        raise ValueError("Benchmark event IDs must be unique for scoring.")

    aligned = reference_points[[key, "state"]].merge(
        candidate_points[[key, "state"]],
        on=key,
        how="left",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    predicted = aligned["state_candidate"].fillna(-1).to_numpy(dtype=int)
    return state_sequence_scores(
        aligned["state_reference"].to_numpy(dtype=int), predicted
    )


def score_title(name: str, scores: dict) -> str:
    """Format the compact score line rendered on every benchmark plot."""

    return (
        f"{name}\n"
        f"accuracy={scores['accuracy']:.3f}  "
        f"balanced_accuracy={scores['balanced_accuracy']:.3f}  "
        f"DTW_similarity={scores['dtw_similarity']:.3f}"
    )


def as_moveapps_trajectory_collection(
    result: AnnotationResult,
    run_name: str,
    family: str,
    scores: dict,
) -> mpd.TrajectoryCollection:
    """Convert an annotated result to the convention used by MoveApps pickles.

    The exported collection uses WGS84 geometry, underscore-style Movebank
    fields, an object-dtype individual identifier, and a ``timestamp_utc``
    datetime index like ``tests/annotated.pickle``. The source timestamps have
    no timezone metadata, so no timezone conversion is attempted.
    """

    points = result.trajectory_collection.to_point_gdf().copy()
    points = points.rename(
        columns={
            "event-id": "event_id",
            "individual-local-identifier": "individual_local_identifier",
            "location-long": "location_long",
            "location-lat": "location_lat",
            "utm-crs": "utm_crs",
        }
    )
    id_col = "individual_local_identifier"
    if id_col not in points:
        raise ValueError(f"Cannot export MoveApps collection without {id_col!r}.")
    if "event_id" not in points:
        raise ValueError("Cannot export MoveApps collection without 'event_id'.")

    timestamps = pd.DatetimeIndex(pd.to_datetime(points.index), name="timestamp_utc")
    points["timestamp"] = timestamps.to_numpy()
    points[id_col] = pd.Series(
        np.asarray(points[id_col].tolist(), dtype=object),
        index=points.index,
        dtype=object,
    )
    points["benchmark_run"] = run_name
    points["benchmark_family"] = family
    points["benchmark_accuracy"] = scores["accuracy"]
    points["benchmark_balanced_accuracy"] = scores["balanced_accuracy"]
    points["benchmark_dtw_similarity"] = scores["dtw_similarity"]
    if "sensor_type_ids" not in points:
        points["sensor_type_ids"] = "gps"
    if "visible" not in points:
        points["visible"] = True

    points = gpd.GeoDataFrame(points, geometry=points.geometry.name, crs=points.crs)
    if points.crs is None:
        raise ValueError("Cannot export a MoveApps collection without a CRS.")
    points = points.to_crs("EPSG:4326")
    points.index = timestamps
    collection = mpd.TrajectoryCollection(points, traj_id_col=id_col)

    # MovingPandas can infer a pandas StringDtype while constructing tracks.
    # MoveApps expects ordinary Python objects for trajectory identifiers.
    for trajectory in collection.trajectories:
        trajectory.df[id_col] = pd.Series(
            np.asarray(trajectory.df[id_col].tolist(), dtype=object),
            index=trajectory.df.index,
            dtype=object,
        )
    return collection


def save_moveapps_trajectory_collection(
    result: AnnotationResult,
    path: str | Path,
    run_name: str,
    family: str,
    scores: dict,
) -> mpd.TrajectoryCollection:
    """Build and pickle one MoveApps-compatible annotated collection."""

    collection = as_moveapps_trajectory_collection(
        result=result,
        run_name=run_name,
        family=family,
        scores=scores,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        pickle.dump(collection, output, protocol=pickle.HIGHEST_PROTOCOL)
    return collection


def criteria_annotator(
    disk_radius: float = 40.0,
    heading_range: float = 30.0,
    max_foraging_hops: int = 4,
    speed_range: float | None = None,
    observation_variance: float = 25.0,
) -> CriterionAnnotator:
    """Build three semantic rules calibrated to Sifa's 15-minute fixes.

    The final foraging rule is deliberately broad and acts as a classified
    fallback, preventing the criteria engine's ``unclassified`` state from
    becoming an accidental fourth behaviour.  When configured, ``speed_range``
    constrains within-segment speed stability; it is not an absolute minimum
    movement speed.
    """

    criterion = CriterionConfig
    traveling_criteria = [
        criterion.minimum_hops(2),
        criterion.heading_with_outliers(heading_range, 1),
    ]
    if speed_range is not None:
        traveling_criteria.append(criterion.speed_with_outliers(speed_range, 1))
    rules = [
        SegmentationRule(
            "resting",
            criterion.disk(disk_radius),
            SegmentPreference.LONGEST,
        ),
        SegmentationRule(
            "traveling",
            criterion.all_of(traveling_criteria),
            SegmentPreference.LONGEST,
        ),
        SegmentationRule(
            "foraging",
            criterion.maximum_hops(max_foraging_hops),
            SegmentPreference.LONGEST,
        ),
    ]
    return CriterionAnnotator(rules, observation_variance=observation_variance)


def criteria_benchmark_runs() -> list[BenchmarkRun]:
    """Return interpretable variations of the three behavioural rules."""

    configurations = [
        (
            "criteria_baseline_d40_h30_f4",
            {
                "disk_radius": 40.0,
                "heading_range": 30.0,
                "max_foraging_hops": 4,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_compact_rest_d25_h30_f4",
            {
                "disk_radius": 25.0,
                "heading_range": 30.0,
                "max_foraging_hops": 4,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_wide_rest_d75_h30_f4",
            {
                "disk_radius": 75.0,
                "heading_range": 30.0,
                "max_foraging_hops": 4,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_relaxed_direction_d60_h60_f6",
            {
                "disk_radius": 60.0,
                "heading_range": 60.0,
                "max_foraging_hops": 6,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_minority_recall_d75_h20_f3",
            {
                "disk_radius": 75.0,
                "heading_range": 20.0,
                "max_foraging_hops": 3,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_tuned_balanced_d60_h25_f4",
            {
                "disk_radius": 60.0,
                "heading_range": 25.0,
                "max_foraging_hops": 4,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_tuned_compromise_d60_h20_f4",
            {
                "disk_radius": 60.0,
                "heading_range": 20.0,
                "max_foraging_hops": 4,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_tuned_accuracy_d50_h15_f5",
            {
                "disk_radius": 50.0,
                "heading_range": 15.0,
                "max_foraging_hops": 5,
                "speed_range": None,
                "observation_variance": 25.0,
            },
        ),
        (
            "criteria_speed_stable_d40_h30_s005_f4",
            {
                "disk_radius": 40.0,
                "heading_range": 30.0,
                "max_foraging_hops": 4,
                "speed_range": 0.05,
                "observation_variance": 25.0,
            },
        ),
    ]
    runs = []
    for name, parameters in configurations:
        runs.append(
            BenchmarkRun(
                name=name,
                family="CriterionAnnotator",
                parameters={
                    **parameters,
                    "resting_rule": "enclosing disk radius <= disk_radius",
                    "traveling_rule": (
                        ">= 2 hops, heading range <= heading_range with one outlier; "
                        "optional speed_range is a stability constraint"
                    ),
                    "foraging_rule": (
                        "classified fallback with at most max_foraging_hops hops"
                    ),
                },
                make_annotator=lambda parameters=parameters: criteria_annotator(
                    **parameters
                ),
            )
        )
    return runs


def benchmark_runs(
    num_states: int = 3, n_iter: int = 250, random_seed_count: int = 3
) -> list[BenchmarkRun]:
    """Return the reproducible parameter grid for this visual benchmark."""

    if num_states < 1:
        raise ValueError("num_states must be at least one.")
    if n_iter < 1 or random_seed_count < 1:
        raise ValueError("n_iter and random_seed_count must be at least one.")
    seeds = tuple(range(random_seed_count))
    speed_turn = (Feature.SPEED, Feature.TURN_ANGLE)
    movement = (Feature.PERSISTENCE_VELOCITY, Feature.TURNING_VELOCITY)
    runs: list[BenchmarkRun] = [
        BenchmarkRun(
            "hmm_speed_turn_scaled",
            "HMM",
            {"features": [item.value for item in speed_turn], "scale": True},
            lambda: HMM(
                features=speed_turn,
                num_states=num_states,
                scale=True,
                n_iter=n_iter,
                random_seeds=seeds,
            ),
        ),
        BenchmarkRun(
            "hmm_movement_scaled",
            "HMM",
            {"features": [item.value for item in movement], "scale": True},
            lambda: HMM(
                features=movement,
                num_states=num_states,
                scale=True,
                n_iter=n_iter,
                random_seeds=seeds,
            ),
        ),
        BenchmarkRun(
            "hmm_movement_unscaled",
            "HMM",
            {"features": [item.value for item in movement], "scale": False},
            lambda: HMM(
                features=movement,
                num_states=num_states,
                scale=False,
                n_iter=n_iter,
                random_seeds=seeds,
            ),
        ),
    ]
    for penalty in (3.0, 8.0, 15.0):
        runs.append(
            BenchmarkRun(
                f"bcpa_penalty_{int(penalty):02d}",
                "BCPA",
                {
                    "features": [item.value for item in movement],
                    "penalty": penalty,
                    "min_segment_size": 3,
                },
                lambda penalty=penalty: BCPA(
                    features=movement,
                    penalty=penalty,
                    num_clusters=num_states,
                    min_segment_size=3,
                    random_state=0,
                ),
            )
        )
    for penalty in (3.0, 8.0, 15.0):
        runs.append(
            BenchmarkRun(
                f"hybrid_penalty_{int(penalty):02d}_posterior",
                "BCPAHMM",
                {
                    "features": [item.value for item in movement],
                    "penalty": penalty,
                    "min_segment_size": 3,
                    "segment_state_method": "posterior_sum",
                },
                lambda penalty=penalty: BCPAHMM(
                    features=movement,
                    penalty=penalty,
                    min_segment_size=3,
                    num_states=num_states,
                    segment_state_method="posterior_sum",
                    n_iter=n_iter,
                    random_seeds=seeds,
                ),
            )
        )
    runs.append(
        BenchmarkRun(
            "hybrid_penalty_08_majority",
            "BCPAHMM",
            {
                "features": [item.value for item in movement],
                "penalty": 8.0,
                "min_segment_size": 3,
                "segment_state_method": "majority_vote",
            },
            lambda: BCPAHMM(
                features=movement,
                penalty=8.0,
                min_segment_size=3,
                num_states=num_states,
                segment_state_method="majority_vote",
                n_iter=n_iter,
                random_seeds=seeds,
            ),
        )
    )
    if num_states == 3:
        runs.extend(criteria_benchmark_runs())
    return runs


def run_benchmark(
    source_path: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    individual: str = "Sifa",
    source_crs: str = DEFAULT_SOURCE_CRS,
    num_states: int = 3,
    n_iter: int = 250,
    random_seed_count: int = 3,
) -> dict:
    """Convert the data and save every benchmark plot plus a run manifest."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    converted_path = output_dir / f"{individual.casefold()}_movebank.csv"
    converted = convert_bettong_to_movebank(
        source_path, converted_path, individual=individual, source_crs=source_crs
    )
    collection = load_movebank_collection(converted_path, source_crs=source_crs)

    truth = ground_truth_annotation(collection)
    truth_path = output_dir / "00_ground_truth.png"
    truth_scores = annotation_match_scores(truth, truth)
    plot_states(truth, truth_path, title=score_title("ground_truth", truth_scores))

    manifest = {
        "input": str(Path(source_path).resolve()),
        "converted_movebank_csv": str(converted_path.resolve()),
        "individual": individual,
        "source_crs": source_crs,
        "num_states": num_states,
        "hmm_n_iter": n_iter,
        "random_seeds": list(range(random_seed_count)),
        "num_fixes": len(converted),
        "ground_truth_plot": str(truth_path.resolve()),
        "ground_truth_scores": truth_scores,
        "ground_truth_mapping": {"1": "resting", "2": "foraging", "3": "traveling"},
        "runs": [],
        "best_by_family": {},
    }
    failures = []
    best_results: dict[str, tuple[BenchmarkRun, AnnotationResult, dict]] = {}
    for index, run in enumerate(
        benchmark_runs(num_states, n_iter, random_seed_count), start=1
    ):
        plot_path = output_dir / f"{index:02d}_{run.name}.png"
        record = {
            "name": run.name,
            "family": run.family,
            "parameters": run.parameters,
            "plot": str(plot_path.resolve()),
        }
        try:
            annotator = run.make_annotator()
            result = annotator.annotate(collection)
            if run.family == "BCPA":
                result = _order_bcpa_states_by_speed(result)
            elif run.family == "CriterionAnnotator":
                result = _semantic_criteria_states(result)
            scores = annotation_match_scores(truth, result)
            record["scores"] = scores
            plot_states(result, plot_path, title=score_title(run.name, scores))
            record["status"] = "ok"
            current_best = best_results.get(run.family)
            if (
                current_best is None
                or scores["accuracy"] > current_best[2]["accuracy"]
            ):
                best_results[run.family] = (run, result, scores)
        except Exception as exc:  # Preserve other visual runs if one config fails.
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            failures.append(record)
        manifest["runs"].append(record)

    family_filenames = {
        "HMM": "best_hmm.pickle",
        "BCPA": "best_bcpa.pickle",
        "BCPAHMM": "best_hybrid_bcpahmm.pickle",
        "CriterionAnnotator": "best_criteria.pickle",
    }
    export_dir = output_dir / "best_trajectory_collections"
    for family, filename in family_filenames.items():
        if family not in best_results:
            continue
        run, result, scores = best_results[family]
        pickle_path = export_dir / filename
        save_moveapps_trajectory_collection(
            result=result,
            path=pickle_path,
            run_name=run.name,
            family=family,
            scores=scores,
        )
        manifest["best_by_family"][family] = {
            "selection_metric": "timestamp_aligned_accuracy",
            "run": run.name,
            "scores": scores,
            "trajectory_collection_pickle": str(pickle_path.resolve()),
        }

    manifest_path = output_dir / "runs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        names = ", ".join(record["name"] for record in failures)
        raise RuntimeError(
            f"{len(failures)} benchmark run(s) failed ({names}); see {manifest_path}"
        )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--individual", default="Sifa")
    parser.add_argument("--source-crs", default=DEFAULT_SOURCE_CRS)
    parser.add_argument("--num-states", type=int, default=3)
    parser.add_argument("--n-iter", type=int, default=250)
    parser.add_argument("--random-seed-count", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_benchmark(
        source_path=args.input,
        output_dir=args.output_dir,
        individual=args.individual,
        source_crs=args.source_crs,
        num_states=args.num_states,
        n_iter=args.n_iter,
        random_seed_count=args.random_seed_count,
    )
    print(
        f"Saved ground truth and {len(manifest['runs'])} benchmark plots "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
