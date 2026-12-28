"""Regression tests for observation boundaries, units and circular features."""
import numpy as np
import pandas as pd
import geopandas as gpd
import movingpandas as mpd
import pytest

from hmmcma import HMM, BCPAHMM, BCPA, Feature
from hmmcma.preprocessing import prepare_trajectory_collection, feature_matrix, normalise_features
from hmmcma.BCPA import segment_features
from hmmcma.models import fit_gaussian_hmm


def collection(seconds, x=None, y=None):
    n = len(seconds)
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, float)
    y = np.zeros(n) if y is None else np.asarray(y, float)
    times = pd.DatetimeIndex(pd.Timestamp('2026-01-01') + pd.to_timedelta(seconds, unit='s'), name='timestamp')
    frame = gpd.GeoDataFrame({'animal': ['bird'] * n, 'utm_x': x, 'utm_y': y},
                             geometry=gpd.points_from_xy(np.arange(n), np.zeros(n)),
                             index=times, crs=32632)
    return mpd.TrajectoryCollection(frame, traj_id_col='animal')


def test_twofold_rate_change_and_stable_slow_cadence_are_detected():
    prepared = prepare_trajectory_collection(collection([0, 10, 20, 30, 50, 70, 90]), features=('speed',))
    assert [s.sampling_interval_seconds for s in prepared.sequences] == [10, 20]
    assert [s.row_ids.tolist() for s in prepared.sequences] == [[1, 2, 3], [4, 5, 6]]
    # A sustained slower rate must not be discarded as repeated long gaps.
    prepared = prepare_trajectory_collection(collection([0, 1, 2, 3, 4, 24, 44, 64]), features=('speed',))
    assert [s.sampling_interval_seconds for s in prepared.sequences] == [1, 20]
    assert prepared.sequences[1].row_ids.tolist() == [5, 6, 7]


def test_clock_jitter_and_anchored_tolerance():
    prepared = prepare_trajectory_collection(collection([0, 10, 21, 31, 42]), features=('speed',))
    assert len(prepared.sequences) == 1
    prepared = prepare_trajectory_collection(collection([0, 10, 21, 33, 46, 60]),
                                             features=('speed',), sampling_atol=0, sampling_rtol=.1)
    assert len(prepared.sequences) >= 3


def test_persistence_is_velocity_and_turning_velocity_has_signed_orientation():
    prepared = prepare_trajectory_collection(collection([0, 2, 4, 6, 8],
        x=[0, 2, 4, 4, 2], y=[0, 0, 0, 2, 2]))
    points = prepared.points
    assert np.isnan(points.loc[0, 'speed'])
    assert np.isnan(points.loc[1, 'persistence_velocity'])
    assert points.loc[2, 'persistence_velocity'] == pytest.approx(1)
    assert points.loc[2, 'turning_velocity'] == pytest.approx(0)
    assert points.loc[3, 'persistence_velocity'] == pytest.approx(0, abs=1e-12)
    assert points.loc[3, 'turning_velocity'] == pytest.approx(-1)


def test_acceleration_is_change_in_speed_per_second():
    prepared = prepare_trajectory_collection(collection([0, 2, 4, 6], x=[0, 2, 6, 12]), features=('acceleration',))
    np.testing.assert_allclose(prepared.sequences[0].frame.acceleration, [.5, .5])


def test_gap_features_do_not_leak_into_next_turn_or_acceleration():
    prepared = prepare_trajectory_collection(collection([0, 10, 20, 1000, 1010, 1020],
        x=[0, 1, 2, 100, 100, 100], y=[0, 0, 0, 0, 1, 2]))
    points = prepared.points
    assert points.loc[3, 'sequence_id'] == -1
    assert np.isnan(points.loc[3, 'speed'])
    assert np.isnan(points.loc[4, 'turn_angle'])
    assert np.isnan(points.loc[4, 'acceleration'])
    assert points.loc[5, 'persistence_velocity'] == pytest.approx(.1)
    assert len(prepared.sequences) == 2


def test_invalid_middle_fix_is_a_barrier_and_infinity_is_invalid():
    prepared = prepare_trajectory_collection(collection([0, 10, 20, 30, 40, 50, 60],
        x=[0, 1, 2, np.inf, 4, 5, 6]), features=('speed',))
    assert [s.row_ids.tolist() for s in prepared.sequences] == [[1, 2], [5, 6]]
    assert prepared.points.loc[3:4, 'speed'].isna().all()


def test_duplicate_times_are_barriers_even_if_collection_adapter_preserves_them():
    original = collection([0, 10, 20, 30, 40, 50, 60, 70])
    frame = original.to_point_gdf()
    frame.index = pd.to_datetime(['2026-01-01 00:00:00', '2026-01-01 00:00:10',
        '2026-01-01 00:00:20', '2026-01-01 00:00:20', '2026-01-01 00:00:30',
        '2026-01-01 00:00:40', '2026-01-01 00:00:50', '2026-01-01 00:01:00'])
    class Adapter:
        def to_point_gdf(self): return frame
        def get_traj_id_col(self): return 'animal'
    prepared = prepare_trajectory_collection(Adapter(), features=('speed',))
    assert prepared.points.loc[2:4, 'speed'].isna().all()
    assert [s.row_ids.tolist() for s in prepared.sequences] == [[1], [5, 6, 7]]


def test_zero_steps_do_not_invent_headings_and_missing_is_not_zero():
    prepared = prepare_trajectory_collection(collection([0, 10, 20, 30, 40], x=[0, 1, 1, 2, 3]), features=('turn_angle',))
    assert prepared.points.loc[0:3, 'turn_angle'].isna().all()
    assert prepared.sequences[0].row_ids.tolist() == [4]
    prepared.sequences[0].frame.loc[:, 'turn_angle'] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        feature_matrix(prepared.sequences[0], ('turn_angle',))


def test_direction_threshold_is_configurable():
    prepared = prepare_trajectory_collection(collection([0, 10, 20, 30], x=[0, .1, 2, 4]),
                                             features=('direction',), min_direction_distance=1)
    assert np.isnan(prepared.points.loc[1, 'direction'])
    assert prepared.sequences[0].row_ids.tolist() == [2, 3]


def test_headings_359_and_1_are_close_on_unit_circle():
    headings = np.deg2rad([359, 1])
    prepared = prepare_trajectory_collection(collection([0, 10, 20],
        x=np.r_[0, np.cumsum(np.sin(headings))], y=np.r_[0, np.cumsum(np.cos(headings))]),
        features=('direction',))
    matrix = feature_matrix(prepared.sequences[0], ('direction',))
    assert matrix.shape == (2, 2)
    assert np.linalg.norm(matrix[0] - matrix[1]) < .04


@pytest.mark.parametrize('features', [('distance', 'speed'), ('angular_difference', 'turn_angle'),
    ('speed', 'turn_angle', 'persistence_velocity'), ('persistence_velocity', 'turning_velocity', 'speed'), ('terrain',)])
def test_redundant_and_terrain_features_are_rejected(features):
    with pytest.raises(ValueError, match='[Rr]edundant|already encode|Terrain'):
        normalise_features(features)


def test_segment_descriptors_do_not_depend_on_duration():
    a = segment_features(np.ones((3, 2)), [])[0][2]
    b = segment_features(np.ones((30, 2)), [])[0][2]
    np.testing.assert_allclose(a, b)


def test_hmm_output_runs_and_selected_fit_diagnostics():
    result = HMM(features=('speed',), num_states=1, random_seeds=(0,), n_iter=20).annotate(
        collection([0, 10, 20, 40, 60, 80], x=[0, 1, 2, 4, 6, 8]))
    points = result.trajectory_collection.to_point_gdf()
    assert points.iloc[0].state == -1
    assert points.segment_id.nunique() == 3  # -1 and two separate sequence runs
    assert result.metadata['evaluation']['num_state_runs'] == 2
    assert len(result.metadata['sampling_models']) == 2
    assert not any(c.startswith('_hmmcma_') for c in points)
    for fit in result.metadata['sampling_models']:
        assert fit['selected_seed'] == 0
        assert fit['finite_log_likelihood']
        assert fit['stop_reason'] in ('tolerance', 'iteration_limit', 'likelihood_decrease')
    np.testing.assert_allclose(points.loc[points.state >= 0, 'hmm_posterior_0'], 1)


def test_hmm_seed_validation_and_iteration_limit():
    values = [np.arange(10, dtype=float).reshape(-1, 1)]
    with pytest.raises(ValueError, match='seed'):
        fit_gaussian_hmm(values, random_seeds=())
    _, metadata = fit_gaussian_hmm(values, n_components=1, n_iter=1, random_seeds=(0,))
    assert not metadata['converged']
    assert metadata['stop_reason'] == 'iteration_limit'


def test_hybrid_rules_can_disagree_and_ties_are_deterministic():
    states = np.array([0, 0, 1])
    posterior = np.array([[.51, .49], [.51, .49], [0, 1]])
    soft = BCPAHMM(num_states=2, segment_state_method='posterior_sum')
    hard = BCPAHMM(num_states=2, segment_state_method='majority_vote')
    assert soft._segment_state(states, posterior) == 1
    assert hard._segment_state(states, posterior) == 0
    assert hard._segment_state(np.array([1, 0]), np.ones((2, 2)) / 2) == 0
    assert soft._segment_state(states, np.ones((2, 2)) / 2) == 0


def test_hybrid_retains_raw_labels_and_pelt_segments():
    result = BCPAHMM(features=('speed',), num_states=1, n_iter=10, random_seeds=(0,), penalty=.5).annotate(
        collection(np.arange(12) * 10, x=np.r_[np.arange(6), np.arange(6) * 10 + 6]))
    points = result.trajectory_collection.to_point_gdf()
    assert {'raw_state', 'raw_model_state', 'pelt_segment_id', 'state_run_id',
            'aggregation_method', 'segment_posterior_share_0'} <= set(points)
    assert result.metadata['pelt_jump'] == 1
    assert result.metadata['transition_matrix_scope'].startswith('raw HMM')


def test_pelt_jump_validation():
    with pytest.raises(ValueError, match='jump'):
        BCPA(jump=0)


def test_direction_scaling_preserves_unit_circle_distance_and_summary():
    from hmmcma.preprocessing import fit_feature_scaler
    values = np.array([[.01745, .99985], [-.01745, .99985], [1., 0.]])
    scaler = fit_feature_scaler(values, ('direction_sin', 'direction_cos'))
    np.testing.assert_allclose(scaler.transform(values), values)
    result = HMM(features=('direction',), num_states=1, n_iter=10, random_seeds=(0,)).annotate(
        collection(np.arange(6) * 10, x=[0, 1, 2, 1, 0, 1], y=[0, 1, 2, 3, 4, 5]))
    assert set(result.metadata['state_feature_summary'].columns.get_level_values(0)) == {'direction_sin', 'direction_cos'}


def test_explicit_pelt_configuration_names():
    from hmmcma import SegmentationBuilder, PELTClustering, PELTHMM
    config = SegmentationBuilder().pelt_clustering(states=4, jump=2).states(2).build()
    assert config.to_dict()['method'] == 'pelt_clustering'
    assert isinstance(config.create(), PELTClustering)
    assert config.create().num_clusters == 2
    assert isinstance(SegmentationBuilder().pelt_hmm().build().create(), PELTHMM)


def test_empirical_final_transitions_are_separate_from_raw_hmm():
    result = BCPAHMM(features=('speed',), num_states=1, n_iter=10, random_seeds=(0,)).annotate(
        collection([0, 10, 20, 40, 60]))
    # Four modelled points in two sequences give two empirical transitions, not three.
    np.testing.assert_array_equal(result.metadata['final_label_transition_counts'], [[2]])
    np.testing.assert_allclose(result.metadata['final_label_transition_matrix'], [[1]])


def test_turn_angle_also_wraps_across_north():
    headings = np.deg2rad([359, 1])
    prepared = prepare_trajectory_collection(collection([0, 10, 20],
        x=np.r_[0, np.cumsum(np.sin(headings))], y=np.r_[0, np.cumsum(np.cos(headings))]),
        features=('turn_angle',))
    assert prepared.points.loc[2, 'turn_angle'] == pytest.approx(np.deg2rad(2))


@pytest.mark.parametrize('options', [{'sampling_rtol': -1}, {'sampling_atol': np.nan},
                                    {'max_gap_factor': 0}, {'min_direction_distance': -1}])
def test_sampling_options_are_validated_by_builder_constructors(options):
    with pytest.raises(ValueError, match='must be finite'):
        HMM(**options)


def test_exported_posteriors_follow_ordered_state_mapping():
    model = HMM(features=('speed',), num_states=2, n_iter=30, random_seeds=(0,))
    track = collection(np.arange(25) * 10, x=np.r_[0, np.cumsum(np.r_[np.ones(12), np.ones(12) * 10])])
    prepared = model.prepare(track)
    result = model.annotate(track)
    points = result.trajectory_collection.to_point_gdf()
    fit = result.metadata['sampling_models'][0]
    raw = feature_matrix(prepared.sequences[0], ('speed',))
    scaled = result.metadata['scaler'].transform(raw)
    posterior = fit['model'].predict_proba(scaled)
    order = sorted(fit['model_state_mapping'], key=fit['model_state_mapping'].get)
    exported = points.loc[points.state >= 0, ['hmm_posterior_0', 'hmm_posterior_1']].to_numpy()
    np.testing.assert_allclose(exported, posterior[:, order])
