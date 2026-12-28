"""Numerical and trajectory-boundary checks for movement-specific emissions."""
import itertools

import geopandas as gpd
import movingpandas as mpd
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import gamma, vonmises

from hmmcma import GammaVonMisesHMM, MovementHMM, SegmentationBuilder
from hmmcma.movement_hmm import fit_movement_hmm


def fixed_model():
    model = GammaVonMisesHMM(n_components=2)
    model.n_features = 3
    model.startprob_ = np.array([.6, .4])
    model.transmat_ = np.array([[.9, .1], [.2, .8]])
    model.gamma_shape_ = np.array([2., 5.])
    model.gamma_scale_ = np.array([1., 3.])
    model.turn_mean_ = np.array([np.pi - .01, 0.])
    model.turn_kappa_ = np.array([2., 6.])
    model.zero_probability_ = np.array([.3, .1])
    return model


def test_emissions_match_scipy_and_mask_integrates_out_angle():
    model = fixed_model()
    values = np.array([[2., -np.pi + .01, 1], [0., .8, 0], [3., 1., 0]])
    expected = np.vstack([
        gamma.logpdf(2., model.gamma_shape_, scale=model.gamma_scale_)
        + np.log1p(-model.zero_probability_)
        + vonmises.logpdf(values[0, 1], model.turn_kappa_, loc=model.turn_mean_),
        np.log(model.zero_probability_),
        gamma.logpdf(3., model.gamma_shape_, scale=model.gamma_scale_)
        + np.log1p(-model.zero_probability_),
    ])
    np.testing.assert_allclose(model._compute_log_likelihood(values), expected)
    values[0, 1] += 2 * np.pi
    values[1:, 1] += 123
    np.testing.assert_allclose(model._compute_log_likelihood(values), expected)


def test_forward_posteriors_viterbi_and_sequence_resets_against_enumeration():
    model = fixed_model()
    values = np.array([[1., 3., 1], [8., .2, 1], [12., -.2, 1]])
    emission = model._compute_log_likelihood(values)
    paths = list(itertools.product(range(2), repeat=len(values)))
    scores = [np.log(model.startprob_[path[0]]) + sum(emission[t, s] for t, s in enumerate(path))
              + sum(np.log(model.transmat_[a, b]) for a, b in zip(path[:-1], path[1:])) for path in paths]
    total = logsumexp(scores)
    assert model.score(values) == pytest.approx(total)
    expected = np.zeros((len(values), 2))
    for path, score in zip(paths, scores):
        for t, state in enumerate(path):
            expected[t, state] += np.exp(score - total)
    np.testing.assert_allclose(model.predict_proba(values), expected)
    np.testing.assert_array_equal(model.predict(values), paths[np.argmax(scores)])
    assert model.score(values, [1, 2]) == pytest.approx(model.score(values[:1]) + model.score(values[1:]))


def test_em_recovers_separated_movement_states_and_is_monotone():
    rng = np.random.RandomState(11)
    states = np.tile(np.repeat([0, 1], 100), 4)
    values = np.column_stack([rng.gamma(np.where(states == 0, 2., 8.),
                                      np.where(states == 0, .5, 4.)),
                              rng.vonmises(np.where(states == 0, 2., 0.), 4.)])
    model, diagnostics = fit_movement_hmm([values[:400], values[400:]], 2, 100, (0, 1), zero_inflation=False)
    mapping = np.argsort(np.argsort(model.gamma_shape_ * model.gamma_scale_))
    assert (mapping[model.predict(values, [400, 400])] == states).mean() > .98
    assert np.min(np.diff(diagnostics['log_likelihood_history'])) >= -1e-6
    assert diagnostics['converged']
    assert diagnostics['score'] == pytest.approx(model.score(values, [400, 400]))
    np.testing.assert_allclose(model.predict_proba(values).sum(axis=1), 1.)
    samples, _ = model.sample(20, random_state=0)
    assert samples.shape == (20, 2)
    assert (samples[:, 0] > 0).all()


def test_zero_steps_and_all_missing_turns_have_finite_fits():
    values = np.array([[0., 0., 0], [1., 0., 0], [0., 0., 0], [2., 0., 0]])
    model, _ = fit_movement_hmm([values], 1, 30, (0,))
    assert model.zero_probability_[0] == pytest.approx(.5)
    assert model.turn_kappa_[0] == 0
    assert np.isfinite(model.score(values))
    all_zero = np.zeros((10, 3))
    model, _ = fit_movement_hmm([all_zero], 1, 20, (0,))
    assert model.zero_probability_[0] == 1
    assert model.score(all_zero) == pytest.approx(0.)


def test_each_state_can_learn_zero_mass_without_initial_support_locking():
    rng = np.random.RandomState(5)
    truth = np.tile(np.repeat([0, 1], 100), 3)
    steps = rng.gamma(5., np.where(truth == 0, .2, 10.))
    steps[rng.uniform(size=len(steps)) < .2] = 0.
    values = np.column_stack([steps, np.zeros(len(steps)), np.zeros(len(steps))])
    model, _ = fit_movement_hmm([values], 2, 100, (0, 1))
    mapping = np.argsort(np.argsort(model.gamma_shape_ * model.gamma_scale_))
    assert (mapping[model.predict(values)] == truth).mean() > .95
    assert (model.zero_probability_ > .1).all()


@pytest.mark.parametrize('values,options,match', [
    (np.array([[0., 0.]]), {'zero_inflation': False}, 'positive'),
    (np.array([[-1., 0.]]), {}, 'nonnegative'),
    (np.array([[1., np.nan]]), {}, 'finite'),
    (np.array([[1., 0., .5]]), {}, 'binary'),
    (np.ones((4, 2)), {'random_seeds': ()}, 'seed'),
    (np.ones((4, 2)), {'n_iter': 0}, 'positive'),
])
def test_invalid_inputs_fail_clearly(values, options, match):
    with pytest.raises(ValueError, match=match):
        fit_movement_hmm([values], n_components=1, **options)


def track():
    seconds = [0, 10, 20, 30, 1000, 1010, 1020, 1040, 1060]
    x = [0, 1, 1, 2, 100, 101, 102, 104, 106]
    frame = gpd.GeoDataFrame({'animal': ['bird'] * len(x), 'utm_x': x, 'utm_y': np.zeros(len(x))},
                            geometry=gpd.points_from_xy(x, np.zeros(len(x))),
                            index=pd.DatetimeIndex(pd.Timestamp('2026-01-01')
                                + pd.to_timedelta(seconds, unit='s'), name='timestamp'), crs=32632)
    return mpd.TrajectoryCollection(frame, traj_id_col='animal')


def test_annotation_keeps_stationary_steps_and_resets_turns_at_gaps_and_rates():
    source = track()
    original = source.to_point_gdf().copy()
    model = MovementHMM(num_states=1, n_iter=30, random_seeds=(0,))
    result = model.annotate(source)
    points = result.trajectory_collection.to_point_gdf()
    pd.testing.assert_frame_equal(source.to_point_gdf(), original)
    np.testing.assert_array_equal(points.state, [-1, 0, 0, 0, -1, 0, 0, 0, 0])
    assert points.iloc[[1, 2, 3, 5, 7]].signed_turn_angle.isna().all()
    assert points.iloc[6].signed_turn_angle == pytest.approx(0.)
    assert len(result.metadata['sampling_models']) == 2
    assert result.metadata['scaler'] is None
    assert result.metadata['final_label_transition_counts'].sum() == 4
    np.testing.assert_allclose(points.loc[points.state >= 0, 'hmm_posterior_0'], 1.)
    assert isinstance(SegmentationBuilder().movement_hmm(states=2).build().create(), MovementHMM)


def test_signed_turns_have_both_orientations_and_wrap_at_north():
    headings = np.deg2rad([359, 1, 359])
    x, y = np.r_[0, np.cumsum(np.sin(headings))], np.r_[0, np.cumsum(np.cos(headings))]
    frame = gpd.GeoDataFrame({'animal': ['bird'] * 4, 'utm_x': x, 'utm_y': y},
                            geometry=gpd.points_from_xy(x, y), crs=32632,
                            index=pd.date_range('2026-01-01', periods=4, freq='10s'))
    prepared = MovementHMM().prepare(mpd.TrajectoryCollection(frame, traj_id_col='animal'))
    np.testing.assert_allclose(prepared.points.signed_turn_angle.iloc[2:], np.deg2rad([2, -2]))


def test_annotation_rejects_zero_steps_in_pure_gamma_mode():
    with pytest.raises(ValueError, match='Pure gamma steps must be positive'):
        MovementHMM(num_states=1, zero_inflation=False).annotate(track())
