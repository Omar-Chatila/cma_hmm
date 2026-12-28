"""Gamma step lengths and circular von Mises turns with HMM inference.

The low-level estimator accepts finite arrays with columns [step, turn] or
[step, turn, turn_observed]. The optional binary mask marginalizes undefined
turns; its placeholder angle is ignored. Angles are signed radians, steps are
nonnegative metres. Exact zeros use a point mass when zero_inflation=True.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from hmmlearn.base import BaseHMM
from scipy.optimize import brentq
from scipy.special import digamma, gammaln, i0e, i1e
from sklearn.utils import check_random_state

try:
    from .models import converged_cleanly, fit_sampling_models
    from .preprocessing import Feature, prepare_trajectory_collection
    from .state_annotation import HMM
except ImportError:  # Repository-root imports.
    from models import converged_cleanly, fit_sampling_models
    from preprocessing import Feature, prepare_trajectory_collection
    from state_annotation import HMM


class GammaVonMisesHMM(BaseHMM):
    """Baum–Welch estimator with conditionally independent step and turn.

    State-specific gamma shape/scale and von Mises mean/concentration are
    maximum-likelihood updates. Shape is constrained to [1e-3, 1e4], kappa to
    [0, 1e3], and scale to at least 1e-12 to limit degenerate emissions.
    ``lengths`` resets the chain between independent sequences. Missing angles
    require the explicit third-column mask, rather than an invented heading.
    """

    def __init__(self, n_components=3, n_iter=500, tol=1e-3,
                 random_state=None, zero_inflation=True):
        super().__init__(n_components=n_components, n_iter=n_iter, tol=tol,
                         random_state=random_state, params="ste", init_params="ste",
                         implementation="log")
        self.zero_inflation = zero_inflation

    def _get_n_fit_scalars_per_param(self):
        k = self.n_components
        return {"s": k - 1, "t": k * (k - 1), "e": k * (4 + int(self.zero_inflation))}

    def _validate_observations(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] not in (2, 3) or not len(X):
            raise ValueError("Movement observations require two or three columns and at least one row.")
        if not np.isfinite(X).all() or np.any(X[:, 0] < 0):
            raise ValueError("Movement observations must be finite with nonnegative step lengths.")
        if X.shape[1] == 3 and not np.isin(X[:, 2], [0, 1]).all():
            raise ValueError("turn_observed must be a binary mask.")
        if not self.zero_inflation and np.any(X[:, 0] == 0):
            raise ValueError("Pure gamma steps must be positive; enable zero_inflation for exact zeros.")
        return X

    def _init(self, X, lengths=None):
        self._validate_observations(X)
        if self.n_components < 1 or self.n_iter < 1 or self.tol <= 0:
            raise ValueError("n_components, n_iter and tol must be positive.")
        super()._init(X, lengths)
        rng = check_random_state(self.random_state)
        k = self.n_components
        self.startprob_ = np.full(k, 1 / k)
        self.transmat_ = .9 * np.eye(k) + .1 / k
        self.gamma_shape_ = np.ones(k)
        positive = X[X[:, 0] > 0, 0]
        self.gamma_scale_ = np.full(k, positive.mean() if len(positive) else 1.)
        self.turn_mean_ = np.zeros(k)
        self.turn_kappa_ = np.zeros(k)
        self.zero_probability_ = np.zeros(k)
        # Distinct speed strata, perturbed by seed, avoid identical emissions.
        spread = np.std(np.log1p(X[:, 0]))
        order = np.argsort(np.log1p(X[:, 0]) + rng.normal(0, .25 * max(spread, .1), len(X)))
        weights = np.zeros((len(X), k))
        for state, indices in enumerate(np.array_split(order, k)):
            weights[indices, state] = 1
        stats = self._initialize_sufficient_statistics()
        self._accumulate_emissions(stats, X, weights)
        self._update_emissions(stats)
        if self.zero_inflation and 0 < len(positive) < len(X):
            # Interior starts let every state learn both zero and positive
            # steps. Exact 0/1 starts otherwise lock emission support in EM.
            self.zero_probability_ = np.clip(self.zero_probability_, .01, .99)

    def _check(self):
        super()._check()
        for name in ("gamma_shape_", "gamma_scale_", "turn_mean_", "turn_kappa_", "zero_probability_"):
            value = np.asarray(getattr(self, name))
            if value.shape != (self.n_components,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid emission parameter {name}.")
        if (np.any(self.gamma_shape_ <= 0) or np.any(self.gamma_scale_ <= 0)
                or np.any(self.turn_kappa_ < 0) or np.any(self.zero_probability_ < 0)
                or np.any(self.zero_probability_ > 1)):
            raise ValueError("Emission parameters are outside their support.")

    def _compute_log_likelihood(self, X):
        X = self._validate_observations(X)
        steps = X[:, 0]
        positive = steps > 0
        result = np.full((len(X), self.n_components), -np.inf)
        shape, scale, pzero = self.gamma_shape_, self.gamma_scale_, self.zero_probability_
        with np.errstate(divide="ignore"):
            result[positive] = ((shape - 1) * np.log(steps[positive, None])
                                - steps[positive, None] / scale - gammaln(shape)
                                - shape * np.log(scale) + np.log1p(-pzero))
            if self.zero_inflation:
                result[~positive] = np.log(pzero)
        observed = X[:, 2].astype(bool) if X.shape[1] == 3 else np.ones(len(X), dtype=bool)
        kappa = self.turn_kappa_
        result[observed] += (kappa * (np.cos(X[observed, 1, None] - self.turn_mean_) - 1)
                             - np.log(2 * np.pi) - np.log(i0e(kappa)))
        return result

    def _initialize_sufficient_statistics(self):
        stats = super()._initialize_sufficient_statistics()
        for name in ("weight", "positive_weight", "step", "log_step", "angle_weight", "cos", "sin"):
            stats[name] = np.zeros(self.n_components)
        return stats

    def _accumulate_emissions(self, stats, X, posteriors):
        positive = X[:, 0] > 0
        observed = X[:, 2].astype(bool) if X.shape[1] == 3 else np.ones(len(X), dtype=bool)
        stats["weight"] += posteriors.sum(axis=0)
        stats["positive_weight"] += posteriors[positive].sum(axis=0)
        stats["step"] += posteriors[positive].T @ X[positive, 0]
        stats["log_step"] += posteriors[positive].T @ np.log(X[positive, 0])
        stats["angle_weight"] += posteriors[observed].sum(axis=0)
        stats["cos"] += posteriors[observed].T @ np.cos(X[observed, 1])
        stats["sin"] += posteriors[observed].T @ np.sin(X[observed, 1])

    def _accumulate_sufficient_statistics(self, stats, X, lattice, posteriors, fwdlattice, bwdlattice):
        super()._accumulate_sufficient_statistics(stats, X, lattice, posteriors, fwdlattice, bwdlattice)
        self._accumulate_emissions(stats, X, posteriors)

    def _update_emissions(self, stats):
        for state in range(self.n_components):
            weight, positive = stats["weight"][state], stats["positive_weight"][state]
            if weight > 1e-12 and self.zero_inflation:
                self.zero_probability_[state] = np.clip(1 - positive / weight, 0, 1)
            if positive > 1e-12:
                mean = stats["step"][state] / positive
                delta = max(0., np.log(mean) - stats["log_step"][state] / positive)
                def equation(shape):
                    return np.log(shape) - digamma(shape) - delta
                lo, hi = 1e-3, 1e4
                shape = (hi if equation(hi) >= 0 else lo if equation(lo) <= 0
                         else brentq(equation, lo, hi))
                self.gamma_shape_[state] = shape
                self.gamma_scale_[state] = max(mean / shape, 1e-12)
            angle_weight = stats["angle_weight"][state]
            if angle_weight > 1e-12:
                cosine, sine = stats["cos"][state], stats["sin"][state]
                resultant = np.clip(np.hypot(cosine, sine) / angle_weight, 0, 1)
                self.turn_mean_[state] = np.arctan2(sine, cosine)
                self.turn_kappa_[state] = (0. if resultant < 1e-12 else 1e3
                    if resultant >= i1e(1e3) / i0e(1e3) else brentq(
                        lambda value: i1e(value) / i0e(value) - resultant, 0, 1e3))

    def _do_mstep(self, stats):
        # Retain an unidentified transition row when there is no posterior mass.
        old_trans = self.transmat_.copy()
        super()._do_mstep(stats)
        empty = self.transmat_.sum(axis=1) == 0
        self.transmat_[empty] = old_trans[empty]
        self._update_emissions(stats)

    def _generate_sample_from_state(self, state, random_state=None):
        rng = check_random_state(random_state)
        zero = self.zero_inflation and rng.uniform() < self.zero_probability_[state]
        step = 0. if zero else rng.gamma(self.gamma_shape_[state], self.gamma_scale_[state])
        turn = rng.vonmises(self.turn_mean_[state], self.turn_kappa_[state])
        return np.array([step, turn, 1.]) if self.n_features == 3 else np.array([step, turn])


def fit_movement_hmm(arrays, n_components=3, n_iter=500, random_seeds=range(10), *, zero_inflation=True):
    """Return the finite highest-likelihood candidate and selected-fit diagnostics."""
    if not arrays or any(len(a) == 0 for a in arrays):
        raise ValueError("No valid movement sequences are available.")
    values = np.vstack(arrays)
    if n_components < 1 or len(values) < n_components or n_iter < 1:
        raise ValueError("Require positive states/iterations and at least one observation per state.")
    seeds = tuple(random_seeds)
    if not seeds:
        raise ValueError("At least one random seed is required.")
    lengths = [len(a) for a in arrays]
    best_model, best_score, selected_seed = None, -np.inf, None
    failures, candidates = [], []
    for seed in seeds:
        model = GammaVonMisesHMM(n_components, n_iter, random_state=seed, zero_inflation=zero_inflation)
        try:
            model.fit(values, lengths)
            score = float(model.score(values, lengths))
            model._check()
            if not np.isfinite(score):
                raise ValueError("Non-finite movement likelihood.")
            candidates.append({"seed": seed, "score": score, "converged": converged_cleanly(model)})
            if score > best_score:
                best_model, best_score, selected_seed = model, score, seed
        except (ValueError, FloatingPointError) as exc:
            failures.append({"seed": seed, "error": str(exc)})
    if best_model is None:
        raise ValueError(f"No finite movement HMM fit found: {failures}")
    counts = np.bincount(best_model.predict(values, lengths), minlength=n_components)
    converged = converged_cleanly(best_model)
    return best_model, {
        "score": best_score, "converged": converged, "selected_seed": selected_seed,
        "iterations": best_model.monitor_.iter,
        "stop_reason": "tolerance" if converged else "iteration_limit"
            if best_model.monitor_.iter >= n_iter else "likelihood_decrease",
        "finite_log_likelihood": True, "log_likelihood_history": list(best_model.monitor_.history),
        "state_observation_counts": counts.tolist(), "unvisited_states": np.flatnonzero(counts == 0).tolist(),
        "failed_candidates": failures, "candidates": candidates,
        "emission_parameters": {
            "gamma_shape": best_model.gamma_shape_.tolist(), "gamma_scale_metres": best_model.gamma_scale_.tolist(),
            "gamma_mean_metres": (best_model.gamma_shape_ * best_model.gamma_scale_).tolist(),
            "turn_mean_radians": best_model.turn_mean_.tolist(), "turn_kappa": best_model.turn_kappa_.tolist(),
            "zero_probability": best_model.zero_probability_.tolist()},
    }


class MovementHMM(HMM):
    """Annotate a collection with gamma steps and signed von Mises turns.

    Uses the shared projected-coordinate/cadence/gap preparation. The first
    step in each block has no turn; stationary or sub-threshold headings also
    yield missing turns. These angles are integrated out (likelihood factor
    one), while their step lengths still inform the states. The initial fix
    stays unmodelled. Parameters and transitions are separate by rate unless
    ``sampling_model_scope='shared'`` is explicitly requested.
    """

    def __init__(self, num_states=3, n_iter=500, random_seeds=range(10),
                 zero_inflation=True, max_gap_factor=5., sampling_rtol=.1,
                 sampling_atol=1., min_direction_distance=0.,
                 sampling_interval_seconds=None, sampling_model_scope="by_rate"):
        super().__init__(features=(Feature.DISTANCE, Feature.SIGNED_TURN_ANGLE),
                         num_states=num_states, scale=False, n_iter=n_iter, random_seeds=random_seeds,
                         max_gap_factor=max_gap_factor, sampling_rtol=sampling_rtol, sampling_atol=sampling_atol,
                         min_direction_distance=min_direction_distance,
                         sampling_interval_seconds=sampling_interval_seconds,
                         sampling_model_scope=sampling_model_scope)
        self.zero_inflation = zero_inflation

    def prepare(self, trajectory_collection):
        prepared = prepare_trajectory_collection(
            trajectory_collection, features=(Feature.DISTANCE,), max_gap_factor=self.max_gap_factor,
            sampling_rtol=self.sampling_rtol, sampling_atol=self.sampling_atol,
            min_direction_distance=self.min_direction_distance,
            sampling_interval_seconds=self.sampling_interval_seconds)
        prepared.metadata["model_features"] = ("distance", "signed_turn_angle")
        prepared.metadata["missing_turn_policy"] = "marginalize; retain observed step"
        return prepared

    def observation_arrays(self, prepared):
        arrays = []
        for sequence in prepared.sequences:
            step = sequence.frame["distance"].to_numpy(float)
            if not self.zero_inflation and np.any(step == 0):
                raise ValueError("Pure gamma steps must be positive; enable zero_inflation for exact zeros.")
            turn = sequence.frame["signed_turn_angle"].to_numpy(float)
            arrays.append(np.column_stack([step, np.nan_to_num(turn, nan=0.), np.isfinite(turn)]))
        return arrays

    def fit_models(self, arrays, sequences):
        fitter = partial(fit_movement_hmm, zero_inflation=self.zero_inflation)
        fits, metadata = fit_sampling_models(
            arrays, sequences, self.num_states, self.n_iter, self.random_seeds,
            scale=False, sampling_rtol=self.sampling_rtol, sampling_atol=self.sampling_atol,
            sampling_model_scope=self.sampling_model_scope, fit_function=fitter)
        metadata.update(emission_family="gamma_von_mises", zero_inflation=self.zero_inflation,
                        conditional_emission_independence=True, missing_turn_policy="marginalize",
                        observation_columns=("distance", "signed_turn_angle", "turn_observed"))
        return fits, metadata
