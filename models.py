"""Gaussian HMM fits with selected-fit diagnostics and separate cadence models."""
from __future__ import annotations

from time import perf_counter

import numpy as np
try:
    from .preprocessing import fit_feature_scaler
except ImportError:  # Repository-root imports.
    from preprocessing import fit_feature_scaler


def converged_cleanly(model) -> bool:
    history = np.asarray(model.monitor_.history)
    return (len(history) > 1 and np.isfinite(history).all()
            and bool(np.all(np.diff(history) >= -np.sqrt(np.finfo(float).eps)))
            and 0 <= history[-1] - history[-2] < model.tol)


def fit_gaussian_hmm(arrays, n_components=3, n_iter=500, random_seeds=range(10)):
    """Select finite highest-likelihood fit; diagnostics describe that fit only."""
    from hmmlearn.hmm import GaussianHMM
    from hmmlearn.base import ConvergenceMonitor

    class ProgressMonitor(ConvergenceMonitor):
        def report(self, log_prob):
            super().report(log_prob)
            print(f"[HMM] seed={seed} iteration={self.iter}/{n_iter} "
                  f"log_likelihood={log_prob:.6f} elapsed={perf_counter() - seed_start:.2f}s",
                  flush=True)
    if not arrays:
        raise ValueError("No valid trajectory sequences are available for HMM fitting.")
    stacked = np.vstack(arrays)
    if not np.isfinite(stacked).all():
        raise ValueError("HMM observations must be finite.")
    if len(stacked) < n_components:
        raise ValueError("n_components cannot exceed the number of prepared observations.")
    if n_iter < 1:
        raise ValueError("n_iter must be positive.")
    seeds = tuple(random_seeds)
    if not seeds:
        raise ValueError("At least one random seed is required.")
    lengths = [len(a) for a in arrays]
    best_model, best_score, best_seed = None, -np.inf, None
    failures = []
    for seed in seeds:
        seed_start = perf_counter()
        print(f"[HMM] seed={seed} fit starting: observations={len(stacked)} "
              f"sequences={len(lengths)} states={n_components} max_iterations={n_iter}", flush=True)
        model = GaussianHMM(n_components=n_components, covariance_type="diag", n_iter=n_iter,
                            tol=1e-3, min_covar=1e-2, random_state=seed)
        model.monitor_ = ProgressMonitor(model.tol, model.n_iter, False)
        try:
            model.fit(stacked, lengths)
            print(f"[HMM] seed={seed} fit finished; scoring starting", flush=True)
            score = model.score(stacked, lengths)
            print(f"[HMM] seed={seed} score={score:.6f} total={perf_counter() - seed_start:.2f}s", flush=True)
            if not np.isfinite(score) or not np.isfinite(model.transmat_).all():
                raise ValueError("Non-finite likelihood or transition matrix.")
            if score > best_score:
                best_model, best_score, best_seed = model, score, seed
        except (ValueError, FloatingPointError) as exc:
            print(f"[HMM] seed={seed} failed: {exc}", flush=True)
            failures.append({"seed": seed, "error": str(exc)})
    if best_model is None:
        raise ValueError(f"No finite HMM fit found: {failures}")
    history = list(best_model.monitor_.history)
    converged = converged_cleanly(best_model)
    reason = ("tolerance" if converged else "iteration_limit" if best_model.monitor_.iter >= n_iter
              else "likelihood_decrease")
    print(f"[HMM] selected seed={best_seed}; decoding training states", flush=True)
    states = best_model.predict(stacked, lengths)
    counts = np.bincount(states, minlength=n_components)
    return best_model, {"score": float(best_score), "converged": bool(converged),
                        "selected_seed": best_seed, "iterations": best_model.monitor_.iter,
                        "stop_reason": reason, "finite_log_likelihood": True,
                        "log_likelihood_history": history, "state_observation_counts": counts.tolist(),
                        "unvisited_states": np.flatnonzero(counts == 0).tolist(),
                        "failed_candidates": failures}


def fit_sampling_models(arrays, sequences, n_components, n_iter, random_seeds,
                        scale=True, sampling_rtol=0.1, sampling_atol=1.0,
                        ordering_index=0, feature_names=(), sampling_model_scope="by_rate",
                        fit_function=None):
    """Fit independent transition/emission models for different sampling rates.

    Scaling is global over modelled observations. States are ordered by one
    movement dimension within each rate, not assigned biological meanings.
    Tiny rate groups with fewer observations than states remain unmodelled.
    """
    if not arrays:
        raise ValueError("No feature-complete trajectory sequences are available.")
    fit_function = fit_gaussian_hmm if fit_function is None else fit_function
    print(f"[HMM] scaling {sum(map(len, arrays))} observations in {len(arrays)} sequences", flush=True)
    scaler = fit_feature_scaler(np.vstack(arrays), feature_names) if scale else None
    transformed = [scaler.transform(a) if scaler is not None else a for a in arrays]
    if sampling_model_scope not in {"shared", "by_rate"}:
        raise ValueError("sampling_model_scope must be 'shared' or 'by_rate'.")
    groups = []
    for index in sorted(range(len(sequences)), key=lambda i: sequences[i].sampling_interval_seconds or 0):
        cadence = sequences[index].sampling_interval_seconds or 0.0
        if not groups or abs(cadence - groups[-1][0]) > sampling_atol + sampling_rtol * groups[-1][0]:
            groups.append((cadence, []))
        groups[-1][1].append(index)
    if sampling_model_scope == "shared":
        cadence = float(np.median([s.sampling_interval_seconds or 0 for s in sequences]))
        groups = [(cadence, list(range(len(sequences))))]
    print(f"[HMM] scaling finished; sampling_groups={len(groups)} scope={sampling_model_scope}", flush=True)
    fits, records = {}, []
    for group_id, (cadence, indices) in enumerate(groups):
        values = [transformed[i] for i in indices]
        record = {"sampling_group_id": group_id, "interval_seconds": cadence,
                  "sequence_indices": indices, "num_observations": sum(map(len, values))}
        group_start = perf_counter()
        print(f"[HMM] group={group_id + 1}/{len(groups)} cadence={cadence:g}s "
              f"observations={record['num_observations']} sequences={len(values)}", flush=True)
        if record["num_observations"] < n_components:
            record["status"] = "insufficient_observations"
            records.append(record)
            continue
        if n_components > 1 and not any(len(a) > 1 for a in values):
            record["status"] = "insufficient_transitions"
            records.append(record)
            continue
        try:
            model, diagnostics = fit_function(values, n_components, n_iter, random_seeds)
        except ValueError as exc:
            record.update(status="failed", error=str(exc))
            records.append(record)
            continue
        print(f"[HMM] group={group_id + 1} fit finished; state ordering starting", flush=True)
        states = model.predict(np.vstack(values), [len(a) for a in values])
        ordered_values = np.vstack(values)[:, ordering_index]
        centres = [float(ordered_values[states == s].mean()) if np.any(states == s) else float("inf")
                   for s in range(n_components)]
        order = np.argsort(centres, kind="stable")
        mapping = {int(old): int(new) for new, old in enumerate(order)}
        for i in indices:
            fits[i] = (model, transformed[i], mapping, group_id)
        record.update(status="ok", model=model, model_state_mapping=mapping,
                      state_values=centres, transition_matrix_raw=model.transmat_.copy(),
                      transition_matrix_ordered=model.transmat_[np.ix_(order, order)].copy(), **diagnostics)
        records.append(record)
        print(f"[HMM] group={group_id + 1} finished in {perf_counter() - group_start:.2f}s", flush=True)
    if not fits:
        raise ValueError("No sampling-rate group has enough observations for the requested state count.")
    return fits, {"sampling_models": records, "scaler": scaler, "sampling_model_scope": sampling_model_scope,
                  "transition_matrix_scope": "raw HMM observations within each sampling-rate group",
                  "converged": all(r.get("converged", False) for r in records if r["status"] == "ok")}
