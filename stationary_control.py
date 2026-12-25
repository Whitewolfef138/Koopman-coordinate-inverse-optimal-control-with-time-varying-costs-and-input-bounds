"""Stationary unicycle expert as a negative control for estimated phase variation.

The expert coefficient is the arithmetic mean of the four original unicycle
coefficients. The estimator selects the degree and regularization on measured
validation trajectories before it evaluates any held-out control or state cost.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS'):
    os.environ.setdefault(env, '1')

import numpy as np

from koopman_revision import experiment as ex
from koopman_revision.systems import SYSTEMS, phase_matrices
from matched_unicycle import inverse, rows, write


def stationary_system():
    mobile = SYSTEMS["mobile"]
    Q = np.mean(mobile.coefficients, axis=0)
    return replace(mobile, coefficients=(tuple(map(tuple, Q)),))


def phase_range(system, states, coefficient):
    """Relative peak-to-peak cost variation with each clean start held fixed."""
    Q = phase_matrices(coefficient, system.horizon)
    z = system.lift(states)
    target = system.lift(np.zeros(system.n))
    profile = (np.einsum("ai,kij,aj->ak", z, Q, z)
               - np.einsum("i,kij,j->k", target, Q, target))
    denominator = np.einsum("ai,ij,aj->a", states, system.coefficients[0], states)
    if np.any(denominator <= 0):
        raise ValueError("A fixed-state probe has zero expert penalty")
    return np.ptp(profile, axis=1)/denominator, profile, denominator


def run(task):
    seed, out, fits = task
    started = perf_counter()
    system = stationary_system()
    root = out / f"seed-{seed}"
    root.mkdir(exist_ok=True, parents=True)
    data = ex.generate(system, seed)
    with np.load(fits / f"seed-{seed}" / "mobile.npz") as original:
        np.testing.assert_array_equal(data.states[:, 0], original["states"][:, 0])
        for group, indices in data.split.items():
            np.testing.assert_array_equal(indices, original[group])
    train, test = data.split["train"], data.split["test"]
    x, u = data.measured_states[train], data.measured_controls[train]
    A, B, stats, model_records = ex._fit_shared_model(system, data, x, u)
    write(root / "dynamics.csv", model_records)
    coefficients, settings, log = {}, {}, []
    for degree in (0, 3):
        coefficient, candidates = inverse(system, data, A, B, degree, equality=False)
        settings[degree] = next(r for r in candidates if r["selected"])
        coefficients[degree] = coefficient
        log.extend(dict(degree=degree, **r) for r in candidates)
    selected = min(settings, key=lambda d: settings[d]["validation_rmse"])
    for item in log:
        item["selected_degree_and_ridge"] = item["degree"] == selected and item["selected"]
    write(root / "selection.csv", log)
    summary = []
    arrays = dict(A=A, B=B, constant=coefficients[0], cubic=coefficients[3],
                  expert=np.asarray(system.coefficients), states=data.states, controls=data.controls,
                  measured_states=data.measured_states, measured_controls=data.measured_controls,
                  selected_degree=selected, **data.split)
    Q = phase_matrices(system.coefficients, system.horizon)
    for degree, coefficient in coefficients.items():
        planner = ex._planner(system, A, B, coefficient, True)
        scores, _, _ = ex._test(system, data, f"PSD degree {degree}", planner, Q,
                                planner.Q, modes=("OL",))
        variation, profile, truth = phase_range(system, data.states[test, 0], coefficient)
        arrays[f"profile_{degree}"] = profile
        arrays["true_start_penalty"] = truth
        for row, case, value in zip(scores, test, variation, strict=True):
            assert row["case"] == case
            row["relative_phase_range"] = value
        write(root / f"test-{degree}.csv", scores)
        completed = [r for r in scores if not r.get("failure")]
        summary.append(dict(seed=seed, degree=degree, selected=degree == selected,
                            dynamics_ridge=stats["model_ridge"], smooth=settings[degree]["smooth"],
                            ridge=settings[degree]["ridge"], validation_rmse=settings[degree]["validation_rmse"],
                            completed=len(completed), stationary=sum(r["stationary_fraction"] == 1 for r in completed),
                            gap_pct=np.mean([r["gap_pct"] for r in completed]),
                            relative_phase_range=np.mean(variation)))
    np.savez_compressed(root / "fit.npz", **arrays)
    write(root / "summary.csv", summary)
    print(f"{seed} selected degree {selected}, {perf_counter()-started:.1f} s", summary, flush=True)


def summarize(out):
    by_seed = [r for seed in ex.SEEDS for r in rows(out / f"seed-{seed}" / "summary.csv")]
    write(out / "seed_means.csv", by_seed)
    summary = []
    for label in ("0", "3", "validation"):
        records = [r for r in by_seed if (r["selected"] == "True" if label == "validation"
                                           else r["degree"] == label)]
        assert len(records) == len(ex.SEEDS)
        aggregate = dict(degree=label, selected_cubic=sum(r["degree"] == "3" for r in records),
                         completed=sum(int(r["completed"]) for r in records),
                         stationary=sum(int(r["stationary"]) for r in records))
        for metric in ("gap_pct", "relative_phase_range", "validation_rmse"):
            values = [float(r[metric]) for r in records]
            aggregate[metric] = np.mean(values)
            aggregate[metric + "_sd"] = np.std(values, ddof=1)
        summary.append(aggregate)
        print(aggregate, flush=True)
    write(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("stationary"))
    parser.add_argument("--fits", type=Path, default=Path("fits"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, [(seed, args.out, args.fits) for seed in ex.SEEDS]))
    summarize(args.out)
