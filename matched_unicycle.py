"""Reproduce the paired unicycle ablations from the five archived training splits.

Run from the package root with a single BLAS thread. The two crossed variants keep
the *entire* already validated inverse fit fixed when swapping the forward map.
All other alternatives retune the two regularization pairs on measured validation
commands. Across noise levels the same error draws are scaled before any fit.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from koopman_revision import experiment as ex, proposed
from koopman_revision.systems import SYSTEMS, phase_matrices


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)


def data_at(z, level):
    plant = SYSTEMS["mobile"]
    system = replace(plant, state_noise=level * plant.state_noise, input_noise=level * plant.input_noise)
    x, u = z["states"], z["controls"]
    xm, um = z["measured_states"], z["measured_controls"]
    if level != 1:
        xm, um = x + level * (xm-x), u + level * (um-u)
    return system, ex.Demonstrations(x, u, xm, um, {k: z[k] for k in ("train", "validation", "test")})


def classify(system, data):
    ids = data.split["train"]
    # Omit the uninformative terminal command. Near means within the
    # classification band plus one componentwise measurement radius.
    u, measured = data.controls[ids, :-1], data.measured_controls[ids, :-1]
    distance = np.asarray(system.bounds) - abs(u)
    true = distance <= 1e-9
    near = (~true) & (distance <= 4 * system.input_noise)
    assigned = abs(measured) >= np.asarray(system.bounds) - 3 * system.input_noise
    correct = assigned & (np.sign(measured) == np.sign(u))
    return dict(n=u.size, active=true.sum(), correct_active=(true & correct).sum(),
                near_interior=near.sum(), correct_near=(near & ~assigned).sum(),
                false_active=(~true & assigned).sum())


def rollout_errors(system, data, A, B):
    ids = data.split["test"]
    x, u = data.states[ids], data.controls[ids]
    free = physical = system.lift(x[:, 0])
    errors = []
    for k in range(system.horizon):
        F = A + np.einsum("ai,ijk->ajk", u[:, k], B)
        free = (F @ free[..., None])[..., 0]
        physical = system.lift((F @ physical[..., None])[..., 0][:, :system.n])
        errors.append([(z[:, :system.n] - x[:, k+1])/system.radius for z in (free, physical)])
    return np.sqrt(np.mean(np.square(errors), axis=(0, 2, 3)))


def dynamics(system, data, method, level, *, validation_only=False):
    ids = data.split["train"]
    x, u = data.measured_states[ids], data.measured_controls[ids]
    X, Y = proposed.snapshots(system.lift, x, u)
    ro, rz = proposed.measurement_radii(system.lift, x, u, system.state_noise,
                                         np.repeat(system.input_noise, system.m), system.bounds)
    # Anchor every data term to the *nominal* successor radius. Only the
    # regressor-to-successor ratio varies between methods. Equivalently, if
    # using the actual radii at level l, use raw ridge lambda/l^2.
    r = rz / level
    t = {"weighted": ro / level, "equal": r, "LS": 0.}[method]
    q = system.lift.dimension
    candidates = []
    ridges = ex.MOBILE_RIDGES
    if validation_only:
        ridges = (*ridges, .3, 1., 3., 10., 30., 100.)
    for ridge in ridges:
        if method == "LS":
            K = np.linalg.solve(X @ X.T + ridge*r*r*np.eye(len(X)), X @ Y.T).T
        else:
            K, _ = proposed.solve_uncertainty_tls(X, Y, t, r, ridge)
        A, B = K[:, :q], K[:, q:].reshape(q, -1, q).transpose(1, 0, 2).copy()
        D = Y - K @ X
        W = np.linalg.solve(r**2*np.eye(q) + t**2 * K @ K.T, D)
        gradient = -2 * W @ X.T - 2 * t**2 * (W @ W.T) @ K + 2 * ridge * K
        info = dict(level=level, estimator=method, model_ridge=ridge, rho_omega=ro, rho_Z=rz,
                    fit_ratio=t/r, gradient_inf=abs(gradient).max(),
                    correction_omega=np.linalg.norm(t**2 * K.T @ W)/ro,
                    correction_Z=np.linalg.norm(r**2 * W)/rz,
                    training_lift_rmse=np.mean(D**2)**.5,
                    validation_rollout=ex._model_validation_nrmse(system, data, A, B))
        candidates.append((info, A, B))
    best = min(candidates, key=lambda a: a[0]["validation_rollout"])
    for item in candidates:
        item[0]["selected"] = item is best
    info, A, B = best
    if not validation_only:
        info["one_step"] = ex.physical_prediction_nrmse(system, data, A, B)
        info["free"], info["physical"] = rollout_errors(system, data, A, B)
    return A, B, [d[0] for d in candidates]


def inverse(system, data, A, B, degree, equality):
    ids = data.split["train"]
    x, u = data.measured_states[ids], data.measured_controls[ids]
    candidates = []
    for smooth, ridge in ((1e-6, 1e-8), (1e-4, 1e-6)):
        # Infinite bounds suppress the signed slack variables in estimation
        # only. The same finite input box is used by all planners.
        limits = np.full(system.m, np.inf) if equality else system.bounds
        coefficient, info = proposed.fit_cost(
            system.lift, A, B, x, u, system.R, limits, manifold=True,
            smooth=smooth, ridge=ridge, **ex._fit_kwargs(system, degree))
        planner = ex._planner(system, A, B, coefficient, True)
        info.update(smooth=smooth, ridge=ridge, validation_rmse=ex._validation_rmse(planner, data))
        candidates.append((info, coefficient))
    best = min(candidates, key=lambda pair: pair[0]["validation_rmse"])
    for row in candidates:
        row[0]["selected"] = row is best
    return best[1], [c[0] for c in candidates]


VARIANTS = {
    # suffix: observation level, estimator, inverse map, forward map, degree, equalities
    "PP": (1, "weighted", "manifold", True, 3, False),
    "LL": (1, "weighted", "lifted", False, 3, False),
    "LP": (1, "weighted", "lifted", True, 3, False),
    "PL": (1, "weighted", "manifold", False, 3, False),
    "constant": (1, "weighted", "manifold", True, 0, False),
    "equality": (1, "weighted", "manifold", True, 3, True),
    "LS": (1, "LS", "manifold", True, 3, False),
    "equal": (1, "equal", "manifold", True, 3, False),
    "3x-weighted": (3, "weighted", "manifold", True, 3, False),
    "3x-LS": (3, "LS", "manifold", True, 3, False),
    "3x-equal": (3, "equal", "manifold", True, 3, False),
}


def run(args, seed):
    label = f"seed-{seed}"
    root = args.output / label
    root.mkdir(exist_ok=True, parents=True)
    source = args.results / label / "mobile"
    z = np.load(args.fits / label / "mobile.npz")
    start = perf_counter()
    datasets = {level: data_at(z, level) for level in (1, 3)}
    for system, data in datasets.values():
        np.testing.assert_array_equal(np.sort(np.concatenate(list(data.split.values()))), np.arange(100))
        assert np.linalg.norm(data.states-data.measured_states, axis=-1).max() <= system.state_noise + 1e-12
        assert np.abs(data.controls-data.measured_controls).max() <= system.input_noise + 1e-12
    write(root / "activity.csv", [dict(level=l, **classify(s, d)) for l, (s, d) in datasets.items()])
    models = {}
    diagnostics = []
    for level, method, *_ in VARIANTS.values():
        if (level, method) in models:
            continue
        system, data = datasets[level]
        A, B, metrics = dynamics(system, data, method, level)
        if level == 1 and method == "weighted":
            np.testing.assert_allclose(z["A"], A, atol=1e-8)
            np.testing.assert_allclose(z["B"], B, atol=1e-8)
            A, B = z["A"], z["B"]
        models[level, method] = A, B
        diagnostics.extend(metrics)
    write(root / "dynamics.csv", diagnostics)
    for name in args.variants:
        level, method, adjoint, physical, degree, equality = VARIANTS[name]
        system, data = datasets[level]
        A, B = models[level, method]
        base = ex.MANIFOLD if adjoint == "manifold" else ex.LIFTED
        file = root / f"{name}.npz"
        if args.reuse:
            with np.load(file) as selected:
                np.testing.assert_allclose(selected["A"], A, atol=1e-8)
                np.testing.assert_allclose(selected["B"], B, atol=1e-8)
                A, B, coefficient = selected["A"], selected["B"], selected["coefficient"]
        else:
            if name in ("PP", "LL", "LP", "PL"):
                coefficient = z[adjoint]
                records = [dict(smooth=r["smooth"], ridge=r["ridge"],
                                validation_rmse=r["validation_control_rmse"], selected=r["selected"],
                                **{k: v for k, v in r.items() if k.startswith("ioc_")})
                           for r in rows(source / "fit.csv") if r["method"] == base]
            else:
                coefficient, records = inverse(system, data, A, B, degree, equality)
            write(root / f"{name}-fit.csv", records)
            np.savez_compressed(file, A=A, B=B, coefficient=coefficient)
        planner = ex._planner(system, A, B, coefficient, physical)
        for mode in args.modes:
            if name in ("PP", "LL"):
                scores = [dict(r, method=name) for r in rows(source / "scores.csv")
                          if r["method"] == base and r["mode"] == mode]
            else:
                Q = phase_matrices(system.coefficients, system.horizon)
                scores, _, _ = ex._test(system, data, name, planner, Q, planner.Q, modes=(mode,))
            assert [int(r["case"]) for r in scores] == data.split["test"].tolist()
            write(root / f"{name}-{mode}.csv", scores)
            print(seed, name, mode, f"{perf_counter()-start:.1f}s", flush=True)


def ridge_check(args):
    """Expand only the dynamics validation grid. Do not execute or score test predictions."""
    records = []
    for seed in args.seeds:
        with np.load(args.fits / f"seed-{seed}" / "mobile.npz") as z:
            for level in (1, 3):
                system, data = data_at(z, level)
                for method in ("weighted", "equal", "LS"):
                    _, _, candidates = dynamics(system, data, method, level, validation_only=True)
                    best = next(row for row in candidates if row["selected"])
                    print(seed, level, method, best["model_ridge"], best["validation_rollout"])
                    records.extend(dict(seed=seed, **r) for r in candidates)
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "ridge_validation_only.csv", records)


def summarize(output):
    """Report unfiltered, paired case means, using equal weights across the five seeds."""
    all_means, all_dynamics, by_seed, activity, degrees = [], [], [], [], []
    paired = []
    scores_to_average = ("gap_pct", "control_rmse", "q_value_nrmse", "position_error", "bound_fraction")

    def selected(path):
        result = [r for r in rows(path) if r["selected"] == "True"]
        assert len(result) == 1
        return result[0]

    for seed in ex.SEEDS:
        root = output / f"seed-{seed}"
        activity.extend(dict(seed=seed, **r) for r in rows(root / "activity.csv"))
        all_dynamics.extend(dict(seed=seed, **r) for r in rows(root / "dynamics.csv") if r["selected"] == "True")
        candidates = {"constant": selected(root / "constant-fit.csv"), "PP": selected(root / "PP-fit.csv")}
        degree_name = min(candidates, key=lambda a: float(candidates[a]["validation_rmse"]))
        degrees.append(dict(seed=seed, validation_constant=candidates["constant"]["validation_rmse"],
                            validation_cubic=candidates["PP"]["validation_rmse"],
                            selected_degree=VARIANTS[degree_name][4]))
        # Verify that a forward swap cannot change the fitted model or penalty.
        for matched, crossed in (("PP", "PL"), ("LL", "LP")):
            with np.load(root / f"{matched}.npz") as a, np.load(root / f"{crossed}.npz") as b:
                for key in ("A", "B", "coefficient"):
                    np.testing.assert_array_equal(a[key], b[key])
        reference = rows(root / "PP-OL.csv")
        for mode in ex.MODES:
            gaps = {}
            for name in [*VARIANTS, "validation_degree"]:
                effective = degree_name if name == "validation_degree" else name
                scores = root / f"{effective}-{mode}.csv"
                if not scores.exists():
                    continue
                result = rows(scores)
                assert len(result) == 15
                assert len({r["case"] for r in result}) == 15
                assert [r["case"] for r in result] == [r["case"] for r in reference]
                assert all(r["method"] == effective and r["mode"] == mode for r in result)
                assert all(not r.get("failure") for r in result), "Check completion before pooling!"
                assert all(np.isfinite(float(r[key])) for r in result for key in scores_to_average)
                if name in ("PP", "LP"):
                    gaps[name] = np.array([float(r["gap_pct"]) for r in result])
                fit = selected(root / f"{effective}-fit.csv")
                record = dict(seed=seed, mode=mode, method=name,
                              stationarity=sum(float(r["stationary_fraction"]) == 1 for r in result),
                              count=len(result), status=fit["ioc_status"],
                              ridge=fit["ridge"], validation_fit=fit["validation_rmse"])
                for key in scores_to_average:
                    record[key] = np.mean([float(r[key]) for r in result])
                by_seed.append(record)
            # The case order was checked against the same reference above.
            if "PP" in gaps and "LP" in gaps:
                pp, lp = gaps["PP"], gaps["LP"]
                negative = np.flatnonzero(lp < 0)
                paired.append(dict(
                    mode=mode, seed=seed, starts=len(pp), pp_lower=int(sum(pp < lp)),
                    pp_mean_gap_pct=pp.mean(), lp_mean_gap_pct=lp.mean(),
                    pp_lower_mean=bool(pp.mean() < lp.mean()),
                    lp_below_reference=len(negative),
                    lp_negative_cases=" ".join(reference[i]["case"] for i in negative),
                    lp_negative_gaps_pct=" ".join(str(lp[i]) for i in negative),
                    mean_pp_minus_lp_on_nonnegative_lp_pct_points=(pp - lp)[lp >= 0].mean() if any(lp >= 0) else ""))

    if paired:
        write(output / "paired_adjoints.csv", paired)
        for mode in ex.MODES:
            group = [r for r in paired if r["mode"] == mode]
            if group:
                print(f"{mode} P/P lower than L/P on {sum(r['pp_lower'] for r in group)}"
                      f"/{sum(r['starts'] for r in group)} starts and "
                      f"{sum(r['pp_lower_mean'] for r in group)}/{len(group)} seed means")
    for mode in ex.MODES:
        for name in [*VARIANTS, "validation_degree"]:
            items = [r for r in by_seed if r["mode"] == mode and r["method"] == name]
            if len(items) != len(ex.SEEDS):
                continue
            record = dict(mode=mode, method=name, stationary=sum(r["stationarity"] for r in items),
                          count=sum(r["count"] for r in items))
            for key in scores_to_average:
                values = [r[key] for r in items]
                record[key] = np.mean(values)
                record[key+"_sd"] = np.std(values, ddof=1)
            all_means.append(record)
            print(f"{mode} {name:>20} {record['gap_pct']:.6g} +/- {record['gap_pct_sd']:.6g} "
                  f"({record['stationary']}/{record['count']} stationary)")
    write(output / "summary.csv", all_means)
    write(output / "seed_means.csv", by_seed)
    write(output / "degree.csv", degrees)
    write(output / "activity.csv", activity)
    write(output / "dynamics.csv", all_dynamics)
    for level in ("1", "3"):
        subset = [r for r in activity if r["level"] == level]
        print(level, "activity", {k:sum(int(r[k]) for r in subset) for k in subset[0] if k not in ("seed","level")})
        for method in ("weighted", "equal", "LS"):
            subset = [r for r in all_dynamics if r["level"] == level and r["estimator"] == method]
            assert len(subset) == len(ex.SEEDS)
            print(level, method, "ridges", [float(r["model_ridge"]) for r in subset],
                  {k: f"{np.mean([float(r[k]) for r in subset]):.5g}"
                   for k in ("one_step", "free", "physical", "training_lift_rmse", "correction_omega", "correction_Z")},
                  "max_gradient", max(float(r["gradient_inf"]) for r in subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=Path("fits"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("matched"))
    parser.add_argument("--seeds", nargs="+", type=int, default=ex.SEEDS)
    parser.add_argument("--modes", nargs="+", choices=ex.MODES, default=["OL"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--reuse", action="store_true", help="Reuse selected inverse fits from a previous run.")
    parser.add_argument("--summarize", action="store_true", help="Summarize existing results without rerunning fits.")
    parser.add_argument("--ridge-check", action="store_true", help="Record a separate validation-only dynamics sweep.")
    args = parser.parse_args()
    if args.ridge_check:
        ridge_check(args)
    elif args.summarize:
        summarize(args.output)
    else:
        for seed in args.seeds:
            run(args, seed)
