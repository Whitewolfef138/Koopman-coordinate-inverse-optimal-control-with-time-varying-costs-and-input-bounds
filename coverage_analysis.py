"""Reproduce the paired comparisons, noiseless checks and figures from the study.

Run python coverage_analysis.py from the package root. The script reads result
records and never refits a model for the cross-seed comparisons. The noiseless
check is computed from scratch. Use --tasks to run selected steps only.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from koopman_revision.control import central_planner, execute
from koopman_revision.experiment import (
    ANNEALED, CENTRAL, FERNANDEZ, JABBARI, LIFTED, MANIFOLD, MODES, SEED, SEEDS,
    _planner, generate,
)
from koopman_revision.proposed import fit_cost, fit_dynamics, snapshots
from koopman_revision.systems import BILINEAR_A, BILINEAR_B, SYSTEMS, phase_matrices


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_rows(directory, seed, system, filename):
    with (directory / f"seed-{seed}" / system / f"{filename}.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        return [dict(row, seed=seed, system=system) for row in csv.DictReader(stream)]


def complete(row):
    return not row["failure"] and np.isfinite(float(row["gap_pct"]))


def stationary(row):
    return complete(row) and float(row["stationary_fraction"]) == 1.


def gap(row):
    return float(row["gap_pct"])


def summarize(rows, label, left, right, mode, system):
    """Report a paired difference in percentage points, conditioning jointly."""
    rows = [r for r in rows if r["mode"] == mode and r["system"] == system]
    pairs = []
    for subset, keep in [("completed", complete), ("stationary", stationary)]:
        for seed in SEEDS:
            def cases(method):
                return {int(r["case"]): gap(r) for r in rows
                        if r["method"] == method and keep(r) and r["seed"] == seed}

            a, b = cases(left), cases(right)
            common = sorted(a.keys() & b.keys())
            if not common:
                continue
            lmean = np.mean([a[i] for i in common])
            rmean = np.mean([b[i] for i in common])
            pairs.append(dict(system=system, mode=mode, comparison=label, subset=subset,
                              seed=seed, n=len(common), left=left, right=right,
                              left_gap=lmean, right_gap=rmean, right_minus_left=rmean-lmean,
                              case_ids=" ".join(map(str, common))))
        group = [r for r in pairs if r["subset"] == subset]
        if group:
            print(system, mode, label, subset, "n", sum(r["n"] for r in group),
                  "mean of seed means (L, R, R-L)", *[np.mean([r[key] for r in group])
                  for key in ("left_gap", "right_gap", "right_minus_left")],
                  "median difference", np.median([r["right_minus_left"] for r in group]))
    return pairs


def coverage_summary(results, out):
    rows = [r for system in SYSTEMS for seed in SEEDS
            for r in read_rows(results, seed, system, "scores")]
    ablation = [r for system in ("linear", "drone") for seed in SEEDS
                for r in read_rows(results, seed, system, "ablation")]
    counts = []
    for records in [rows, ablation]:
        keys = sorted({(r["system"], r["mode"], r["method"]) for r in records})
        for system, mode, method in keys:
            sel = [r for r in records if (r["system"], r["mode"], r["method"]) ==
                   (system, mode, method)]
            valid = [r for r in sel if complete(r)]
            better = [r for r in valid if gap(r) < 0.]
            pose = sum(float(r["position_error"]) <= .05 and
                       float(r["attitude_error"]) <= np.deg2rad(5) for r in valid
                       if r["position_error"] and r["attitude_error"])
            counts.append(dict(
                system=system, mode=mode, method=method, attempts=len(sel), completed=len(valid),
                stationary=sum(stationary(r) for r in sel),
                complete_off_tolerance=sum(not stationary(r) for r in valid),
                incomplete=len(sel) - len(valid), below_ref=len(better),
                minimum_gap=min(map(gap, valid), default=""),
                mean_negative_gap=np.mean(list(map(gap, better))) if better else "",
                median_seconds=np.median([float(r["seconds"]) for r in valid]) if valid else "",
                pose_success=pose if system in ("drone", "mobile") else "",
            ))
            assert len(sel) == len(SEEDS) * 15
    save_rows(out / "counts.csv", counts)
    save_rows(out / "below_reference.csv", [
        r for r in rows if r["system"] in ("mobile", "drone") and
        r["method"] != CENTRAL and complete(r) and gap(r) < 0.
    ])
    pairs = []
    for system in ("drone", "mobile"):
        for mode in MODES:
            pairs.extend(summarize(rows, "propagation", LIFTED, MANIFOLD, mode, system))
    for system in ("linear", "drone"):
        for method in ("Constant cost", "Stationarity weight 1", "Input uncertainty x3"):
            pairs.extend(summarize(ablation, "ablation", "Selected cubic", method, "OL", system))
    save_rows(out / "paired_gaps.csv", pairs)
    exclusions = [r for r in rows if r["method"] in (LIFTED, MANIFOLD) and not stationary(r)]
    save_rows(out / "outside_tolerance.csv", exclusions)
    # Inspect influential seeds and case outliers without changing the primary sample.
    sensitivity = []
    for system in ("mobile", "drone"):
        for mode in MODES:
            group = [r for r in rows if r["system"] == system and r["mode"] == mode]
            lookup = {(r["seed"], int(r["case"]), r["method"]): r for r in group}
            all_differences = [r["right_minus_left"] for r in pairs if r["system"] == system
                               and r["mode"] == mode and r["subset"] == "completed"
                               and r["comparison"] == "propagation"]
            for seed in SEEDS:
                seeds = [r for r in pairs if r["system"] == system and r["mode"] == mode
                         and r["subset"] == "completed" and r["comparison"] == "propagation"
                         and r["seed"] == seed]
                record, = seeds
                ids = list(map(int, record["case_ids"].split()))
                diff = np.array([gap(lookup[seed, case, MANIFOLD]) -
                                 gap(lookup[seed, case, LIFTED]) for case in ids])
                assert len(ids) == 15 and np.isclose(diff.mean(), record["right_minus_left"])
                worst = ids[np.argmax(abs(diff))]
                left, right = lookup[seed, worst, LIFTED], lookup[seed, worst, MANIFOLD]
                sensitivity.append(dict(
                    system=system, mode=mode, seed=seed, n=len(ids), lower_lifted=int((diff > 0).sum()),
                    lower_manifold=int((diff < 0).sum()), mean_difference=diff.mean(),
                    median_difference=np.median(diff), largest_absolute_difference_case=worst,
                    lifted_gap=gap(left), manifold_gap=gap(right),
                    lifted_residual=left["max_stationarity"], manifold_residual=right["max_stationarity"],
                    fraction_of_sum=diff.mean()/sum(all_differences),
                    mean_without_seed=(sum(all_differences)-diff.mean())/(len(SEEDS)-1),
                ))
    save_rows(out / "influence.csv", sensitivity)
    return pairs, counts


def noiseless_check(out):
    """Trace-one affine coordinates (Q11,Q12); column scales as in the exact test."""
    rows = []
    for fit_bound in (np.inf, .2):
        system = replace(SYSTEMS["bilinear"], state_noise=0., input_noise=0., bounds=(fit_bound,))
        data = generate(system, seed=SEED)
        train = data.split["train"]
        x, u = data.states[train], data.controls[train]
        A, B, stats = fit_dynamics(system.lift, x, u, 0., 0., system.bounds, ridge=0.)
        omega, _ = snapshots(system.lift, x, u)
        basis = np.array([[[1., 0.], [0., -1.]], [[0., 1.], [1., 0.]]])
        D = np.zeros((*u.shape[:2], 4))
        phase = np.linspace(0., 1., system.horizon)
        for i, (state, control) in enumerate(zip(x, u)):
            adjoint = np.zeros((2, 4))
            for k in range(system.horizon - 1, -1, -1):
                D[i, k] = (B[0] @ state[k]) @ adjoint
                q = (basis @ state[k]).T
                forcing = np.column_stack(((1. - phase[k]) * q, phase[k] * q))
                adjoint = (A + control[k, 0] * B[0]).T @ adjoint + forcing
        active = np.abs(u[..., 0]) >= fit_bound
        inverse = D[~active]
        assert stats["regressor_rank"] == np.linalg.matrix_rank(inverse) == 4
        coeff, diagnostics = fit_cost(
            system.lift, A, B, x, u, system.R, system.bounds, manifold=False, degree=1,
            smooth=0., ridge=0., trace=system.trace, active_tolerance=0.,
        )
        assert diagnostics["ioc_active_input_rows"] == active.sum()
        info = dict(training_bound=fit_bound, active_rows=int(active.sum()),
                    K_max_abs_error=max(abs(A - BILINEAR_A).max(), abs(B[0] - BILINEAR_B).max()),
                    Q_F_error=np.linalg.norm(coeff - system.coefficients),
                    **{f"sv_{label}_{j+1}": value
                       for label, design in [("omega", omega), ("inverse", inverse)]
                       for j, value in enumerate(np.linalg.svd(design, compute_uv=False))})
        print(info)
        first = data.split["test"][0]
        initial = data.states[first, 0]
        q = phase_matrices(system.coefficients, system.horizon)
        for plan_bound in ((np.inf, .2) if np.isinf(fit_bound) else (.2,)):
            plant = replace(system, bounds=(plan_bound,))
            reference = central_planner(plant, q).solve(initial)
            assert reference.stationary
            if np.isfinite(plan_bound):
                assert np.isclose(abs(reference.controls).max(), plan_bound)
            for manifold in [False, True]:
                planner = _planner(plant, A, B, coeff, manifold)
                for mode in MODES:
                    run = execute(plant, planner, initial, feedback=mode == "RH")
                    assert run.stationary.all()
                    du = abs(run.controls - reference.controls).max()
                    dx = abs(run.actual - reference.predictions).max()
                    print("bound", plan_bound, "manifold", manifold, mode, "du", du, "dx", dx)
                    rows.append(dict(info, case=int(first), execution_bound=plan_bound,
                                     manifold=manifold, mode=mode, max_abs_du=du, max_abs_dx=dx))
    save_rows(out / "noiseless.csv", rows)


def plot_tools():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.25,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .55, "axes.edgecolor": "#677481",
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.color": "#27303b", "ytick.color": "#27303b",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def benchmark(pairs, counts, out):
    """Show positive seed means on log axes. Never transform signed case gaps."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    plt = plot_tools()
    fig = plt.figure(figsize=(160 / 25.4, 56 / 25.4))
    axes = [fig.add_axes((x, .267, w, .585)) for x, w in
            ((.078, .211), (.335, .211), (.718, .211))]
    blue, orange = "#21578c", "#b4480d"
    methods = [(LIFTED, "Free lifted"), (MANIFOLD, "Manifold"), (FERNANDEZ, "Koopman"),
               (JABBARI, "HJB"), (ANNEALED, "Annealed")]
    y = np.arange(len(SEEDS))
    for ax, system, title, limits, ticks in [
            (axes[0], "mobile", "(a) Unicycle", (.008, .62), [.01, .03, .1, .3]),
            (axes[1], "drone", "(b) Quadrotor", (.165, 32), [.3, 1, 3, 10, 30])]:
        group = [r for r in pairs if r["system"] == system and r["mode"] == "RH"
                 and r["subset"] == "completed" and r["comparison"] == "propagation"]
        assert [r["seed"] for r in group] == list(SEEDS)
        assert all(r["n"] == 15 for r in group)
        a, b = [np.array([r[field] for r in group]) for field in ("left_gap", "right_gap")]
        assert np.min([a, b]) > limits[0] and np.max([a, b]) < limits[1]
        ax.plot(np.stack([a, b]), np.stack([y - .105, y + .105]), color="#8c9ca9", linewidth=1.1)
        ax.scatter(a, y - .105, marker="o", s=16, color=blue, zorder=3)
        ax.scatter(b, y + .105, marker="D", s=12, color=orange, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=limits, ylim=(4.5, -.5))
        ax.set_yticks(y, labels=[str(s)[-2:] for s in SEEDS])
        ax.grid(axis="x", color="#dce2e7", linewidth=.5)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Mean RH gap (%)", labelpad=2)
    axes[0].set_ylabel("Seed suffix", labelpad=2)
    ax = axes[2]
    colors = ["#14766c", "#a3afb9", "#f0f3f5"]
    types = ("stationary", "complete_off_tolerance", "incomplete")
    descriptions = ["Within tolerance", "Above tolerance", "Incomplete"]
    for row, (method, _) in enumerate(methods):
        rec, = [r for r in counts if r["method"] == method and
                r["system"] == "drone" and r["mode"] == "RH"]
        start = 0
        for key, color in zip(types, colors):
            ax.barh(row, rec[key], left=start, color=color, height=.54)
            start += rec[key]
        assert start == 75
        ax.text(78, row, f'{rec["stationary"]}/{rec["completed"]}', va="center", fontsize=7)
    ax.set_yticks(y, labels=[label for _, label in methods])
    ax.set(ylim=(4.5, -.5), xlim=(0, 75), xticks=[0, 25, 50, 75])
    ax.set_title("(c) Quadrotor coverage", pad=6)
    ax.set_xlabel("RH attempts", labelpad=2)
    handles = [
        Line2D([], [], marker=mark, ms=4.5, color=c, linestyle="none", label=label)
        for mark, c, label in [("o", blue, "Free lifted"), ("D", orange, "Manifold")]
    ] + [Patch(color=color, label=label) for color, label in zip(colors, descriptions)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               handlelength=1.35, columnspacing=1.5, handletextpad=.4, borderaxespad=.2)
    fig.savefig(out / "benchmark.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def split_plot(results, fits, out):
    """Plot all paths, validating both split IDs and clean held-out trajectories."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    plt = plot_tools()
    fig = plt.figure(figsize=(160 / 25.4, 47 / 25.4))
    style = [
        ("train", "Training (70)", "#266693", "o", "solid"),
        ("validation", "Validation (15)", "#bd500d", "s", (0, (3, 1.5))),
        ("test", "Test (15)", "#008069", "^", (0, (1.2, 1.2))),
    ]
    systems = [
        ("linear", "(a) Linear", ("$x_1$", "$x_2$"), (-1.28, 1.28), [-1, 0, 1]),
        ("bilinear", "(b) Bilinear", ("$h$", "$y$"), (-1.38, 1.38), [-1, 0, 1]),
        ("mobile", "(c) Unicycle", ("$p_x$ (m)", "$p_y$ (m)"), (-.67, .67), [-.5, 0, .5]),
        ("drone", "(d) Quadrotor", ("$p_x$ (m)", "$p_y$ (m)"), (-.58, .58), [-.5, 0, .5]),
    ]
    for j, (key, title, labels, limits, ticks) in enumerate(systems):
        ax = fig.add_axes(((.064, .304, .563, .82)[j], .27, .166, .57))
        with np.load(fits / f"seed-{SEED}" / f"{key}.npz") as archive:
            states = archive["states"]
            ids = {split: archive[split] for split, *_ in style}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(100))
        with np.load(results / f"seed-{SEED}" / key / "rollouts.npz") as records:
            np.testing.assert_array_equal(records["test_cases"], ids["test"])
            labels_saved, modes_saved = records["labels"].tolist(), records["modes"].tolist()
            reference = records["actual"][labels_saved.index(CENTRAL), modes_saved.index("OL")]
            np.testing.assert_allclose(reference, states[ids["test"]], atol=1e-6, rtol=1e-6)
        target = np.asarray(SYSTEMS[key].goal)[:2]
        positions = states[:, :, :2] + target
        assert positions.min() > limits[0] and positions.max() < limits[1]
        for split, _, color, marker, line in style:
            paths = positions[ids[split]]
            training = split == "train"
            ax.add_collection(LineCollection(paths, colors=color, linestyles=line,
                                             linewidths=.42 if training else .68,
                                             alpha=.29 if training else .74, zorder=2))
            ax.scatter(*paths[:, 0].T, s=7 if training else 11, marker=marker,
                       c=color, edgecolors="white", linewidths=.2, alpha=.92, zorder=3)
        ax.scatter(*target, marker="*", color="#101820", s=47, edgecolors="white",
                   linewidths=.4, zorder=4)
        ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits, aspect="equal")
        ax.set_xlabel(labels[0], labelpad=1.5)
        ax.set_ylabel(labels[1], labelpad=0)
        ax.set_title(title, pad=4)
        ax.grid(color="#e0e5e9", linewidth=.46)
    handles = [
        Line2D([], [], color=c, marker=m, linestyle=ls, ms=4, lw=1, label=label)
        for _, label, c, m, ls in style
    ] + [Line2D([], [], color="#101820", marker="*", ms=6, linestyle="none", label="Target")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               columnspacing=2, handletextpad=.6, borderaxespad=.15)
    fig.savefig(out / "expert_splits.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--fits", type=Path, default=Path("fits"))
    parser.add_argument("--output", type=Path, default=Path("coverage"))
    choices = ("coverage", "noiseless", "splits")
    parser.add_argument("--tasks", choices=choices, nargs="+", default=choices)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if "coverage" in args.tasks:
        pairs, counts = coverage_summary(args.results, args.output)
        benchmark(pairs, counts, args.output)
    if "noiseless" in args.tasks:
        noiseless_check(args.output)
    if "splits" in args.tasks:
        split_plot(args.results, args.fits, args.output)


if __name__ == "__main__":
    main()
