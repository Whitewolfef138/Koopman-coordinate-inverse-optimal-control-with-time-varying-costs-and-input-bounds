"""Generate descriptive archive summaries. Journal figures have separate scripts."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np

from .experiment import SCORE_FIELDS
from .systems import SYSTEMS


STYLES = {
    "Central planner": ("#262626", "-", "o", "Central planner"),
    "Proposed lifted": ("#b55408", "--", "s", "Proposed lifted"),
    "Proposed manifold": ("#007b80", "-.", "^", "Proposed manifold"),
    "Fernandez-Ayala": ("#625295", ":", "D", "Fernandez-Ayala et al."),
    "Jabbari Asl": ("#2e66a1", (0, (4, 1, 1, 1)), "P", "Jabbari Asl (discrete)"),
    "Annealed planner": ("#963d62", (0, (5, 1.5, 2, 1.5)), "v", "Annealed planner"),
}
TEX_METHODS = {
    "Central planner": "Central planner",
    "Proposed lifted": "Proposed lifted",
    "Proposed manifold": "Proposed manifold",
    "Fernandez-Ayala": r"Fernandez-Ayala~\cite{fernandez2025}",
    "Jabbari Asl": r"Jabbari Asl (disc.)~\cite{asl2025open}",
    "Annealed planner": r"Annealed planner~\cite{pak2026}",
}
SHORT_NAMES = {"linear": "Linear", "bilinear": "Bilinear", "mobile": "Unicycle", "drone": "Quadrotor"}
MODES = ("OL", "RH")
POSITION_TOLERANCE = .05
ATTITUDE_TOLERANCE = np.deg2rad(5.)
COMPLETION = "execution_completed_pct"
POSE_REACHED = "terminal_pose_reached_pct"
PLOT_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
}


def _read_csv(path, seed):
    with path.open(newline="", encoding="utf-8") as source:
        return [dict(row, seed=seed) for row in csv.DictReader(source)]


def _values(rows, key):
    values = [float(row[key]) for row in rows if row.get(key, "").strip()]
    return np.asarray(values)[np.isfinite(values)]


def _test_rows(rows, method, mode):
    return [row for row in rows
            if row["split"] == "test" and row["method"] == method and row["mode"] == mode]


def _stationary(row):
    return not row.get("failure") and float(row.get("stationary_fraction") or 0) >= 1


def _summary(rows, key, *, include_failures=False):
    """Use one mean per independent seed, even with unequal valid-case counts."""
    groups = {}
    for row in rows:
        if include_failures or not row.get("failure"):
            groups.setdefault(row["seed"], []).append(row)
    means = []
    for group in groups.values():
        values = _values(group, key)
        if len(values):
            means.append(float(values.mean()))
    count = len(means)
    mean = float(np.mean(means)) if count else np.nan
    sd = float(np.std(means, ddof=1)) if count > 1 else np.nan
    return mean, sd, count


def _number(mean, sd):
    if not np.isfinite(mean):
        return "---"
    spread = np.isfinite(sd)
    mean = mean if abs(mean) >= 1e-12 else 0.
    sd = sd if spread and sd >= 1e-12 else 0.
    magnitude = max(abs(mean), sd)
    exponential = magnitude != 0 and (magnitude < .001 or magnitude >= 1000.)
    exponent = int(np.floor(np.log10(magnitude))) if exponential else 0
    unit = 10. ** exponent
    number = np.format_float_positional(mean / unit, precision=3, unique=False, fractional=False, trim="-")
    if spread:
        error = np.format_float_positional(sd / unit, precision=2, unique=False, fractional=False, trim="-")
        number += rf"\pm{error}"
    if exponential:
        number = f"({number})" if spread else number
        number += rf"\!\times\!10^{{{exponent}}}"
    return f"${number}$"


def _cell(rows, key, *, include_failures=False):
    mean, sd, _ = _summary(rows, key, include_failures=include_failures)
    return _number(mean, sd)


def _add_completion_scores(rows, system):
    """Score horizon completion separately from hitting the terminal pose."""
    for row in rows:
        completed = not row.get("failure") and np.isfinite(float(row.get("objective") or "nan"))
        row[COMPLETION] = "100" if completed else "0"
        if system.position_indices and system.attitude_indices:
            reached = (completed and bool(row.get("position_error")) and bool(row.get("attitude_error"))
                       and float(row["position_error"]) <= POSITION_TOLERANCE
                       and float(row["attitude_error"]) <= ATTITUDE_TOLERANCE)
            row[POSE_REACHED] = "100" if reached else "0"


def _tex(text):
    symbols = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(symbols.get(character, character) for character in text)


def _table(path, caption, label, columns, headers, body, note=None):
    lines = [r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
             *headers, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.extend([r"\par\smallskip", rf"\parbox{{0.98\linewidth}}{{\footnotesize {note}}}"])
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _comparison_table(scores, fits, folder):
    body = []
    incomplete = []
    has_nonstationary = False
    for key, rows in scores.items():
        if body:
            body.append(r"\addlinespace[3pt]")
        body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{SHORT_NAMES[key]}}}}} \\")
        total = len({(row["seed"], row["case"]) for row in rows if row["split"] == "test"})
        seeds = len({row["seed"] for row in rows})
        for method in STYLES:
            open_loop = _test_rows(rows, method, "OL")
            receding = _test_rows(rows, method, "RH")
            gaps = []
            for mode, subset in zip(MODES, (open_loop, receding)):
                valid = [row for row in subset if not row.get("failure")]
                scored = len(_values(valid, "gap_pct"))
                stationary = sum(_stationary(row) for row in valid)
                mean, sd, contributing = _summary(valid, "gap_pct")
                entry = _number(mean, sd)
                if scored < total:
                    if subset:
                        group = f"{SHORT_NAMES[key]} {_tex(method)} {mode}"
                        incomplete.append(f"{group} {scored}/{total} cases and {contributing}/{seeds} seeds")
                        entry += r"\textsuperscript{\ensuremath{\dagger}}"
                if stationary < scored:
                    has_nonstationary = True
                    entry += r"\textsuperscript{*}"
                gaps.append(entry)
            terminal = "position_error" if SYSTEMS[key].position_indices else "terminal_state"
            fields = [TEX_METHODS[method], *gaps,
                      _cell(receding, terminal), _cell(receding, "attitude_error"),
                      _cell(receding, POSE_REACHED, include_failures=True)]
            body.append(" & ".join(fields) + r" \\")
    counts = set()
    for rows in scores.values():
        for seed in {row["seed"] for row in rows}:
            counts.add(len({row["case"] for row in rows if row["split"] == "test" and row["seed"] == seed}))
    seed_counts = {len({row["seed"] for row in rows}) for rows in scores.values()}
    count_note = (f" Each system uses {next(iter(counts))} test cases in each of "
                  f"{next(iter(seed_counts))} independent seeds." if len(counts) == len(seed_counts) == 1 else "")
    caption = (r"Held-out control metrics. Entries are means $\pm$ sample SD of seed-level means. "
               "Objective gaps are paired with the central planner." + count_note)
    note = (r"$e_f$ is terminal position error (m) for robots and the scaled terminal state norm for the abstract systems. "
            r"$e_a$ is terminal attitude error (rad). $r_g$ is the percentage of all cases finishing within "
            r"5\,cm and $5^\circ$ of the target. Dashes indicate unavailable or inapplicable entries.")
    indefinite = [SHORT_NAMES[key] for key, rows in fits.items() if np.any(_values(
        [row for row in rows if row.get("selected") == "True" and row["method"] == "Fernandez-Ayala"],
        "raw_min_eigenvalue",
    ) < -1e-8)]
    if indefinite:
        note += r" The Fernandez-Ayala fit has an eigenvalue below $-10^{-8}$ for " + ", ".join(indefinite) + "."
    if incomplete:
        note += (r" $\dagger$ Execution failures are excluded from seed-level means. "
                 r"Valid/total counts are " + ", ".join(incomplete) + ".")
        if any("chart exit" in row.get("failure", "") for rows in scores.values() for row in rows):
            note += " Failure reasons include leaving the ZYX pitch chart."
    if has_nonstationary:
        note += " * At least one scored execution misses the stationarity tolerance."
    if 1 in seed_counts or incomplete:
        note += " A single contributing seed has no sample SD."
    headers = [
        r"& \multicolumn{2}{c}{Gap (\%)} & \multicolumn{3}{c}{RH terminal metrics} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
        r"Method & OL & RH & $e_f$ & $e_a$ & $r_g$ (\%) \\",
    ]
    _table(folder / "comparison.tex", caption, "tab:comparison", "lrrrrr", headers, body, note)


def _ablation_table(ablations, folder):
    body = []
    labels = {"Stationarity weight 1": r"$\gamma=1$", "Input uncertainty x3": r"$3\delta_u$"}
    for key, rows in ablations.items():
        methods = dict.fromkeys(row["method"] for row in rows if row["split"] == "test")
        for i, method in enumerate(methods):
            cases = _test_rows(rows, method, "OL")
            if cases:
                valid = [row for row in cases if not row.get("failure") and row.get("gap_pct")]
                stationary = [row for row in valid if _stationary(row)]
                seeds = len({row["seed"] for row in cases})
                contributing = len({row["seed"] for row in stationary})
                fields = [SHORT_NAMES[key] if i == 0 else "", labels.get(method, _tex(method)),
                          f"{len(stationary)}/{len(valid)}/{len(cases)}",
                          f"{contributing}/{seeds}",
                          _cell(stationary, "gap_pct"), _cell(stationary, "control_rmse"),
                          _cell(stationary, "prediction_nrmse"), _cell(cases, "q_value_nrmse", include_failures=True)]
                body.append(" & ".join(fields) + r" \\")
    if body:
        _table(folder / "ablation.tex",
               r"Ablation on held-out open-loop cases. Execution metrics use stationary, chart-valid runs. Stage-value errors use all expert test paths.",
               "tab:ablation", "llccrrrr",
               [r"System & Setting & Cases & Seeds & Gap (\%) & $e_u$ & $e_{\mathrm{pred}}$ & $e_Q$ \\"], body,
               r"$e_u$ is input RMSE, $e_{\mathrm{pred}}$ is prediction NRMSE, and $e_Q$ is "
               r"the NRMSE of state-cost values. Cases gives stationary/valid/total counts. "
               r"Seeds gives contributing/total counts. Dashes mark settings without stationary executions.")


def _write_score_summary(path, scores, ablations):
    identifiers = {"method", "mode", "split", "case", "failure"}
    metrics = [field for field in SCORE_FIELDS if field not in identifiers]
    columns = ("scope", "system", "method", "mode", "metric", "seed_mean", "seed_sd",
               "seeds_contributing", "total_seeds", "valid_cases", "total_cases")
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        for scope, records in (("test", scores), ("ablation_stationary", ablations)):
            for key, rows in records.items():
                groups = dict.fromkeys((row["method"], row["mode"]) for row in rows if row["split"] == "test")
                for method, mode in groups:
                    cases = _test_rows(rows, method, mode)
                    valid = [row for row in cases if not row.get("failure") and
                             (scope == "test" or _stationary(row))]
                    total_seeds = len({row["seed"] for row in cases})
                    outcome_metrics = ()
                    if scope == "test":
                        outcome_metrics = ((COMPLETION, POSE_REACHED)
                                           if SYSTEMS[key].position_indices else (COMPLETION,))
                    for metric in (*metrics, *outcome_metrics):
                        outcome = metric in outcome_metrics or metric == "q_value_nrmse"
                        included = cases if outcome else valid
                        if metric == "q_value_nrmse" and len(_values(cases, metric)) != len(cases):
                            raise ValueError("Missing stage values. Use the complete archive or regenerate scores before aggregating.")
                        mean, sd, contributing = _summary(included, metric, include_failures=outcome)
                        writer.writerow(dict(
                            scope=scope, system=key, method=method, mode=mode, metric=metric,
                            seed_mean=mean if np.isfinite(mean) else "",
                            seed_sd=sd if np.isfinite(sd) else "", seeds_contributing=contributing,
                            total_seeds=total_seeds, valid_cases=len(_values(included, metric)),
                            total_cases=len(cases),
                        ))


def _save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(folder / f"{name}.png", dpi=300, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def _legend(figure, labels, position=True, markers=False):
    handles = [Line2D([], [], color=color, linestyle=line, linewidth=1.6,
                      marker=marker if markers else None, markersize=4, label=display)
               for label, (color, line, marker, display) in STYLES.items() if label in labels]
    if position:
        handles.extend([
            Line2D([], [], marker="o", linestyle="None", color="0.25", markerfacecolor="white",
                   label="Start", markersize=4),
            Line2D([], [], marker="*", linestyle="None", color="0.25", label="Target", markersize=7),
            Line2D([], [], marker="x", linestyle="None", color="0.25", label="End", markersize=5),
        ])
    columns = max(1, min(len(handles), 4 if position else 3))
    figure.legend(handles=handles, loc="outside upper center", ncol=columns, frameon=False,
                  columnspacing=1.0, handletextpad=.45)


def _read_pose(path, system, scores):
    with np.load(path, allow_pickle=False) as stored:
        mode_labels = list(stored["modes"])
        actual = stored["actual"]
        if actual.shape[2] < 1:
            raise ValueError(f"{path} contains no held-out trajectories")
        for mode in ("RH", "OL"):
            if mode not in mode_labels:
                continue
            mode_index = mode_labels.index(mode)
            first_case = str(stored["test_cases"][0])
            case_rows = {row["method"]: row for row in scores
                         if row["split"] == "test" and row["mode"] == mode and row["case"] == first_case}
            cases, omitted = {}, []
            for label, trajectory in zip(stored["labels"], actual[:, mode_index, 0]):
                row = case_rows.get(label, {})
                display = STYLES[label][-1]
                if row.get("failure") or not np.isfinite(trajectory).all():
                    omitted.append(f"{display} omitted after execution failure.")
                elif system.key == "drone" and label == "Fernandez-Ayala" and not _stationary(row):
                    omitted.append(f"{display} omitted after failing the stationarity check.")
                else:
                    cases[label] = trajectory + system.goal
            if cases:
                return mode, cases, omitted
    return None, {}, []


def _curve(axis, label, x, y, z=None):
    color, line, _, _ = STYLES[label]
    arguments = (x, y) if z is None else (x, y, z)
    width = 2.0 if label == "Central planner" else 1.35
    axis.plot(*arguments, color=color, linestyle=line, linewidth=width)


def _pose_history(grid, fig, system, cases, indices, labels, degrees=False):
    angles = 180 / np.pi if degrees else 1.0
    previous = None
    for row, (index, label) in enumerate(zip(indices, labels)):
        axis = fig.add_subplot(grid[row, 1], sharex=previous)
        axis.axhline(system.goal[index] * angles, color="0.66", linewidth=.65, linestyle="--", zorder=0)
        for method, values in cases.items():
            times = np.arange(len(values)) * system.dt
            _curve(axis, method, times, values[:, index] * angles)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.2, linewidth=.5)
        axis.margins(x=0)
        if row < len(indices) - 1:
            axis.tick_params(labelbottom=False)
        if row == 0:
            axis.set_title("Pose histories" if system.key == "mobile" else "Attitude histories", loc="left")
        previous = axis
    previous.set_xlabel("Time (s)")


def _pose_figure(path, system, scores, folder, seed):
    mode, cases, omitted = _read_pose(path, system, scores)
    if not cases:
        return
    cases = {method: cases[method] for method in STYLES if method in cases}
    drone = system.key == "drone"
    fig = plt.figure(figsize=(7.05, 3.55), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.15, 1])
    axis = fig.add_subplot(grid[:, 0], projection="3d" if drone else None)
    position = list(system.position_indices)
    for method, values in cases.items():
        _curve(axis, method, *values[:, position].T)
        axis.scatter(*values[-1, position], s=18, marker="x", linewidths=1,
                     color=STYLES[method][0], zorder=6)
    start = next(iter(cases.values()))[0, position]
    target = np.asarray(system.goal)[position]
    axis.scatter(*start, s=17, marker="o", facecolor="white", edgecolor="0.25", zorder=5)
    axis.scatter(*target, s=47, marker="*", color="0.25", zorder=5)
    timing = mode if seed is None else f"{mode}, seed {seed}"
    axis.set_title(f"{'Spatial' if drone else 'Planar'} path ({timing})", loc="left")
    axis.set_xlabel("$p_x$ (m)", labelpad=1 if drone else None)
    axis.set_ylabel("$p_y$ (m)", labelpad=1 if drone else None)
    if drone:
        axis.set_zlabel("$p_z$ (m)", labelpad=0)
        axis.tick_params(pad=0)
        for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate.set_major_locator(MaxNLocator(nbins=4))
            coordinate.pane.fill = False
        axis.view_init(elev=23, azim=-55)
        _pose_history(grid, fig, system, cases, (6, 7, 8),
                      ("Roll (deg)", "Pitch (deg)", "Yaw (deg)"), degrees=True)
    else:
        axis.grid(alpha=.25, linewidth=.5)
        axis.set_aspect("equal", adjustable="datalim")
        terminal = axis.inset_axes([.52, .58, .45, .36])
        count = len(next(iter(cases.values())))
        start_index = 3 * (count - 1) // 4
        seconds = np.arange(start_index, count) * system.dt
        for method, values in cases.items():
            remaining = np.linalg.norm(values[start_index:, position] - target, axis=1)
            _curve(terminal, method, seconds, remaining)
        terminal.set_xlabel("Time (s)", fontsize=7, labelpad=1)
        terminal.set_ylabel("Distance (m)", fontsize=7, labelpad=1)
        terminal.set_title("Final-quarter zoom", fontsize=8, pad=2)
        terminal.set_ylim(0, .05)
        terminal.yaxis.set_major_locator(MaxNLocator(3))
        terminal.tick_params(labelsize=7, pad=1)
        terminal.grid(axis="y", alpha=.2, linewidth=.5)
        terminal.margins(x=0)
        _pose_history(grid, fig, system, cases, (0, 1, 2),
                      ("$p_x$ (m)", "$p_y$ (m)", "Heading (rad)"))
    _legend(fig, cases)
    if omitted:
        fig.supxlabel("\n".join(omitted), fontsize=8)
    _save(fig, folder, system.key)


def _benchmark_figure(scores, folder):
    fig, axes = plt.subplots(
        (len(scores) + 1) // 2, min(2, len(scores)), squeeze=False,
        figsize=(7.05, 2.15 * ((len(scores) + 1) // 2) + .35), layout="constrained",
    )
    used_methods = set()
    for (key, rows), axis in zip(scores.items(), axes.ravel()):
        axis.set_title(SHORT_NAMES[key], loc="left")
        axis.grid(axis="y", alpha=.2, linewidth=.5)
        axis.axhline(0, color="0.68", linewidth=.7, zorder=0)
        lowest = 0.
        for i, (method, (color, _, marker, _)) in enumerate(STYLES.items()):
            for j, mode in enumerate(MODES):
                cases = _test_rows(rows, method, mode)
                mean, sd, _ = _summary(cases, "gap_pct")
                if np.isfinite(mean):
                    used_methods.add(method)
                    lowest = min(lowest, mean - (sd if np.isfinite(sd) else 0.))
                    valid = [row for row in cases if not row.get("failure")]
                    face = color if all(_stationary(row) for row in valid) else "white"
                    axis.errorbar(j + .115 * (i - 2.5), mean, yerr=sd if np.isfinite(sd) else None,
                                  marker=marker, color=color, markerfacecolor=face, markersize=4,
                                  capsize=2.5, linewidth=1)
        axis.set(xlim=(-.44, 1.44), xticks=[0, 1], xticklabels=list(MODES),
                 xlabel="Execution mode", ylabel="Mean objective gap (%)")
        axis.set_yscale("symlog", linthresh=.01)
        if lowest >= -1e-9:
            axis.set_ylim(bottom=-.002)
        axis.yaxis.get_major_locator().set_params(numticks=11)
        if max(map(abs, axis.get_ylim())) > 1e12:
            majors = [tick for tick in axis.get_yticks() if tick == 0 or abs(tick) >= 1e4]
            axis.yaxis.set_major_locator(FixedLocator(majors))
    for axis in axes.ravel()[len(scores):]:
        axis.set_visible(False)
    _legend(fig, used_methods, position=False, markers=True)
    _save(fig, folder, "benchmark")


def report(root, output):
    """Build figures and publication tables from the available result directories."""
    root, output = Path(root), Path(output)
    scores, fits, ablations = {}, {}, {}
    pose = {}
    seeds = sorted((int(path.name[5:]), path) for path in root.glob("seed-*")
                   if path.is_dir() and path.name[5:].isdigit())
    if not seeds:
        seeds = [(None, root)]
    for key in SYSTEMS:
        for seed, directory in seeds:
            folder = directory / key
            if not (folder / "scores.csv").is_file():
                continue
            rows = _read_csv(folder / "scores.csv", seed)
            _add_completion_scores(rows, SYSTEMS[key])
            scores.setdefault(key, []).extend(rows)
            fits.setdefault(key, []).extend(_read_csv(folder / "fit.csv", seed))
            if (folder / "ablation.csv").is_file():
                ablations.setdefault(key, []).extend(_read_csv(folder / "ablation.csv", seed))
            if key in ("mobile", "drone") and (folder / "rollouts.npz").is_file():
                pose.setdefault(key, (folder / "rollouts.npz", rows, seed))
    if not scores:
        raise FileNotFoundError(f"No scores.csv files under {root}")
    figures, tables = output / "figures", output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    _comparison_table(scores, fits, tables)
    _ablation_table(ablations, tables)
    _write_score_summary(root / "summary.csv", scores, ablations)
    with plt.rc_context(PLOT_STYLE):
        _benchmark_figure(scores, figures)
        for key, (path, rows, seed) in pose.items():
            _pose_figure(path, SYSTEMS[key], rows, figures, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("generated-report"))
    args = parser.parse_args()
    report(args.results, args.output)


if __name__ == "__main__":
    main()
