"""Regenerate the manuscript's expert-trajectory split figure."""
import argparse
from pathlib import Path

import numpy as np

from .experiment import SEED, generate
from .report import PLOT_STYLE, SHORT_NAMES, _save, plt
from .systems import SYSTEMS

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection


COORDINATES = {
    "linear": ((0, 1), ("$x_1$", "$x_2$")),
    "bilinear": ((0, 1), ("$h$", "$y$")),
    "mobile": ((0, 1), ("$p_x$ (m)", "$p_y$ (m)")),
    "drone": ((0, 1, 2), ("$p_x$ (m)", "$p_y$ (m)", "$p_z$ (m)")),
}
SPLIT_STYLE = {
    "train": ("Training", "#01767a", "o", "-"),
    "validation": ("Validation", "#b55408", "s", "--"),
    "test": ("Test", "#625295", "^", "-."),
}


def _set_axes(axis, labels, ranges):
    axis.set(xlabel=labels[0], ylabel=labels[1], xlim=ranges[0], ylim=ranges[1])
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.yaxis.set_major_locator(MaxNLocator(5))
    if len(labels) == 3:
        axis.set(zlim=ranges[2])
        axis.set_zlabel(labels[2], labelpad=2)
        axis.zaxis.set_major_locator(MaxNLocator(4))
        axis.tick_params(pad=0)
        axis.view_init(elev=24, azim=-56)
        axis.set_box_aspect([limits[1] - limits[0] for limits in ranges])
        for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate.pane.fill = False
    else:
        axis.grid(alpha=.23, linewidth=.5)
        axis.set_aspect("equal", adjustable="box")


def _plot_system(fig, grid_row, system, data):
    indices, labels = COORDINATES[system.key]
    goal = np.asarray(system.goal)[list(indices)]
    positions = data.states[..., list(indices)] + goal
    bounds_data = np.vstack((positions.reshape(-1, len(indices)), goal))
    lower, upper = bounds_data.min(axis=0), bounds_data.max(axis=0)
    pad = .05 * (upper - lower)
    ranges = np.column_stack((lower - pad, upper + pad))
    spatial = len(indices) == 3
    projection = "3d" if spatial else None
    starts = fig.add_subplot(grid_row[0], projection=projection)
    paths = fig.add_subplot(grid_row[1], projection=projection)
    collection = Line3DCollection if spatial else LineCollection

    for split, (_, color, marker, line) in SPLIT_STYLE.items():
        chosen = positions[data.split[split]]
        starts.scatter(*chosen[:, 0].T, color=color, marker=marker, s=13,
                       alpha=.83, linewidths=0, zorder=3)
        traces = collection(chosen, colors=color, linestyles=line,
                            linewidths=.65 if split == "train" else .9,
                            alpha=.39 if split == "train" else .74, zorder=2)
        paths.add_collection(traces, autolim=False)

    name = SHORT_NAMES[system.key]
    starts.set_title(f"{name} starts", loc="left")
    paths.set_title(f"{name} expert trajectories", loc="left")
    for axis in (starts, paths):
        _set_axes(axis, labels, ranges)
        axis.scatter(*goal, s=37, marker="*", color=".19", zorder=5)


def expert_splits(results, output, seed=SEED):
    """Plot the same 100 trajectories and whole-trajectory split as the benchmark."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        fig = plt.figure(figsize=(7.05, 8.45), layout="constrained")
        fig.get_layout_engine().set(rect=(0, .025, .95, .965))
        grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 1.3))
        for row, system in enumerate(SYSTEMS.values()):
            records = Path(results) / f"seed-{seed}" / system.key / "rollouts.npz"
            with np.load(records) as archive:
                held_out = archive["test_cases"]
            data = generate(system, seed=seed)
            if not np.array_equal(data.split["test"], held_out):
                raise ValueError(f"The saved {system.key} split differs from the full benchmark split")
            _plot_system(fig, (grid[row, 0], grid[row, 1]), system, data)
        handles = [
            Line2D([], [], color=color, marker=marker, linestyle=line,
                   markersize=4, label=f"{label} ({len(data.split[key])})")
            for key, (label, color, marker, line) in SPLIT_STYLE.items()
        ]
        handles.append(Line2D([], [], color=".19", marker="*", linestyle="None",
                              markersize=7, label="Target"))
        fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
        _save(fig, output, "expert_splits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    expert_splits(args.results, args.output, args.seed)


if __name__ == "__main__":
    main()
