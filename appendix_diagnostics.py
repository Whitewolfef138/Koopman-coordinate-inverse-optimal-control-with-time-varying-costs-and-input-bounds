"""Recompute the supplementary diagnostics from the archived five-seed results."""

import argparse
import csv
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results
    seeds = sorted(root.glob("seed-*"))
    summary = read_csv(root / "summary.csv")
    proposed = ("Proposed lifted", "Proposed manifold")
    comparators = ("Fernandez-Ayala", "Jabbari Asl", "Annealed planner", "Central planner")
    for plant in ("linear", "bilinear", "mobile", "drone"):
        print(f"\n{plant.upper()}")
        fits = [row for seed in seeds for row in read_csv(seed / plant / "fit.csv")]
        scores = [row for seed in seeds for row in read_csv(seed / plant / "scores.csv") if row["split"] == "test"]
        selected = [row for row in fits if row["method"] in proposed and row["selected"] == "True"]
        lifted = [row for row in selected if row["method"] == proposed[0]]
        constant = [row for row in fits if row["method"] == "Fernandez-Ayala"]
        active_count = [int(row["ioc_active_input_rows"]) for row in lifted]
        print("Measured ranks:", sorted({(row["regressor_rank"], row["regressor_dimension"]) for row in lifted}))
        print("Expert-transition NRMSE, proposed:", mean(float(row["test_expert_one_step_nrmse"]) for row in lifted))
        print("Expert-transition NRMSE, constant-cost:", mean(float(row["test_expert_one_step_nrmse"]) for row in constant))
        print("Active-input row range:", min(active_count), max(active_count))
        print("Optimal selected inverse solves:", sum(row["ioc_status"] == "optimal" for row in selected), "/", len(selected))
        for method in proposed + comparators:
            for mode in ("OL", "RH"):
                rows = [row for row in scores if row["method"] == method and row["mode"] == mode]
                completed = [row for row in rows if not row["failure"]]
                stationary = sum(float(row["stationary_fraction"]) == 1 for row in completed)
                print(f"{method}, {mode}: stationary {stationary}, completed {len(completed)}, total {len(rows)}")
        for method in proposed + comparators[:1]:
            for mode, metric in (("OL", "prediction_nrmse"), ("RH", "prediction_nrmse"), ("RH", "control_rmse"), ("RH", "q_value_nrmse")):
                match = next(row for row in summary if row["scope"] == "test" and row["system"] == plant and row["method"] == method and row["mode"] == mode and row["metric"] == metric)
                print(f"{method}, {mode}, {metric}: {match['seed_mean']}")


if __name__ == "__main__":
    main()
