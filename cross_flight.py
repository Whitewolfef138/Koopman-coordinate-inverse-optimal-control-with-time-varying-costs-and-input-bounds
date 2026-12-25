"""Cross each selected inverse fit with the opposite forward map on the quadrotor."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from koopman_revision.experiment import SEEDS, Demonstrations, _planner, _test, SCORE_FIELDS
from koopman_revision.systems import SYSTEMS, phase_matrices


def run(seed):
    s = SYSTEMS["drone"]
    with np.load(f"fits/seed-{seed}/drone.npz") as d:
        data = Demonstrations(d["states"], d["controls"], d["measured_states"],
                              d["measured_controls"], {k:d[k] for k in ("train","validation","test")})
        q = phase_matrices(s.coefficients,s.horizon)
        rows = []
        for fit,physical in (("lifted",True),("manifold",False)):
            p = _planner(s,d["A"],d["B"],d[fit],physical)
            scores,_,_ = _test(s,data,fit+" inverse",p,q,p.Q,modes=("RH",))
            for r in scores:
                rows.append(dict(r,seed=seed,physical_forward=physical))
            ok = [r for r in scores if not r.get("failure")]
            print(seed,fit,len(ok),sum(r["stationary_fraction"]==1 for r in ok),
                  np.mean([r["gap_pct"] for r in ok]),flush=True)
        return rows


def summarize(path):
    """Use the same equally weighted seed means as the main study."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for label in ("lifted inverse", "manifold inverse"):
        means = []
        n = passed = 0
        for seed in SEEDS:
            group = [r for r in rows if r["method"] == label and int(r["seed"]) == seed]
            if len(group) != 15 or len({r["case"] for r in group}) != 15:
                raise ValueError(f"Expected 15 distinct starts for {label} on seed {seed}")
            valid = [r for r in group if not r["failure"]]
            n += len(valid)
            passed += sum(float(r["stationary_fraction"]) == 1 for r in valid)
            if valid:
                means.append(np.mean([float(r["gap_pct"]) for r in valid]))
        print(f"{label} with opposite planner, {n}/75 completed, {passed}/75 passed, "
              f"mean gap {np.mean(means):.6g}% across {len(means)} splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true", help="Use the supplied trial scores.")
    parser.add_argument("--output", type=Path, default=Path("sensitivity/cross_flight.csv"))
    args = parser.parse_args()
    if not args.summarize:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=("seed", "physical_forward", *SCORE_FIELDS))
            writer.writeheader()
            with ProcessPoolExecutor(max_workers=2) as pool:
                for rows in pool.map(run, SEEDS):
                    writer.writerows(rows)
                    f.flush()
    summarize(args.output)
