# Selected matrices, demonstration splits and stage-value errors

This archive reconstructs the selected fits for five seeds (20261121–20261125). The fitting script uses only the measured training trajectories and settings selected in the corresponding `results/seed-*/<system>/fit.csv`. The held-out demonstrations enter scoring and consistency checks. Each of the 20 files contains 100 clean and noisy trajectories with their original split assignments.

## Reproduction

From the repository root with the documented Python environment active, recompute the scores from the supplied matrices in a few seconds with

```sh
python archive_fits.py --score-only
```

To regenerate demonstrations and fitted matrices into a fresh directory, use

```sh
python archive_fits.py --jobs 2 --out regenerated-fits
```

Supply `--results regenerated-results` to take selections and cross-checks from a new complete benchmark run instead of the archived run. The script defaults to one process and limits BLAS threads to one unless the environment specifies otherwise. It leaves Clarabel's thread settings at their defaults. Solver tolerances, linear algebra libraries and hardware can affect the last digits and solver flags. The stored statuses include the selected lifted quadrotor fit marked `optimal_inaccurate` for seed 20261122.

## Matrix conventions

Load a file with NumPy. For instance, the following reconstructs the manifold-aware stage matrices along all 15 held-out unicycle demonstrations.

```python
import numpy as np
from koopman_revision.systems import SYSTEMS, phase_matrices

system = SYSTEMS["mobile"]
with np.load("fits/seed-20261121/mobile.npz") as fit:
    x = fit["states"][fit["test"]]
    z = system.lift(x[:, :-1])
    Q = phase_matrices(fit["manifold"], system.horizon)
    print(x.shape, z.shape, Q.shape)
```

| Key | Contents |
| --- | --- |
| `train`, `validation`, `test` | Zero-based row indices of the three disjoint sets of 70, 15 and 15 trajectories |
| `states`, `controls` | Clean goal-relative state paths of length T+1 and physical input paths of length T |
| `measured_states`, `measured_controls` | Same paths after the sampled measurement errors |
| `A`, `B` | Selected shared predictor with input matrices indexed by the first axis of B. The decoder takes the first n coordinates. |
| `lifted`, `manifold` | Ordered Bernstein coefficient matrices in lifted coordinates for the two proposed fits. The annealed planner reuses `lifted`. |
| `Af`, `Bf`, `C`, `fernandez` | Transferred Fernández-Ayala dynamics in physical input units, fitted decoder and stationary cost |
| `Qj`, `Rj` | HJB transfer's stationary physical-coordinate pair used for planning with the simulator |
| `jabbari`, `jabbari_scale` | HJB state matrix embedded in lifted coordinates for scoring and the corresponding scale factor. For the unicycle this factor equals tr(R)/tr(Rj). For other systems it equals one. |
| `constant`, `stationarity`, `uncertainty` | Linear and quadrotor ablation costs for constant PSD, stationarity weight 1 and tripled assumed input noise, respectively |
| `Au`, `Bu` | Linear and quadrotor predictors for the tripled noise assumption. The other two ablations share A and B. |
| `*_status`, `*_objective` | Clarabel status and achieved cost-fitting objective for each proposed fit and ablation |
| `prediction_difference` | Absolute deviation of the reproduced proposed predictor's held-out one-step NRMSE from the archived result at fit time |

All state-cost arrays other than `Qj` have shape (degree+1, lift dimension, lift dimension). The first axis of a constant cost has length one. The true cost coefficients, known effort penalty, dynamics and dictionary for every system are defined in [systems.py](../koopman_revision/systems.py).

## Scores and checks

[Case scores](stage_value_cases.csv) contain one relative stage-value error per fitted objective and clean test demonstration. Every test case is included regardless of whether a learned controller completed the task or met a stationarity test. For each stage from 0 to T−1, the script subtracts the state penalty at the goal from the penalty at the clean expert state, separately for the expert and fitted costs. The Euclidean norm of the difference of these two profiles is divided by the norm of the centered expert profile. This comparison excludes effort terms. A difference in profiles alone does not establish a difference in optimal decisions.

[Summary](stage_value_summary.csv) reports all five seed means, their arithmetic mean, sample standard deviation and number of trajectories. The 22 system–fit combinations each have 75 scores. A forward planner that reuses the same objective has the same stage-value error. The case and summary files supersede execution-filtered stage-value averages in the historical forward-run reports.

[Reconstruction checks](reconstruction_checks.csv) compare independently recomputed scores with every originally recorded fitted-cost score, including repeated execution modes and shared fits. The checks also compare selected inverse objectives and one-step predictor errors with the original fit logs. These comparisons do not select or filter any new score.
