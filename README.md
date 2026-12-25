# Koopman-coordinate inverse optimal control with time-varying costs and input bounds

Reproducibility package for the *Nonlinear Dynamics* manuscript by Ehsan Forootan and Behzad Ahi. All data are simulated. The package contains clean and measured trajectories, split indices, fitted matrices, held-out scores, additional experiments and figure scripts. The repository edition also includes the two-column manuscript in `paper/`. The journal supplement omits that duplicate copy.

## Inspect the evidence

| Question | Results | Code |
| --- | --- | --- |
| Which costs can the measurements distinguish? | [Interior ranks](sensitivity/ranks.csv), [spectra](sensitivity/spectra.csv), [paired cost differences](sensitivity/contrast_summary.csv) | [sensitivity.py](sensitivity.py) |
| How well do the penalties reproduce expert stage values? | [Five seed means per fit](fits/stage_value_summary.csv), [all 1,650 scores](fits/stage_value_cases.csv), [archived matrices](fits/README.md) | [archive_fits.py](archive_fits.py) |
| When does relifting improve forecasts? | [Common-input errors and Jacobian errors](sensitivity/common_summary.csv), [horizon profiles](sensitivity/common.csv) | [sensitivity.py](sensitivity.py) |
| Which changes matter on the unicycle? | [Matched comparisons](matched/README.md), [gaps](matched/summary.csv), [sensor noise](matched/dynamics.csv), [activity labels](matched/activity.csv) | [matched_unicycle.py](matched_unicycle.py) |
| Does validation detect a stationary expert? | [Regenerated expert and degree selection](stationary/README.md) | [stationary_control.py](stationary_control.py) |
| How sensitive are the flight results to solver success? | [Paired cases](coverage/paired_gaps.csv), [residuals](coverage/outside_tolerance.csv), [crossed fits and planners](sensitivity/cross_flight.csv) | [coverage_analysis.py](coverage_analysis.py), [cross_flight.py](cross_flight.py) |
| Does the noiseless example satisfy the rank tests? | [Singular values and maximum errors](coverage/noiseless.csv) | [coverage_analysis.py](coverage_analysis.py) |

## Reproduce from the supplied data

Use Python 3.11 in the package root. The dependency versions are pinned in [pyproject.toml](pyproject.toml). The following commands regenerate summaries and figures in place. Use a separate working copy to preserve a pristine archive.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest
python archive_fits.py --score-only
python sensitivity.py
python coverage_analysis.py
python matched_unicycle.py --summarize
python stationary_control.py --summarize
python cross_flight.py --summarize
```

For faster plotting, `python sensitivity.py --plots-only` reuses the saved spectra and forecast errors. Run `python coverage_analysis.py --tasks noiseless` to print the noiseless singular values and trajectory deviations alone. The tests include checks on cost equivalence, physical gradients and the independence of stage-value scoring from controller completion.

### Figures and manuscript

Figures 1–3 are `spectra.pdf`, `phase.pdf` and `closure.pdf` in `sensitivity/`. Figure 4 and Fig. C1 are `benchmark.pdf` and `expert_splits.pdf` in `coverage/`. These scripts use the same test starts and training splits as the tables. The coverage panel counts unsuccessful trials without drawing an unavailable flight path. The historical modules `koopman_revision.report` and `koopman_revision.expert_splits` produce exploratory displays. Use the scripts above for the journal figures.

In the repository edition, the following commands refresh the assets and compile the paper with a full TeX Live installation.

```sh
cp sensitivity/spectra.pdf sensitivity/phase.pdf sensitivity/closure.pdf paper/
cp coverage/benchmark.pdf coverage/expert_splits.pdf paper/
(cd paper/graphics && pdflatex -interaction=nonstopmode -halt-on-error graphical-abstract.tex)
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main-nonlinear-dynamics.tex)
```

## Regenerate the simulations

The main benchmark uses seeds 20261121 through 20261125. Each plant and seed has 100 demonstrations split by whole trajectory into 70 training, 15 validation and 15 test cases. The plant equations, initial-state distributions, dictionaries, actuator limits, measurement radii and expert costs are in [systems.py](koopman_revision/systems.py). The estimator and adjoints are in [proposed.py](koopman_revision/proposed.py). [BASELINES.md](BASELINES.md) documents the comparator adaptations.

| System key | Plant | States / commands / observables | Step / stages | Generating degree |
| --- | --- | --- | --- | --- |
| linear | Linear plant | 3 / 2 / 4 | 0.10 s / 28 | 3 |
| bilinear | Triangular bilinear plant | 2 / 1 / 2 | 0.10 s / 35 | 1 with trace constraint |
| mobile | Unicycle | 3 / 2 / 6 | 0.10 s / 120 | 3 |
| drone | Quadrotor | 12 / 4 / 19 | 0.05 s / 32 | 3 |

The full benchmark performs repeated nonlinear optimizations and semidefinite fits. A small pipeline check uses `python -m koopman_revision --system linear --smoke --no-ablation --results smoke-results`. For the complete benchmark, run the following in the same environment.

```sh
python -m koopman_revision --system all --results regenerated-results
python -m koopman_revision.report --results regenerated-results --output generated-report
python archive_fits.py --jobs 2 --results regenerated-results --out regenerated-fits
python coverage_analysis.py --results regenerated-results --fits regenerated-fits --output regenerated-coverage
```

The report command writes the main score summary inside the chosen results directory. To regenerate all subsequent analyses with new data, use a fresh working copy with the new results and fits as `results/` and `fits/`. Run `python sensitivity.py` and follow the [matched experiment](matched/README.md) and [stationary expert](stationary/README.md) instructions. For all 150 crossed receding-horizon flights run `python cross_flight.py --output repeated-flight.csv`. The unqualified command writes to `sensitivity/cross_flight.csv`. Different linear algebra or solver builds can change the last digits and convergence status.

## Interpret the scores

- The central open-loop plan uses the simulator and the expert cost at the same start. The percentage gap is 100 times the executed cost divided by the central cost, minus 100. The robot references are numerical solutions, so signed gaps can be negative.
- In `results/seed-*/<system>/`, `fit.csv` records model and inverse selections, `scores.csv` records controller outcomes, and `ablation.csv` contains the linear and flight interventions where applicable. `rollouts.npz` stores completed paths. The failure field records incomplete attempts. A solver pass requires the projected-gradient criterion at every solve. Pose success requires completion within 5 cm and 5 degrees of the target.
- [Main summaries](results/summary.csv) average per-seed means. The stage-value field `q_value_nrmse` uses each clean expert path even when execution fails. In this release the 236 originally blank values for failed trials were filled from the archived costs and demonstrations. Execution fields for those failures remain missing. The primary table for this metric is [Table D1 data](fits/stage_value_summary.csv).
- The common-input analysis uses the same clean commands for both predictors. The free and physical fields in `common.csv` store normalized mean squared errors at each successor. The defect field stores the mean squared distance from the relifted state. Figure 3 pools squared errors before taking square roots. Table 4 averages the five per-seed root mean square errors.
- The inverse problem can have several equivalent costs. Control gaps, stage values and pairwise cost differences answer different questions. The main comparison gives the proposed estimators the generating degree. The validation-selected and stationary-expert experiments examine that assumption separately.
