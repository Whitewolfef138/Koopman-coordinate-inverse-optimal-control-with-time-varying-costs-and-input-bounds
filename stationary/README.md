# Stationary unicycle control experiment

This experiment asks whether allowing a cubic phase law induces spurious time variation when the expert has a constant state penalty. The simulator uses a single state-cost coefficient equal to the arithmetic mean of the four physical unicycle coefficients in [systems.py](../koopman_revision/systems.py). The time step, horizon, effort weights, actuator constraints and nominal sensor errors are unchanged. Each seed reuses the initial states, split assignments and measurement-error draws of the original unicycle experiment. Expert controls and trajectories are generated afresh under the stationary objective.

From the package root, run

```sh
python stationary_control.py --jobs 2 --out regenerated-stationary
```

To recompute the aggregate tables from the supplied seed summaries, run

```sh
python stationary_control.py --summarize
```

## Validation

1. Fit the shared uncertainty-weighted TLS predictor on 70 measured demonstrations. Select its ridge from the original four candidates by pooled validation rollout NRMSE across the two propagation rules.
2. Fit constant and cubic positive semidefinite penalties with the physical adjoint and the one-sided stationarity residual, each with the two regularization pairs used in the main experiment.
3. For each degree, retain the regularization pair minimizing measured validation command RMSE. The degree with the smaller validation RMSE provides the validation-selected controller. All choices use the 15 validation trajectories.
4. Evaluate both degree-specific controllers in open loop on the 15 untouched test starts, using the same planning budget and finite input bounds. Each gap uses the new stationary expert as its reference. The validation-selected result reuses the corresponding degree-specific score.

## Fixed-state phase probe

For each held-out start, hold its clean physical state fixed at all 120 phases. Evaluate the fitted state penalty and subtract its value at the goal separately at each phase. Divide the resulting peak-to-peak range by the true constant-expert state penalty at that start. A score of zero indicates a phase-invariant profile for that probe. The score is a fraction, while the objective gap is a percentage. All 15 test starts contribute to this diagnostic regardless of controller performance.

## Files

- [Seed means](seed_means.csv) and [aggregate results](summary.csv) report performance, solver coverage and phase variation. Standard deviations are computed across five equally weighted seed means.
- `seed-*/dynamics.csv` gives all four predictor candidates and `selection.csv` gives the four cost candidates. The `selected` column identifies the winner within each degree. The `selected_degree_and_ridge` column identifies the overall validation choice.
- `seed-*/test-0.csv` and `test-3.csv` give held-out open-loop scores and the fixed-state diagnostic.
- `seed-*/fit.npz` contains the selected predictor, both fitted coefficient arrays, the expert coefficient, clean and measured trajectories, split indices and fixed-state profiles for both degrees. Each `profile_*` array has 15 rows corresponding to the ordered `test` indices and 120 columns in stage order.
