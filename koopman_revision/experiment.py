"""Generate expert trajectories, fit on training data and score held-out executions."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import fernandez, proposed
from .control import central_planner, execute, learned_stage, Planner, plant_planner, rollout
from .systems import phase_matrices, SYSTEMS


SEED = 20261121
SEEDS = tuple(range(SEED, SEED + 5))
MODES = ("OL", "RH")
CENTRAL = "Central planner"
LIFTED = "Proposed lifted"
MANIFOLD = "Proposed manifold"
FERNANDEZ = "Fernandez-Ayala"
JABBARI = "Jabbari Asl"
ANNEALED = "Annealed planner"
MOBILE_RIDGES = (1e-5, 1e-3, 1e-2, 1e-1)
SCORE_FIELDS = (
    "method", "mode", "split", "case", "objective", "gap_pct", "control_rmse",
    "prediction_nrmse", "terminal_state", "position_error", "attitude_error",
    "q_value_nrmse", "stationary_fraction", "max_stationarity", "seconds",
    "input_energy", "bound_fraction", "failure",
)


@dataclass
class Demonstrations:
    states: np.ndarray
    controls: np.ndarray
    measured_states: np.ndarray
    measured_controls: np.ndarray
    split: dict


def generate(system, seed=SEED, counts=(70, 15, 15)):
    """Use one expert per plant and keep whole trajectories in one split."""
    starts_rng, split_rng, noise_rng = [np.random.default_rng(s)
                                      for s in np.random.SeedSequence(seed).spawn(3)]
    count = sum(counts)
    planner = central_planner(system, phase_matrices(system.coefficients, system.horizon))
    plans, states = [], []
    for index, initial in enumerate(system.starts(starts_rng, count)):
        plan = planner.solve(initial)
        if not plan.stationary:
            raise RuntimeError(f"{system.key} expert case {index} residual {plan.residual:.3g}")
        plans.append(plan)
        states.append(rollout(system, initial, plan.controls))
    x = np.asarray(states)
    u = np.array([plan.controls for plan in plans])

    perturbations = noise_rng.normal(size=x.shape)
    perturbations /= np.linalg.norm(perturbations, axis=-1, keepdims=True)
    perturbations *= noise_rng.random(x.shape[:-1] + (1,))**(1 / system.n)
    measured_x = x + system.state_noise * perturbations
    measured_u = u + noise_rng.uniform(-system.input_noise, system.input_noise, size=u.shape)
    permutation = split_rng.permutation(count)
    ids = np.split(permutation, np.cumsum(counts)[:-1])
    split = dict(zip(("train", "validation", "test"), (np.sort(a) for a in ids)))
    return Demonstrations(x, u, measured_x, measured_u, split)


def _planner(system, A, B, coefficients, manifold, decoder=None):
    stages = learned_stage(system.lift, A, B, manifold=manifold, decoder=decoder)
    R = system.R if system.input_diagonal is not None else None
    return Planner(*stages, phase_matrices(coefficients, system.horizon), system.bounds, R=R)


def _fit_kwargs(system, degree):
    return {
        "degree": degree,
        "gamma": 10.,
        "active_tolerance": 3 * system.input_noise,
        "trace": system.trace,
    }


def _validation_rmse(planner, data):
    error = [
        planner.solve(data.measured_states[i, 0]).controls - data.measured_controls[i]
        for i in data.split["validation"]
    ]
    return float(np.sqrt(np.mean(np.square(error))))


def _model_validation_nrmse(system, data, A, B):
    """Score both learned rollouts using only measured validation inputs and states."""
    validation = data.split["validation"]
    states, controls = data.measured_states[validation], data.measured_controls[validation]
    free = physical = system.lift(states[:, 0])
    squared_error = 0.
    for k in range(system.horizon):
        command = controls[:, k]
        F = A + np.einsum("ai,ijk->ajk", command, B)
        free = (F @ free[..., None])[..., 0]
        physical = (F @ physical[..., None])[..., 0][:, :system.n]
        for forecast in (free[:, :system.n], physical):
            squared_error += np.square((forecast - states[:, k + 1]) / system.radius).sum()
        physical = system.lift(physical)
    return float(np.sqrt(squared_error / (2 * controls.shape[0] * system.horizon * system.n)))


def _fit_shared_model(system, data, x, u):
    ridges = MOBILE_RIDGES if system.key == "mobile" else (1e-5,)
    candidates, records = [], []
    for ridge in ridges:
        A, B, stats = proposed.fit_dynamics(
            system.lift, x, u, system.state_noise, system.input_noise, system.bounds, ridge=ridge,
        )
        if len(ridges) == 1:
            return A, B, stats, records
        error = _model_validation_nrmse(system, data, A, B)
        stats.update(model_ridge=ridge, model_validation_rollout_nrmse=error)
        candidates.append((error, A, B, stats))
    best = min(candidates, key=lambda candidate: candidate[0])
    for candidate in candidates:
        records.append(dict(candidate[3], method="Proposed dynamics", selected=candidate is best))
    _, A, B, stats = best
    return A, B, stats, records


def physical_prediction_nrmse(system, data, A, B, decoder=None):
    """One-step error on held-out expert trajectories with clean observations."""
    test = data.split["test"]
    states = data.states[test]
    lifted = system.lift(states[:, :-1])
    forecast = lifted @ A.T + np.einsum(
        "ati,ijk,atk->atj", data.controls[test], B, lifted
    )
    physical = forecast[..., :system.n] if decoder is None else forecast @ decoder.T
    return float(np.sqrt(np.mean(((physical - states[:, 1:]) / system.radius)**2)))


def state_cost(x, Q):
    return np.einsum("ki,kij,kj->k", x[:-1], Q, x[:-1])


def _input_cost(system, controls):
    if system.input_diagonal is None:
        return np.square(controls).sum()
    return np.einsum("ki,ij,kj->", controls, system.R, controls)


def stage_value_error(system, x, Q, fitted_Q):
    """Compare centered state penalties on the clean demonstration before planning."""
    target = np.zeros(system.n)
    def centered(path, goal, schedule):
        return state_cost(path, schedule) - np.einsum("i,kij,j->k", goal, schedule, goal)
    truth = centered(x, target, Q)
    fitted = truth if fitted_Q is None else centered(system.lift(x), system.lift(target), fitted_Q)
    denom = np.linalg.norm(truth)
    return float(np.linalg.norm(fitted - truth) / denom) if denom else np.nan


def _score(system, data, i, plan, Q, fitted_Q):
    x, u = data.states[i], data.controls[i]
    goal = np.asarray(system.goal)
    expert_cost = state_cost(x, Q)
    objective_expert = .5 * (expert_cost.sum() + _input_cost(system, u))
    states, controls = plan.actual, plan.controls
    objective = .5 * (state_cost(states, Q).sum() + _input_cost(system, controls))
    result = {
        "objective": objective,
        "gap_pct": 100 * (objective / objective_expert - 1) if objective_expert > 0 else np.nan,
        "control_rmse": np.sqrt(np.mean((controls - u)**2)),
        "prediction_nrmse": np.sqrt(np.mean(((states - plan.predictions) / system.radius)**2)),
        "terminal_state": np.linalg.norm(states[-1] / system.radius),
        "q_value_nrmse": stage_value_error(system, x, Q, fitted_Q),
        "stationary_fraction": plan.stationary.mean(),
        "max_stationarity": plan.residuals.max(),
        "seconds": plan.seconds,
        "input_energy": system.dt * np.square(controls).sum(),
        "bound_fraction": np.mean(np.abs(controls) >= np.asarray(system.bounds) - 1e-9),
    }
    if system.position_indices:
        result["position_error"] = np.linalg.norm(states[-1, system.position_indices])
    if len(system.attitude_indices) == 1:
        angle = states[-1, system.attitude_indices[0]]
        result["attitude_error"] = abs(np.arctan2(np.sin(angle), np.cos(angle)))
    elif len(system.attitude_indices) == 3:
        indices = list(system.attitude_indices)
        target = Rotation.from_euler("xyz", goal[indices])
        reached = Rotation.from_euler("xyz", states[-1, indices] + goal[indices])
        result["attitude_error"] = (target.inv() * reached).magnitude()
    return result


def _write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _test(system, data, name, planner, q_true, q_fitted, modes=MODES):
    n_test = len(data.split["test"])
    paths = np.full((len(modes), n_test, system.horizon + 1, system.n), np.nan)
    actions = np.full((len(modes), n_test, system.horizon, system.m), np.nan)
    scores = []
    for j, case in enumerate(data.split["test"]):
        initial = data.states[case, 0]
        value_error = stage_value_error(system, data.states[case], q_true, q_fitted)
        for k, mode in enumerate(modes):
            try:
                result = execute(system, planner, initial, feedback=(mode == "RH"))
                row = _score(system, data, case, result, q_true, q_fitted)
                paths[k, j], actions[k, j] = result.actual, result.controls
            except (ValueError, FloatingPointError) as exc:
                print(f"{system.key} {name} {mode} case {case}: {exc}", flush=True)
                row = {"stationary_fraction": 0., "failure": str(exc)}
            row.update(method=name, mode=mode, split="test", case=case, q_value_nrmse=value_error)
            scores.append(row)
    return scores, paths, actions


def run(system, root, seed=SEED, counts=(70, 15, 15), ablate=True):
    from .annealed import AnnealedPlanner
    from .jabbari import fit as fit_jabbari

    directory = root / f"seed-{seed}" / system.key
    directory.mkdir(parents=True, exist_ok=True)
    print(f"{system.key}, seed {seed}: solving {sum(counts)} expert plans", flush=True)
    data = generate(system, seed, counts)
    train = data.split["train"]
    x, u = data.measured_states[train], data.measured_controls[train]
    Q = phase_matrices(system.coefficients, system.horizon)
    R = system.R
    degree = len(system.coefficients) - 1
    A, B, model_stats, model_fits = _fit_shared_model(system, data, x, u)
    print(f"{system.key}: fitted dynamics {model_stats}", flush=True)
    settings = (((1e-6, 1e-8), (1e-4, 1e-6)) if system.state_noise or system.input_noise
                else ((0., 0.),))
    tests = [(CENTRAL, central_planner(system, Q), None)]
    fits = model_fits
    selected = {}

    for method, manifold in ((LIFTED, False), (MANIFOLD, True)):
        candidates = []
        for smooth, ridge in settings:
            coefficient, info = proposed.fit_cost(
                system.lift, A, B, x, u, R, system.bounds, manifold=manifold,
                smooth=smooth, ridge=ridge, **_fit_kwargs(system, degree),
            )
            controller = _planner(system, A, B, coefficient, manifold)
            validation = _validation_rmse(controller, data)
            info.update(method=method, smooth=smooth, ridge=ridge, validation_control_rmse=validation)
            info.update(model_stats)
            candidates.append((validation, controller, info))
        best = min(candidates, key=lambda row: row[0])
        for row in candidates:
            row[2]["selected"] = row is best
            fits.append(row[2])
        selected[method] = best[2]
        tests.append((method, best[1], best[1].Q))
        print(f"{system.key}: {method} validation input RMSE {best[0]:.5g}", flush=True)

    if system.input_diagonal is None:
        Af, Bf, C, Qf, info = fernandez.fit(system.lift, x, u)
    else:
        # Algorithm 1 uses the identity penalty in the normalized inputs v = L.T u.
        L = np.linalg.cholesky(R)
        Af, Bv, C, Qf, info = fernandez.fit(system.lift, x, u @ L)
        Bf = np.einsum("ji,ipq->jpq", L, Bv)
    controller = _planner(system, Af, Bf, Qf[None], True, decoder=C)
    info.update(method=FERNANDEZ, selected=True, validation_control_rmse=_validation_rmse(controller, data))
    fits.append(info)
    tests.append((FERNANDEZ, controller, controller.Q))

    policy_seed, sampling_seed = np.random.SeedSequence([seed, 113]).spawn(2)
    Qj, Rj, info = fit_jabbari(system, x, u, seed=policy_seed)
    jabbari_controller = plant_planner(system, phase_matrices(Qj[None], system.horizon), Rj)
    lifted_Qj = np.zeros((1, system.lift.dimension, system.lift.dimension))
    # Compare state-cost values in the expert's cost units. Joint positive scaling
    # is unidentifiable in the stationary inverse problem and leaves planning invariant.
    lifted_Qj[0, :system.n, :system.n] = (
        Qj if system.input_diagonal is None else Qj * (np.trace(R) / np.trace(Rj))
    )
    info.update(method=JABBARI, selected=True,
                validation_control_rmse=_validation_rmse(jabbari_controller, data))
    fits.append(info)
    tests.append((JABBARI, jabbari_controller, phase_matrices(lifted_Qj, system.horizon)))

    lifted_controller = next(planner for name, planner, _ in tests if name == LIFTED)
    annealed = AnnealedPlanner(system.lift, A, B, lifted_controller.Q, system.bounds,
                              R=R if system.input_diagonal is not None else None, seed=sampling_seed)
    tests.append((ANNEALED, annealed, annealed.Q))

    scores, paths, actions = [], [], []
    for name, planner, fitted_Q in tests:
        print(f"{system.key}: testing {name}", flush=True)
        rows, actual, control = _test(system, data, name, planner, Q, fitted_Q)
        scores.extend(rows)
        paths.append(actual)
        actions.append(control)
    ablation = []
    if ablate and system.key in ("linear", "drone"):
        best = selected[MANIFOLD]
        ablation = [dict(row, method="Selected cubic", fit_status=best["ioc_status"]) for row in scores
                    if row["method"] == MANIFOLD and row["mode"] == "OL"]
        variants = (("Constant cost", 0, 10., 1.),
                    ("Stationarity weight 1", degree, 1., 1.),
                    ("Input uncertainty x3", degree, 10., 3.))
        for label, basis_degree, gamma, noise_factor in variants:
            print(f"{system.key}: ablation {label}", flush=True)
            Aa, Ba = A, B
            if noise_factor != 1.:
                Aa, Ba, _ = proposed.fit_dynamics(
                    system.lift, x, u, system.state_noise, system.input_noise * noise_factor, system.bounds,
                )
            kwargs = _fit_kwargs(system, basis_degree)
            kwargs["gamma"] = gamma
            coefficient, diagnostics = proposed.fit_cost(
                system.lift, Aa, Ba, x, u, R, system.bounds, manifold=True,
                smooth=best["smooth"], ridge=best["ridge"], **kwargs,
            )
            planner = _planner(system, Aa, Ba, coefficient, True)
            rows, _, _ = _test(system, data, label, planner, Q, planner.Q, modes=("OL",))
            ablation.extend(dict(row, fit_status=diagnostics["ioc_status"]) for row in rows)

    proposed_prediction = physical_prediction_nrmse(system, data, A, B)
    fernandez_prediction = physical_prediction_nrmse(system, data, Af, Bf, C)
    for fit in fits:
        if fit["method"] in (LIFTED, MANIFOLD):
            fit["test_expert_one_step_nrmse"] = proposed_prediction
        if fit["method"] == FERNANDEZ:
            fit["test_expert_one_step_nrmse"] = fernandez_prediction
    keys = tuple(dict.fromkeys(key for row in fits for key in row))
    _write_csv(directory / "fit.csv", fits, keys)
    _write_csv(directory / "scores.csv", scores, SCORE_FIELDS)
    np.savez_compressed(directory / "rollouts.npz", labels=[name for name, *_ in tests],
                        modes=MODES, actual=np.array(paths), controls=np.array(actions),
                        test_cases=data.split["test"])
    if ablation:
        _write_csv(directory / "ablation.csv", ablation, (*SCORE_FIELDS, "fit_status"))
    else:
        (directory / "ablation.csv").unlink(missing_ok=True)
    print(f"{system.key}, seed {seed}: finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=(*SYSTEMS, "all"), default="all")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int,
                        help="Run a single seed. The full benchmark uses seeds 20261121–20261125.")
    parser.add_argument("--smoke", action="store_true", help="Run 8/2/2 cases. Use a separate results path.")
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args()
    systems = SYSTEMS.values() if args.system == "all" else (SYSTEMS[args.system],)
    counts = (8, 2, 2) if args.smoke else (70, 15, 15)
    seeds = (args.seed,) if args.seed is not None else (SEED,) if args.smoke else SEEDS
    for seed in seeds:
        for system in systems:
            run(system, args.results, seed, counts, not args.no_ablation)


if __name__ == "__main__":
    main()
