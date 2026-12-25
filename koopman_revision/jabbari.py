"""Sampled-data transfer of Jabbari Asl and Uchibe (arXiv v2), Algorithm 2."""

import casadi as ca
import numpy as np


def _symmetric_basis(size):
    """A Frobenius-orthonormal basis for the quadratic value and state costs."""
    rows, columns = np.triu_indices(size)
    indices = np.arange(len(rows))
    value = np.where(rows == columns, 1., 1. / np.sqrt(2.))
    basis = np.zeros((len(rows), size, size))
    basis[indices, rows, columns] = value
    basis[indices, columns, rows] = value
    return basis


def _matrix(weights, basis):
    return np.einsum("p,pij->ij", weights, basis)


def input_dynamics(system, states):
    """Recover the known input map from an input-affine Euler update."""
    x = ca.SX.sym("x", system.n)
    u = ca.SX.sym("u", system.m)
    derivative = ca.jacobian(system.step_function(x, u), u) / system.dt
    g = ca.Function("input_dynamics", [x, u], [derivative])
    values = g.map(len(states))(states.T, np.zeros((system.m, len(states))))
    return np.asarray(values).reshape(system.n, len(states), system.m).transpose(1, 0, 2)


def _policy_rmse(design, controls, value_weights, R):
    predicted = -.5 * np.linalg.solve(R, (design @ value_weights).T).T
    return float(np.sqrt(np.mean((predicted - controls)**2)))


def _positive_definite(matrix):
    if not np.isfinite(matrix).all():
        return False
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True


def _policy_fit(design, controls, basis, R, weights, rng, updates, tolerance):
    """Stochastic gradient steps (15), (25), and (26) on individual records."""
    size = len(controls)
    fit_R = R.shape[0] > 1
    checkpoint = 200
    best = (_policy_rmse(design, controls, weights, R), weights.copy(), R.copy())
    recent = []
    for step, index in enumerate(rng.integers(size, size=updates), 1):
        sample = design[index]
        R_inv_design = np.linalg.solve(R, sample)
        policy = -.5 * R_inv_design @ weights
        error = policy - controls[index]
        # Normalize per-sample learning gains while retaining the source directions.
        delta_value = .4 * (R_inv_design.T @ error) / max(np.sum(R_inv_design**2), 1e-10)
        delta_R = np.zeros_like(R)
        if fit_R:
            direction = np.outer(np.linalg.solve(R, policy), error)
            delta_R = .015 * (direction + direction.T) / max(1., policy @ policy)

        recent.append(float(error @ error) / R.shape[0])
        # Reduce both gains if the tentative value or input cost leaves the PD cone.
        for factor in (1., .5, .25, .125, .0625, .03125, .015625):
            candidate_weights = weights + factor * delta_value
            candidate_R = R + factor * delta_R
            if _positive_definite(_matrix(candidate_weights, basis)) and _positive_definite(candidate_R):
                weights, R = candidate_weights, candidate_R
                break

        if step % checkpoint == 0 or step == updates:
            rmse = _policy_rmse(design, controls, weights, R)
            if rmse < best[0]:
                best = (rmse, weights.copy(), R.copy())
            if max(recent) <= tolerance**2:
                break
            recent.clear()
    return (*best, step)


def fit(system, states, controls, *, updates=8_000, seed=57231, policy_tolerance=.01):
    """Fit stationary quadratic Q and R using sampled expert trajectories.

    The integral HJB uses one sample interval, rectangular quadrature of
    state features, and zero-order-held controls. Source positivity retries
    have a finite budget. An indefinite least-squares result is returned raw
    and marked as incompatible with the source positivity test.
    """
    states, controls = np.asarray(states, dtype=float), np.asarray(controls, dtype=float)
    if states.ndim != 3 or controls.ndim != 3 or min(controls.shape) < 1:
        raise ValueError("Expected nonempty trajectory arrays")
    if states.shape != (len(controls), controls.shape[1] + 1, system.n) or controls.shape[2] != system.m:
        raise ValueError("State and control arrays must match the system and have one more state than control")
    if not (np.isfinite(states).all() and np.isfinite(controls).all() and system.dt > 0):
        raise ValueError("The measurements must be finite and the time step positive")
    if updates < 1 or policy_tolerance <= 0:
        raise ValueError("The policy update budget and tolerance must be positive")

    current = states[:, :-1].reshape(-1, system.n)
    following = states[:, 1:].reshape(-1, system.n)
    u = controls.reshape(-1, system.m)
    state_scale = np.maximum(np.sqrt(np.mean(current**2, axis=0)), 1e-8)
    x, successor = current / state_scale, following / state_scale
    basis = _symmetric_basis(system.n)
    g = input_dynamics(system, current) / state_scale[None, :, None]
    design = 2 * np.einsum("tni,pnj,tj->tip", g, basis, x, optimize=True)
    if not np.isfinite(design).all():
        raise FloatingPointError("The continuous-time input Jacobian produced nonfinite policy features")
    features = np.einsum("ti,pij,tj->tp", x, basis, x, optimize=True)
    delta_features = features - np.einsum("ti,pij,tj->tp", successor, basis, successor, optimize=True)
    identity_weights = np.trace(basis, axis1=1, axis2=2)
    initial_policy_rms = np.sqrt(np.mean((.5 * design @ identity_weights)**2))
    initial_scale = max(np.linalg.norm(u) / np.sqrt(u.size), 1e-8) / max(initial_policy_rms, 1e-8)
    rng = np.random.default_rng(seed)
    candidates = []
    for retry, multiplier in enumerate((1., .35, 2.5)):
        diag = np.ones(system.m)
        if retry and system.m > 1:
            diag = np.linspace(.8, 1.2, system.m)
            if retry == 2:
                diag = diag[::-1]
        R0 = np.diag(diag)
        rmse, weights, R, iterations = _policy_fit(
            design, u, basis, R0, multiplier * initial_scale * identity_weights,
            rng, updates, policy_tolerance,
        )
        # Remove the common positive scale of the estimated cost pair.
        scale = np.trace(R) / system.m
        R, weights = R / scale, weights / scale
        target = delta_features @ weights / system.dt - np.einsum("ti,ij,tj->t", u, R, u)
        q, _, rank, _ = np.linalg.lstsq(features, target, rcond=None)
        Q = _matrix(q, basis) / np.outer(state_scale, state_scale)
        eigenvalue = float(np.linalg.eigvalsh(Q)[0])
        diagnostic = {
            "policy_rmse": rmse,
            "policy_tolerance": policy_tolerance,
            "policy_within_tolerance": bool(rmse <= policy_tolerance),
            "policy_iterations": iterations,
            "hjb_rank": int(rank),
            "hjb_parameters": len(q),
            "hjb_rmse": float(np.sqrt(np.mean((features @ q - target)**2))),
            "raw_min_eigenvalue": eigenvalue,
            "state_cost_psd": bool(eigenvalue >= -1e-8),
            "input_cost_min_eigenvalue": float(np.linalg.eigvalsh(R)[0]),
        }
        candidates.append((Q, R, diagnostic))
        if diagnostic["state_cost_psd"] and diagnostic["policy_within_tolerance"]:
            break

    Q, R, diagnostic = min(candidates, key=lambda candidate: (
        not candidate[2]["policy_within_tolerance"], not candidate[2]["state_cost_psd"], candidate[2]["policy_rmse"],
    ))
    diagnostic["initializations"] = len(candidates)
    return Q, R, diagnostic
