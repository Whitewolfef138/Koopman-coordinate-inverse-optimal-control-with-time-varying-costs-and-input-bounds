"""Uncertainty-weighted Koopman identification and inverse minimum principle."""

from math import comb

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve_triangular


def bernstein(phase, degree):
    """Evaluate the basis in ascending coefficient order."""
    phase = np.asarray(phase)
    return np.stack([
        comb(degree, j) * phase**j * (1 - phase)**(degree - j)
        for j in range(degree + 1)
    ], axis=-1)


def snapshots(lift, states, controls):
    """Stack current, input-product and successor observables by transition."""
    observables = lift(states)
    current = observables[:, :-1].reshape(-1, lift.dimension).T
    successor = observables[:, 1:].reshape(-1, lift.dimension).T
    inputs = controls.reshape(-1, controls.shape[-1]).T
    return np.vstack([current, *(u * current for u in inputs)]), successor


def measurement_radii(lift, states, controls, state_noise, input_noise, bounds):
    """Frobenius radii for Euclidean state and componentwise input errors."""
    lipschitz, observable_bound = lift.uncertainty_bounds(states, state_noise)
    eta = lipschitz * state_noise
    inputs = controls.reshape(-1, controls.shape[-1])
    observed_bounds = np.abs(inputs).max(axis=0) + input_noise
    supplied_bounds = np.broadcast_to(bounds, observed_bounds.shape)
    input_bounds = np.where(np.isfinite(supplied_bounds), supplied_bounds, observed_bounds)
    product = input_bounds * eta + input_noise * (observable_bound + eta)
    count = inputs.shape[0]
    return (
        float(np.sqrt(count * (eta**2 + product @ product))),
        float(np.sqrt(count) * eta),
    )


def _tls_evaluation(K, X, Y, a, b, ridge):
    residual = Y - K @ X
    factor = cho_factor(b * np.eye(K.shape[0]) + a * K @ K.T, check_finite=False)
    weighted = cho_solve(factor, residual, check_finite=False)
    gram = weighted @ weighted.T
    value = np.sum(residual * weighted) + ridge * np.sum(K**2)
    gradient = -2 * weighted @ X.T - 2 * a * gram @ K + 2 * ridge * K
    return float(value), gradient, factor, weighted, gram


def solve_uncertainty_tls(omega, successor, rho_omega, rho_z, ridge, tolerance=1e-7):
    """Minimize the exact corrected-data trace objective using thin QR.

    The gradient tolerance is applied in the original coordinates. The solver
    makes a local first-order assessment and reports its achieved residual.
    """
    columns = omega.shape[0]
    _, compressed = np.linalg.qr(np.column_stack((omega.T, successor.T)), mode="reduced")
    X, Y = compressed[:, :columns].T, compressed[:, columns:].T
    K0 = np.linalg.lstsq(X.T, Y.T, rcond=None)[0].T
    a, b = rho_omega**2, rho_z**2

    def evaluate(K):
        return _tls_evaluation(K, X, Y, a, b, ridge)

    eigenvalues, vectors = np.linalg.eigh(X @ X.T)
    right = (vectors / np.sqrt(np.maximum(eigenvalues, eigenvalues[-1] * 1e-12))) @ vectors.T
    best = K0.copy()
    initial_value = evaluate(K0)[0]
    iterations = 0
    norm = np.max(np.abs(evaluate(best)[1]))
    for attempt in range(3):
        if norm <= tolerance:
            break
        anchor = best.copy()
        left = np.linalg.cholesky(b * np.eye(len(anchor)) + a * anchor @ anchor.T)

        def model(v):
            return anchor + left @ v.reshape(anchor.shape) @ right

        def objective(v):
            value, gradient, *_ = evaluate(model(v))
            return value, (left.T @ gradient @ right.T).ravel()

        def hessian_product(v, direction):
            K = model(v)
            H = left @ direction.reshape(anchor.shape) @ right
            _, _, factor, weighted, gram = evaluate(K)
            dS = a * (H @ K.T + K @ H.T)
            dweighted = cho_solve(factor, -H @ X - dS @ weighted, check_finite=False)
            dgram = dweighted @ weighted.T + weighted @ dweighted.T
            hessian = -2 * dweighted @ X.T - 2 * a * (dgram @ K + gram @ H) + 2 * ridge * H
            return (left.T @ hessian @ right.T).ravel()

        if anchor.size <= 512 or attempt > 0:
            solver = "BFGS" if anchor.size <= 512 else "L-BFGS-B"
            options = {"maxiter": 2000, "gtol": 1e-10 / 100**attempt}
            if solver == "L-BFGS-B":
                options.update(ftol=1e-15, maxcor=30, maxls=50)
            result = minimize(objective, np.zeros(anchor.size), jac=True, method=solver, options=options)
        else:
            result = minimize(
                objective, np.zeros(anchor.size), jac=True, hessp=hessian_product,
                method="trust-ncg", options={"maxiter": 500, "gtol": 1e-11},
            )
        candidate = model(result.x)
        value, gradient, *_ = evaluate(candidate)
        old_value = evaluate(best)[0]
        new_norm = np.max(np.abs(gradient))
        if value < old_value or (value <= np.nextafter(old_value, np.inf) and new_norm < norm):
            best, norm = candidate, new_norm
        iterations += result.nit

    if not np.isfinite(best).all() or not np.isfinite(norm):
        raise RuntimeError("UCTLS returned a nonfinite estimate or gradient")
    return best, {
        "tls_converged": bool(norm <= tolerance),
        "tls_gradient_inf": float(norm),
        "tls_gradient_tolerance": tolerance,
        "tls_objective": evaluate(best)[0],
        "tls_initial_objective": initial_value,
        "tls_iterations": iterations,
    }


def fit_dynamics(lift, states, controls, state_noise, input_noise, bounds, ridge=1e-5):
    """Fit UCTLS from complete training trajectories and divide K into A and B."""
    states, controls = np.asarray(states), np.asarray(controls)
    input_noise = np.broadcast_to(np.asarray(input_noise, dtype=float), (controls.shape[-1],))
    if not np.isfinite(input_noise).all() or not np.isfinite(state_noise):
        raise ValueError("Measurement bounds must be finite")
    if state_noise < 0 or np.any(input_noise < 0) or ridge < 0:
        raise ValueError("Measurement bounds and ridge must be nonnegative")
    if state_noise == 0 and np.any(input_noise > 0):
        raise ValueError("Positive input uncertainty with exactly zero state uncertainty requires a different TLS subproblem")

    omega, successor = snapshots(lift, states, controls)
    if state_noise == 0:
        # With both correction radii zero, the noiseless reference is unregularized LS.
        K, _, rank, _ = np.linalg.lstsq(omega.T, successor.T, rcond=None)
        K = K.T
        diagnostics = {"dynamics_estimator": "Noiseless least squares", "regressor_rank": int(rank)}
        rho_omega = rho_z = 0.0
    else:
        rho_omega, rho_z = measurement_radii(lift, states, controls, state_noise, input_noise, bounds)
        K, diagnostics = solve_uncertainty_tls(omega, successor, rho_omega, rho_z, ridge)
        diagnostics.update(dynamics_estimator="UCTLS", regressor_rank=int(np.linalg.matrix_rank(omega)))
    q = lift.dimension
    diagnostics.update(
        rho_omega=rho_omega, rho_z=rho_z, regressor_dimension=int(omega.shape[0]),
        dynamics_rmse=float(np.sqrt(np.mean((successor - K @ omega)**2))),
    )
    return K[:, :q], K[:, q:].reshape(q, -1, q).transpose(1, 0, 2).copy(), diagnostics


def _cost_family(size, constant_index):
    active = np.arange(size)
    if constant_index is not None:
        active = np.delete(active, constant_index)
    rows, columns = np.triu_indices(len(active))
    basis = np.zeros((len(rows), len(active), len(active)))
    basis[np.arange(len(rows)), rows, columns] = 1
    basis[np.arange(len(rows)), columns, rows] = 1
    return active, basis


def _shift_operator(blocks):
    steps, rows_per_stage, cols_per_stage = blocks.shape
    stages = np.arange(steps)[:, None, None]
    rows = stages * rows_per_stage + np.arange(rows_per_stage)[None, :, None]
    cols = (stages + 1) * cols_per_stage + np.arange(cols_per_stage)[None, None, :]
    return sparse.csc_matrix(
        (blocks.ravel(), (np.broadcast_to(rows, blocks.shape).ravel(), np.broadcast_to(cols, blocks.shape).ravel())),
        shape=((steps + 1) * rows_per_stage, (steps + 1) * cols_per_stage),
    )


def _trajectory_operators(lift, A, B, x, u, manifold, active, basis, weights):
    lifted = lift(x[:-1])
    n = lift.state_dim if manifold else lift.dimension
    horizon = len(u)
    F = A + np.einsum("ti,ijk->tjk", u[:-1], B)
    G = np.einsum("ijk,tk->tij", B, lifted[:-1])
    qz = np.einsum("pij,kj->kip", basis, lifted[:, active])
    if manifold:
        jacobian = lift.jacobian(x[:-1])
        F = F[..., :n, :] @ jacobian[:-1]
        G = G[..., :n]
        qz = np.einsum("kip,kia->kap", qz, jacobian[:, active, :])
    else:
        padded = np.zeros((horizon, n, basis.shape[0]))
        padded[:, active, :] = qz
        qz = padded
    L = sparse.eye(horizon * n, format="csc") - _shift_operator(F.swapaxes(-2, -1))
    D = np.concatenate([
        (w[:, None, None] * qz).reshape(horizon * n, -1) for w in weights.T
    ], axis=1)
    return L, _shift_operator(G), D


def _condensed_quadratic(lift, A, B, states, controls, R, bounds, tolerance, manifold,
                         active, basis, weights, gamma):
    """Eliminate the unconstrained costates with a per-trajectory Schur complement.

    Set e=L*costates-D*q and H=G*L^{-1}. With a signed slack s at each
    active bound, the unregularized objective becomes
    min_e ||e||^2 + gamma ||H*e + H*D*q + R*u - s||^2.
    The Cholesky factor of I + gamma*H*H^T whitens the remaining residual.
    The cost coefficients and nonnegative bound slacks stay in the SDP.
    """
    size = len(basis) * weights.shape[1]
    gram = np.zeros((size, size))
    linear = np.zeros(size)
    constant = 0.0
    crosses, slack_grams, slack_linear = [], [], []
    for x, u in zip(states, controls):
        L, G, D = _trajectory_operators(lift, A, B, x, u, manifold, active, basis, weights)
        H = spsolve_triangular(L.T.tocsr(), G.T.toarray(), lower=True, unit_diagonal=True).T
        factor = np.linalg.cholesky(np.eye(H.shape[0]) + gamma * H @ H.T)
        weighted_design = np.sqrt(gamma) * solve_triangular(factor, H @ D, lower=True)
        weighted_target = np.sqrt(gamma) * solve_triangular(factor, (u @ R.T).ravel(), lower=True)
        gram += weighted_design.T @ weighted_design
        linear += weighted_design.T @ weighted_target
        constant += weighted_target @ weighted_target

        # Residual g + v for an upper bound, g - v for a lower bound, v >= 0.
        signs = ((u >= bounds - tolerance).astype(int) - (u <= -bounds + tolerance)).ravel()
        mask = signs != 0
        if mask.any():
            signed_slack = np.eye(len(signs))[:, mask] * signs[mask]
            slack = np.sqrt(gamma) * solve_triangular(factor, signed_slack, lower=True)
            crosses.append(weighted_design.T @ slack)
            slack_grams.append(slack.T @ slack)
            slack_linear.append(slack.T @ weighted_target)

    if crosses:
        cross_matrix = np.hstack(crosses)
        gram = sparse.bmat(
            [[gram, cross_matrix], [cross_matrix.T, sparse.block_diag(slack_grams)]], format="csc",
        )
        linear = np.concatenate([linear, *slack_linear])
    return gram, linear, constant


def fit_cost(lift, A, B, states, controls, R, bounds, *, manifold, degree,
             gamma=10.0, smooth=1e-6, ridge=1e-8, active_tolerance=0.003, trace=None):
    """Fit PSD Bernstein coefficients with simultaneous finite-horizon costates.

    The terminal costate is exactly zero. The constant observable is excluded
    from the PSD cost family by construction, which enforces its zero row and
    column exactly. Control normal-cone residuals implement symmetric boxes.
    """
    states, controls, R = np.asarray(states), np.asarray(controls), np.asarray(R)
    count, horizon, _ = controls.shape
    bounds = np.asarray(bounds, dtype=float)
    tolerance = np.asarray(0.003 if active_tolerance is None else active_tolerance)
    if horizon < 2 or degree < 0 or gamma <= 0 or min(smooth, ridge) < 0:
        raise ValueError("Expected at least two stages, nonnegative degree and regularization, and positive gamma")
    if np.any(tolerance < 0) or np.any(tolerance >= bounds) or not np.isfinite(tolerance).all():
        raise ValueError("Active-set tolerance must be finite, nonnegative, and smaller than every input bound")

    weights = bernstein(np.linspace(0, 1, horizon), degree)
    active, basis = _cost_family(lift.dimension, lift.constant_index)
    parameter_count = len(basis)
    parameters = cp.Variable((degree + 1, parameter_count))
    matrix_map = sparse.csc_matrix(basis.reshape(parameter_count, -1).T)
    matrices = [cp.reshape(matrix_map @ parameters[j], (len(active), len(active)), order="C")
                for j in range(degree + 1)]
    constraints = [cp.symmetric_wrap(Q) >> 0 for Q in matrices]
    if trace is not None:
        traces = np.broadcast_to(trace, (degree + 1,))
        constraints += [cp.trace(Q) == value for Q, value in zip(matrices, traces)]

    coefficients_vector = cp.reshape(parameters, ((degree + 1) * parameter_count,), order="C")
    gram, linear, constant = _condensed_quadratic(
        lift, A, B, states, controls, R, bounds, tolerance, manifold, active, basis, weights, gamma,
    )
    slack_size = len(linear) - coefficients_vector.size
    objective_vector = coefficients_vector
    if slack_size:
        objective_vector = cp.hstack([coefficients_vector, cp.Variable(slack_size, nonneg=True)])
    normalization = count * horizon
    loss = (cp.quad_form(objective_vector, cp.psd_wrap(gram / normalization))
            + 2 * (linear / normalization) @ objective_vector + constant / normalization)
    if smooth and degree > 1:
        loss += smooth * sum(cp.sum_squares(matrices[j + 2] - 2 * matrices[j + 1] + matrices[j])
                             for j in range(degree - 1))
    if ridge:
        loss += ridge * sum(cp.sum_squares(Q) for Q in matrices)
    problem = cp.Problem(cp.Minimize(loss), constraints)
    problem.solve(solver="CLARABEL", max_iter=200, tol_gap_abs=1e-8, tol_feas=1e-8, tol_gap_rel=1e-8)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"Inverse PSD problem failed: {problem.status}")

    reduced = np.einsum("jp,pab->jab", parameters.value, basis)
    minimum_eigenvalue = float(np.linalg.eigvalsh(reduced).min())
    if not np.isfinite(reduced).all() or minimum_eigenvalue < -1e-6:
        raise RuntimeError(f"Inverse PSD solution violates feasibility (minimum eigenvalue {minimum_eigenvalue:g})")
    coefficients = np.zeros((degree + 1, lift.dimension, lift.dimension))
    coefficients[:, active[:, None], active] = reduced
    return coefficients, {
        "ioc_status": problem.status,
        "ioc_objective": float(problem.value),
        "ioc_iterations": problem.solver_stats.num_iters,
        "ioc_minimum_eigenvalue": minimum_eigenvalue,
        "ioc_active_input_rows": slack_size,
    }
