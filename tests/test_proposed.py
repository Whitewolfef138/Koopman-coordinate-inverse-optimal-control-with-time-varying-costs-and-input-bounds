import cvxpy as cp
import numpy as np
from scipy.optimize import check_grad

from koopman_revision.proposed import (
    _cost_family,
    _tls_evaluation,
    _trajectory_operators,
    bernstein,
    fit_cost,
    fit_dynamics,
    measurement_radii,
    snapshots,
)
from koopman_revision.systems import Lift


class IdentityLift:
    state_dim = dimension = 2
    constant_index = None

    def __call__(self, x):
        return x

    def jacobian(self, x):
        return np.broadcast_to(np.eye(2), (*x.shape[:-1], 2, 2))

    def uncertainty_bounds(self, states, error):
        return 1.0, np.linalg.norm(states, axis=-1).max() + error


def test_tls_gradient_matches_uncertainty_weighted_trace():
    rng = np.random.default_rng(18)
    omega, successor = rng.normal(size=(6, 12)), rng.normal(size=(2, 12))
    K = rng.normal(size=(2, 6))
    a, b, ridge = 0.08, 0.04, 1e-5

    def exact_objective(vector):
        matrix = vector.reshape(K.shape)
        residual = successor - matrix @ omega
        weight = b * np.eye(2) + a * matrix @ matrix.T
        return np.trace(residual.T @ np.linalg.solve(weight, residual)) + ridge * (vector @ vector)

    def gradient(vector):
        return _tls_evaluation(vector.reshape(K.shape), omega, successor, a, b, ridge)[1].ravel()

    value = _tls_evaluation(K, omega, successor, a, b, ridge)[0]
    np.testing.assert_allclose(value, exact_objective(K.ravel()))
    assert check_grad(exact_objective, gradient, K.ravel()) < 1e-5


def test_radii_bound_paired_snapshot_errors():
    rng = np.random.default_rng(91)
    states = rng.uniform(-0.5, 0.5, (10, 6, 2))
    controls = rng.uniform(-0.4, 0.4, (10, 5, 1))
    e_state, e_input = 0.02, 0.01
    perturbed = rng.normal(size=states.shape)
    perturbed *= e_state / np.linalg.norm(perturbed, axis=-1, keepdims=True)
    measured_states = states + perturbed
    measured_controls = controls + rng.uniform(-e_input, e_input, controls.shape)
    lift = IdentityLift()
    exact = snapshots(lift, states, controls)
    measured = snapshots(lift, measured_states, measured_controls)
    limits = measurement_radii(lift, measured_states, measured_controls, e_state, e_input, (0.4,))
    for clean, noisy, limit in zip(exact, measured, limits):
        assert np.linalg.norm(clean - noisy) <= limit + 1e-14


def test_bilinear_dynamics_and_psd_cost_exact_case():
    lift = IdentityLift()
    A = np.diag([0.9, 0.88])
    B = np.array([[[0.0, 0.0], [0.35, 0.0]]])
    coefficients = np.array([[[0.65, 0.12], [0.12, 0.35]], [[0.35, -0.10], [-0.10, 0.65]]])
    R = np.array([[0.18]])
    horizon = 12
    Q = np.einsum("kd,dab->kab", bernstein(np.linspace(0, 1, horizon), 1), coefficients)

    def rollout(initial, control):
        states = [initial]
        for input_ in control:
            states.append((A + input_ * B[0]) @ states[-1])
        return np.asarray(states)

    states, controls = [], []
    for initial in np.random.default_rng(427).uniform(-1.0, 1.0, (10, 2)):
        drift = rollout(initial, np.zeros(horizon))[:-1]
        influence = np.stack([rollout(initial, action)[:-1] - drift for action in np.eye(horizon)], axis=-1)
        H = np.einsum("kia,kij,kjb->ab", influence, Q, influence) + R.item() * np.eye(horizon)
        f = np.einsum("kia,kij,kj->a", influence, Q, drift)
        control = np.linalg.solve(H, -f)
        controls.append(control[:, None])
        states.append(rollout(initial, control))
    states, controls = np.asarray(states), np.asarray(controls)
    fitted_A, fitted_B, _ = fit_dynamics(lift, states, controls, 0.0, 0.0, (np.inf,))
    np.testing.assert_allclose(fitted_A, A, atol=1e-12)
    np.testing.assert_allclose(fitted_B, B, atol=1e-12)
    for manifold in (False, True):
        fit, report = fit_cost(
            lift, fitted_A, fitted_B, states, controls, R, (np.inf,),
            degree=1, manifold=manifold, trace=1, ridge=0,
        )
        np.testing.assert_allclose(fit, coefficients, atol=1e-5)
        assert report["ioc_objective"] < 1e-12


def test_condensed_box_fit_matches_direct_costate_problem():
    rng = np.random.default_rng(18)
    lift = Lift(2, (("sin", 0),), True)
    A = 0.7 * np.eye(4) + rng.normal(0, 0.1, (4, 4))
    B = rng.normal(0, 0.4, (1, 4, 4))
    R = np.array([[0.2]])
    states = rng.uniform(-0.5, 0.5, (5, 7, 2))
    controls = rng.choice([-1.0, -0.2, 0.1, 1.0], size=(5, 6, 1))
    active, basis = _cost_family(lift.dimension, lift.constant_index)
    gamma, ridge = 10, 0.05

    for manifold in (False, True):
        fit, report = fit_cost(
            lift, A, B, states, controls, R, (1.0,), degree=0,
            gamma=gamma, manifold=manifold, ridge=ridge,
        )
        q = cp.Variable(len(basis))
        Q = cp.reshape(basis.reshape(len(basis), -1).T @ q, (len(active), len(active)), order="C")
        loss = ridge * cp.sum_squares(Q)
        for x, u in zip(states, controls):
            L, G, D = _trajectory_operators(
                lift, A, B, x, u, manifold, active, basis, np.ones((len(u), 1)),
            )
            costates = cp.Variable(L.shape[0])
            g = G @ costates + (u @ R.T).ravel()
            upper, lower = np.flatnonzero(u == 1.0), np.flatnonzero(u == -1.0)
            interior = np.flatnonzero(np.abs(u) < 1.0)
            stationarity = cp.sum_squares(g[interior])
            if len(upper):
                stationarity += cp.sum_squares(cp.pos(g[upper]))
            if len(lower):
                stationarity += cp.sum_squares(cp.pos(-g[lower]))
            loss += (cp.sum_squares(L @ costates - D @ q) + gamma * stationarity) / controls.size
        direct = cp.Problem(cp.Minimize(loss), [cp.symmetric_wrap(Q) >> 0])
        direct.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10)
        np.testing.assert_allclose(report["ioc_objective"], direct.value, atol=1e-8)
        np.testing.assert_allclose(fit[0][np.ix_(active, active)], Q.value, atol=2e-4)
