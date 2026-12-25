from types import SimpleNamespace

import casadi as ca
import numpy as np

from koopman_revision.jabbari import _matrix, _policy_fit, _symmetric_basis, fit, input_dynamics
from koopman_revision.systems import BILINEAR_B, SYSTEMS


def test_euler_input_jacobian_preserves_batch_and_channel_order():
    bilinear = SYSTEMS["bilinear"]
    states = np.array([[0.4, 1.2], [-0.7, 0.9], [0.2, -0.3]])
    result = input_dynamics(bilinear, states)
    np.testing.assert_allclose(result[..., 0], states @ BILINEAR_B.T / bilinear.dt)

    linear = SYSTEMS["linear"]
    states = np.array([[1., 2., 3.], [3., 4., 5.]])
    affine = input_dynamics(linear, states)
    np.testing.assert_allclose(affine[0], affine[1])
    origin = np.zeros(linear.n)
    perturbations = np.eye(linear.m)
    expected = np.stack([linear.step(origin, u) for u in perturbations], axis=1) / linear.dt
    np.testing.assert_allclose(affine[0], expected)


def test_stationary_scalar_sampled_hjb_recovers_quadratic_penalty():
    dt, a, gain = 0.01, 0.2, 0.3
    x = ca.SX.sym("x")
    u = ca.SX.sym("u")
    step = ca.Function("synthetic_euler", [x, u], [x + dt * (-a * x + u)])
    system = SimpleNamespace(n=1, m=1, dt=dt, step_function=step)
    starts = np.linspace(-2, 2, 21)
    states = (starts[:, None] * (1 - dt * (a + gain))**np.arange(8))[..., None]
    controls = -gain * states[:, :-1]
    Q, R, report = fit(system, states, controls, updates=200)
    # P=gain from u=-P*x with g=R=1; retain the finite-step quadrature term.
    expected = 2 * gain * (a + gain) - gain**2 - dt * gain * (a + gain)**2
    np.testing.assert_allclose(Q, [[expected]], atol=1e-12)
    np.testing.assert_array_equal(R, np.eye(1))
    assert report["policy_rmse"] < 1e-12
    assert report["hjb_rmse"] < 1e-11
    assert report["hjb_rank"] == 1


def test_policy_gradient_updates_value_and_input_penalty():
    rng = np.random.default_rng(80)
    states = rng.normal(size=(120, 2))
    basis = _symmetric_basis(2)
    design = 2 * np.einsum("pij,tj->tip", basis, states)
    P = np.array([[.4, .08], [.08, .2]])
    R = np.array([[1., .12], [.12, .5]])
    controls = -np.linalg.solve(R, P @ states.T).T
    initial = .02 * np.trace(basis, axis1=1, axis2=2)
    rmse, weights, estimated_R, _ = _policy_fit(
        design, controls, basis, np.eye(2), initial, rng, updates=5000, tolerance=.005,
    )
    initial_rmse = np.sqrt(np.mean((-.5 * design @ initial - controls)**2))
    assert rmse < .05 * initial_rmse
    assert np.linalg.eigvalsh(_matrix(weights, basis))[0] > 0
    assert np.linalg.eigvalsh(estimated_R)[0] > 0
    assert not np.allclose(estimated_R, np.eye(2))
