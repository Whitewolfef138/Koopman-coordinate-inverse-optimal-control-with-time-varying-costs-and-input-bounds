"""Check recovery and forward optimality on the noiseless benchmark."""
from dataclasses import replace

import numpy as np

from koopman_revision.control import central_planner, execute, rollout
from koopman_revision.experiment import _planner, generate
from koopman_revision.proposed import fit_cost, fit_dynamics
from koopman_revision.systems import BILINEAR_A, BILINEAR_B, SYSTEMS, phase_matrices


def test_noiseless_benchmark_recovers_the_global_control():
    system = replace(SYSTEMS["bilinear"], state_noise=0., input_noise=0.)
    data = generate(system)
    train = data.split["train"]
    states, controls = data.states[train], data.controls[train]

    A, B, stats = fit_dynamics(system.lift, states, controls, 0., 0., system.bounds)
    assert stats["regressor_rank"] == stats["regressor_dimension"] == 4
    np.testing.assert_allclose(A, BILINEAR_A, atol=1e-12)
    np.testing.assert_allclose(B[0], BILINEAR_B, atol=1e-12)

    # Trace-one symmetric coefficients have two free directions each.
    cost_directions = np.array([[[1., 0.], [0., -1.]], [[0., 1.], [1., 0.]]])
    design = np.zeros((len(train), system.horizon, 4))
    phases = np.linspace(0., 1., system.horizon)
    for a, (state, control) in enumerate(zip(states, controls)):
        sensitivity = np.zeros((2, 4))
        for k in range(system.horizon - 1, -1, -1):
            design[a, k] = (B[0] @ state[k]) @ sensitivity
            gradient = (cost_directions @ state[k]).T
            forcing = np.column_stack(((1. - phases[k]) * gradient, phases[k] * gradient))
            sensitivity = (A + control[k, 0] * B[0]).T @ sensitivity + forcing
    assert np.linalg.matrix_rank(design.reshape(-1, 4)) == 4

    coefficients, _ = fit_cost(
        system.lift, A, B, states, controls, np.eye(system.m), system.bounds,
        manifold=False, degree=1, smooth=0., ridge=0., trace=system.trace,
    )
    assert np.linalg.norm(coefficients - system.coefficients) < 5e-5

    initial = data.states[data.split["test"][0], 0]
    Q = phase_matrices(system.coefficients, system.horizon)
    for bounds in (system.bounds, (.2,)):
        plant = replace(system, bounds=bounds)
        optimum = central_planner(plant, Q).solve(initial)
        assert optimum.stationary
        if np.isfinite(bounds[0]):
            assert np.isclose(np.abs(optimum.controls).max(), bounds[0])

        def objective(candidate):
            states = rollout(plant, initial, candidate)[:-1]
            return .5 * (np.einsum("ki,kij,kj->", states, Q, states) + np.square(candidate).sum())

        competitor = .5 * optimum.controls
        gap = objective(competitor) - objective(optimum.controls)
        assert gap >= .5 * np.square(competitor - optimum.controls).sum() - 1e-12

        for manifold in (False, True):
            planner = _planner(plant, A, B, coefficients, manifold)
            for feedback in (False, True):
                learned = execute(plant, planner, initial, feedback=feedback)
                assert learned.stationary.all()
                np.testing.assert_allclose(learned.controls, optimum.controls, atol=3e-6, rtol=0)
                np.testing.assert_allclose(learned.actual, optimum.predictions, atol=3e-6, rtol=0)
