import numpy as np
import pytest

from koopman_revision.annealed import AnnealedPlanner
from koopman_revision.control import central_planner, learned_stage, Planner, rollout
from koopman_revision.experiment import generate
from koopman_revision.systems import (
    DRONE_DT, GRAVITY, MOBILE_DT, SYSTEMS, phase_matrices,
)


def test_expert_split_and_observation_bounds():
    system = SYSTEMS["linear"]
    first = generate(system, counts=(8, 2, 2))
    second = generate(system, counts=(8, 2, 2))
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.measured_controls, second.measured_controls)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(first.split.values()))),
                                  np.arange(12))
    assert np.linalg.norm(first.measured_states - first.states, axis=-1).max() <= system.state_noise
    assert np.abs(first.measured_controls - first.controls).max() <= system.input_noise


def test_mobile_legacy_step_and_input_penalty():
    system = SYSTEMS["mobile"]
    state = np.array([.03, -.02, .3])
    command = np.array([.15, -.04])
    expected = state + .1 * np.array([.15 * np.cos(.3), .15 * np.sin(.3), -.04])
    np.testing.assert_allclose(system.step(state, command), expected)
    np.testing.assert_allclose(system.lift(state), [*state, np.cos(.3), np.sin(.3), 1.])
    assert system.dt == MOBILE_DT == .1
    assert system.horizon == 120
    np.testing.assert_allclose(system.R, np.diag([.4, .04]))


def test_annealing_and_symbolic_planning_use_the_same_weighted_input_cost():
    system = SYSTEMS["mobile"]
    q = system.lift.dimension
    horizon = 3
    planner = AnnealedPlanner(system.lift, np.eye(q), np.zeros((system.m, q, q)),
                              np.zeros((horizon, q, q)), system.bounds, R=system.R)
    initial = system.lift(np.zeros(system.n))
    normalized = np.array([[.2, -.7], [-.5, .3], [.1, .6]])
    controls = normalized * system.bounds
    expected = .5 * np.einsum("ki,ij,kj->", controls, system.R, controls)
    score = planner.batch_cost(initial, normalized[None], 0)[0]
    symbolic = planner._function(horizon)(initial, normalized.T, np.zeros((q**2, horizon)))[0]
    np.testing.assert_allclose([score, float(symbolic)], expected)


def test_drone_thrust_tracks_attitude_and_controls_all_body_rates():
    system = SYSTEMS["drone"]
    goal = np.asarray(system.goal)
    level = np.zeros(12)
    level[6:8] = -goal[6:8]
    np.testing.assert_allclose(system.step(level, np.zeros(4)), level, atol=1e-14)
    thrust = system.step(level, [.4, 0, 0, 0])
    np.testing.assert_allclose(thrust[5], DRONE_DT * GRAVITY * .45 * .4)
    assert system.step(thrust, [.4, 0, 0, 0])[2] > thrust[2]
    torque = system.step(level, [0, .3, -.2, .1])
    np.testing.assert_allclose(torque[9:], DRONE_DT * np.array([2.4, -1.6, .5]))
    tilted = level.copy()
    tilted[7] += .2
    assert np.linalg.norm(system.step(tilted, np.zeros(4))[3:5]) > .05
    tilted[7] = np.pi / 2 - goal[7] - .01
    tilted[10] = 2.
    with pytest.raises(ValueError, match="pitch chart"):
        system.step(tilted, np.zeros(4))


def test_affine_condensation_matches_bilinear_plant_and_absolute_phase():
    system = SYSTEMS["bilinear"]
    Q = phase_matrices(system.coefficients, system.horizon)
    planner = central_planner(system, Q)
    initial = np.array([1., -1.1])
    plan = planner.solve(initial)
    actual = rollout(system, initial, plan.controls)
    np.testing.assert_allclose(plan.predictions, actual, atol=1e-14)
    restarted = planner.solve(actual[5], start=5)
    np.testing.assert_allclose(restarted.controls, plan.controls[5:], atol=1e-14)


def test_manifold_re_lifts_each_stage():
    system = SYSTEMS["mobile"]
    n, q, m = system.n, system.lift.dimension, system.m
    A = np.eye(q)
    A[0, 3] = .1
    B = np.zeros((m, q, q))
    B[1, 2, -1] = .2
    stages = learned_stage(system.lift, A, B, manifold=True)
    planner = Planner(*stages, np.zeros((2, q, q)), system.bounds)
    plan = planner.solve(np.zeros(n))
    np.testing.assert_allclose(plan.predictions[:, 0], [0, .1, .2])
    next_state = stages[0](np.zeros(n), np.array([0, 1.]))
    expected = system.lift(np.asarray(next_state).ravel())
    np.testing.assert_allclose(np.asarray(stages[1](next_state)).ravel(), expected)
