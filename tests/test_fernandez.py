import numpy as np

from koopman_revision.fernandez import fit


def test_algorithm_one_recovers_known_cost_from_finite_horizon_lqr():
    A = np.array([[0.9, 0.24], [-0.16, 0.73]])
    G = np.array([[0.45, 0.18], [0.17, 0.27]])
    Q = np.array([[1.3, 0.21], [0.21, 0.72]])
    intervals = 12
    gains = []
    value = np.zeros_like(Q)
    for _ in range(intervals):
        gain = np.linalg.solve(np.eye(2) + G.T @ value @ G, G.T @ value @ A)
        gains.append(gain)
        value = Q + A.T @ value @ (A - G @ gain)

    states = np.empty((24, intervals + 1, 2))
    controls = np.empty((24, intervals, 2))
    states[:, 0] = np.random.default_rng(16).normal(size=(24, 2))
    for k, gain in enumerate(reversed(gains)):
        controls[:, k] = -states[:, k] @ gain.T
        states[:, k + 1] = states[:, k] @ A.T + controls[:, k] @ G.T

    def lift(x):
        return np.concatenate([x, np.ones_like(x[..., :1])], axis=-1)

    learned_A, learned_B, C, learned_Q, diagnostics = fit(lift, states, controls)
    expected_A = np.eye(3)
    expected_A[:2, :2] = A
    expected_B = np.zeros((2, 3, 3))
    expected_B[:, :2, 2] = G.T
    np.testing.assert_allclose(learned_A, expected_A, atol=1e-10)
    np.testing.assert_allclose(learned_B, expected_B, atol=1e-10)
    np.testing.assert_allclose(C, np.eye(3)[:2], atol=1e-10)
    np.testing.assert_allclose(learned_Q[:2, :2], Q, atol=1e-10)
    assert diagnostics["ioc_rmse"] < 1e-10


def test_bilinear_stationarity_matches_explicit_costate_products():
    A = np.array([[0.8, -0.17], [0.12, 0.73]])
    B = np.array([[[0.16, 0.07], [-0.05, 0.04]], [[-0.1, 0.12], [0.08, 0.11]]])
    rng = np.random.default_rng(60)
    controls = rng.normal(size=(11, 8, 2))
    states = np.empty((11, 9, 2))
    states[:, 0] = rng.normal(size=(11, 2))
    transitions = A + np.einsum("mki,ijh->mkjh", controls, B)
    for k in range(controls.shape[1]):
        states[:, k + 1] = (transitions[:, k] @ states[:, k, :, None])[..., 0]

    basis = np.array([[[1, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [0, 1]]])
    design = []
    for x, F in zip(states, transitions):
        for k in range(len(F) - 1):
            gradient = np.zeros((2, len(basis)))
            sensitivity = np.eye(2)
            for j in range(k + 1, len(F)):
                gradient += sensitivity.T @ (basis @ x[j]).T
                sensitivity = F[j] @ sensitivity
            design.append((B @ x[k]) @ gradient)
    design = np.concatenate(design)
    coefficients, *_ = np.linalg.lstsq(design, -controls[:, :-1].reshape(-1), rcond=None)
    expected_Q = np.einsum("k,kij->ij", coefficients, basis)

    learned_A, learned_B, _, Q, diagnostics = fit(lambda x: x, states, controls)
    np.testing.assert_allclose(learned_A, A, atol=1e-12)
    np.testing.assert_allclose(learned_B, B, atol=1e-12)
    np.testing.assert_allclose(Q, expected_Q, atol=1e-12)
    assert diagnostics["raw_min_eigenvalue"] < 0
