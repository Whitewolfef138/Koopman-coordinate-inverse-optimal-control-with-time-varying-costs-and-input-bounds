"""Fernandez-Ayala et al., arXiv:2501.18318v2, Algorithm 1 and Remark 2."""

import numpy as np


def fit(lift, states, controls):
    """Return the EDMDc matrices A, B, C and the unmodified symmetric fit Q.

    States and controls have shapes (M, T+1, n) and (M, T, m). The source
    normalizes the input penalty to the identity and uses zero terminal cost.
    The data matrix uses every control before the terminal interval.
    """
    states = np.asarray(states, dtype=float)
    controls = np.asarray(controls, dtype=float)
    if states.ndim != 3 or controls.ndim != 3 or min(controls.shape) == 0:
        raise ValueError("Expected nonempty trajectory batches of states and controls")
    if states.shape[:2] != (controls.shape[0], controls.shape[1] + 1):
        raise ValueError("Each trajectory must have one more state than controls")
    if controls.shape[1] < 2 or states.shape[-1] == 0:
        raise ValueError("The inverse fit requires at least two intervals and one state channel")
    lifted = np.asarray(lift(states), dtype=float)
    if lifted.ndim != 3 or lifted.shape[:2] != states.shape[:2] or lifted.shape[-1] == 0:
        raise ValueError("The lift must preserve the trajectory and sample axes")
    if not all(np.isfinite(data).all() for data in (states, controls, lifted)):
        raise ValueError("The observed states, controls, and lift must be finite")

    trajectories, intervals, inputs = controls.shape
    size = lifted.shape[-1]
    current = lifted[:, :-1].reshape(-1, size).T
    successor = lifted[:, 1:].reshape(-1, size).T
    input_snapshot = controls.reshape(-1, inputs).T
    features = np.vstack([current, *(current * u for u in input_snapshot)])
    # Solve the transposed least-squares systems to apply the pseudoinverses
    # in Eq. (22) and Remark 2 without materializing them.
    operator_transpose, _, regressor_rank, _ = np.linalg.lstsq(
        features.T, successor.T, rcond=None
    )
    operator = operator_transpose.T
    A = operator[:, :size]
    B = operator[:, size:].reshape(size, inputs, size).transpose(1, 0, 2)
    physical = states[:, :-1].reshape(-1, states.shape[-1]).T
    C = np.linalg.lstsq(current.T, physical.T, rcond=None)[0].T

    # The symmetric basis implements the duplication matrix in Algorithm 1.
    row, column = np.triu_indices(size)
    basis = np.zeros((len(row), size, size))
    indices = np.arange(len(row))
    basis[indices, row, column] = 1.0
    basis[indices, column, row] = 1.0
    design = np.empty((trajectories, intervals - 1, inputs, len(basis)))

    # Backwards substitution evaluates Eqs. (26)–(33) without forming the
    # equivalent large block-triangular and Kronecker matrices.
    for z, u, block in zip(lifted, controls, design):
        costate = np.zeros((size, len(basis)))
        for k in range(intervals - 1, -1, -1):
            if k < intervals - 1:
                input_jacobian_transpose = B @ z[k]
                block[k] = input_jacobian_transpose @ costate
            if k:
                state_jacobian = A + np.einsum("i,ijk->jk", u[k], B)
                costate = state_jacobian.T @ costate + (basis @ z[k]).T

    design = design.reshape(-1, len(basis))
    target = -controls[:, :-1].reshape(-1)
    if not np.isfinite(design).all():
        raise FloatingPointError("Lifted costate recursion produced nonfinite values")
    weights, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    Q = np.einsum("i,ijk->jk", weights, basis)
    diagnostics = {
        "regressor_rank": int(regressor_rank),
        "regressor_columns": int(features.shape[0]),
        "fit_rmse": float(np.sqrt(np.mean((successor - operator @ features) ** 2))),
        "ioc_rank": int(rank),
        "ioc_parameters": len(basis),
        "ioc_rmse": float(np.sqrt(np.mean((design @ weights - target) ** 2))),
        "raw_min_eigenvalue": float(np.linalg.eigvalsh(Q)[0]),
    }
    return A, B, C, Q, diagnostics
