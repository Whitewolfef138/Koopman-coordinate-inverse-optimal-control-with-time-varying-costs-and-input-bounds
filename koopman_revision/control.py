"""Central and learned optimal control under the same execution protocol."""
from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .systems import BILINEAR_A, BILINEAR_B, LINEAR_A, LINEAR_B


@dataclass
class Plan:
    controls: np.ndarray
    predictions: np.ndarray
    residual: float
    stationary: bool


@dataclass
class Execution:
    actual: np.ndarray
    predictions: np.ndarray
    controls: np.ndarray
    residuals: np.ndarray
    stationary: np.ndarray
    seconds: float


def learned_stage(lift, A, B, *, manifold, decoder=None):
    """Return the one-stage dynamics and cost state, using the fitted matrices."""
    n = lift.state_dim if manifold else lift.dimension
    p, m = lift.dimension, len(B)
    C = np.eye(lift.state_dim, p) if decoder is None else decoder
    x, u = ca.SX.sym("x", n), ca.SX.sym("u", m)
    z = lift.symbolic(x) if manifold else x
    successor = ca.DM(A) @ z
    for i, matrix in enumerate(B):
        successor += u[i] * (ca.DM(matrix) @ z)
    if manifold:
        successor = ca.DM(C) @ successor
    step = ca.Function("learned_step", [x, u], [successor])
    features = ca.Function("features", [x], [z])
    encode = np.asarray if manifold else lift
    decode = np.asarray if manifold else lambda z: z @ C.T
    return step, features, encode, decode


class Planner:
    def __init__(self, dynamics, features, encode, decode, Q, bounds, *, R=None, maxiter=360):
        self.encode, self.decode = encode, decode
        self.Q = np.asarray(Q)
        self.horizon = len(Q)
        self.bounds = np.asarray(bounds, dtype=float)
        self.scale = np.where(np.isfinite(self.bounds), self.bounds, 1.)
        self.maxiter = maxiter
        self.tolerance = 1e-5
        self._functions = {}
        self.n = dynamics.size1_in(0)
        self.m = len(bounds)
        self.p = self.Q.shape[1]
        x = ca.SX.sym("x", self.n)
        v = ca.SX.sym("v", self.m)
        q = ca.SX.sym("q", self.p**2)
        u = ca.DM(self.scale) * v
        z = features(x)
        effort = ca.dot(u, u) if R is None else u.T @ ca.DM(R) @ u
        stage_cost = .5 * (z.T @ ca.reshape(q, self.p, self.p) @ z + effort)
        self.stage = ca.Function("stage", [x, v, q], [dynamics(x, u), stage_cost])

    def _function(self, length):
        if length not in self._functions:
            x = ca.MX.sym("x", self.n)
            v = ca.MX.sym("v", self.m, length)
            q = ca.MX.sym("q", self.p**2, length)
            states, costs = self.stage.mapaccum(length)(x, v, q)
            loss = ca.sum2(costs)
            self._functions[length] = ca.Function(
                "loss", [x, v, q], [loss, ca.gradient(loss, v), states]
            )
        return self._functions[length]

    def solve(self, state, start=0, warm=None):
        length = self.horizon - start
        function = self._function(length)
        initial = self.encode(state)
        q = self.Q[start:].reshape((length, self.p**2)).T
        limits = np.tile(self.bounds / self.scale, length)
        control_bounds = list(zip(-limits, limits))

        def evaluate(v):
            loss, gradient, _ = function(initial, v.reshape(length, self.m).T, q)
            return float(loss), np.asarray(gradient).T.ravel()

        def stationary(v):
            gradient = evaluate(v)[1]
            residual = v - np.clip(v - gradient, -limits, limits)
            return float(np.linalg.norm(residual, ord=np.inf))

        zero = np.zeros((length, self.m))
        if warm is None:
            pulse = .18 * np.sin(2 * np.pi * np.arange(length) / length)[:, None]
            knobs = np.where(np.arange(self.m) % 2, 1., -1.)
            guesses = (zero, pulse * knobs, -pulse * knobs)
        else:
            guesses = (warm / self.scale,)
        candidates = [
            minimize(evaluate, guess.ravel(), jac=True, bounds=control_bounds, method="L-BFGS-B",
                     options={"maxiter": self.maxiter, "gtol": 2e-7, "ftol": 1e-13,
                              "maxls": 50, "maxcor": 30})
            for guess in guesses
        ]
        finite = [result for result in candidates
                  if np.isfinite(result.fun) and np.isfinite(result.x).all()]
        if not finite:
            raise ValueError("No finite plan from the declared initial guesses")
        best = min(finite, key=lambda result: result.fun)
        residual = stationary(best.x)
        if residual > self.tolerance:
            refined = minimize(evaluate, best.x, jac=True, bounds=control_bounds, method="L-BFGS-B",
                               options={"maxiter": self.maxiter, "gtol": 1e-7, "ftol": 1e-15,
                                        "maxls": 60, "maxcor": 30})
            if np.isfinite(refined.fun) and refined.fun <= best.fun + 1e-12:
                refined_residual = stationary(refined.x)
                if refined_residual < residual:
                    best, residual = refined, refined_residual
        if residual > self.tolerance:
            refined = minimize(evaluate, best.x, jac=True, bounds=control_bounds, method="SLSQP",
                               options={"maxiter": 120, "ftol": 2e-14})
            if np.isfinite(refined.fun) and refined.fun <= best.fun + 1e-10:
                refined_residual = stationary(refined.x)
                if refined_residual < residual:
                    best, residual = refined, refined_residual
        controls = best.x.reshape(length, self.m)
        _, _, predicted_next = function(initial, controls.T, q)
        predicted = self.decode(np.vstack([initial, np.asarray(predicted_next).T]))
        if not np.isfinite(predicted).all() or not np.isfinite(residual):
            raise ValueError("Nonfinite prediction or stationarity residual")
        return Plan(controls * self.scale, predicted, residual, residual <= self.tolerance)


class CentralQuadraticPlanner:
    """Exact affine condensation, including the triangular bilinear special case."""
    def __init__(self, system, Q):
        self.system = system
        self.Q = Q
        self.horizon = len(Q)

    def solve(self, state, start=0, warm=None):
        length = self.horizon - start
        system = self.system
        linear = system.key == "linear"
        A = LINEAR_A if linear else BILINEAR_A
        d = np.empty((length + 1, system.n))
        d[0] = state
        S = np.zeros((length + 1, system.n, length * system.m))
        for k in range(length):
            B = LINEAR_B if linear else (BILINEAR_B @ d[k])[:, None]
            d[k + 1] = A @ d[k]
            S[k + 1] = A @ S[k]
            S[k + 1, :, k*system.m:(k + 1)*system.m] += B
        q = self.Q[start:]
        weighted = (q @ S[:-1]).reshape(length * system.n, -1)
        design = S[:-1].reshape(length * system.n, -1)
        effort = (np.eye(length * system.m) if system.input_diagonal is None
                  else np.kron(np.eye(length), system.R))
        H = design.T @ weighted + effort
        f = design.T @ (q @ d[:-1, :, None]).ravel()
        controls = cho_solve(cho_factor(H), -f)
        limits = np.tile(system.bounds, length)
        if np.any(np.abs(controls) > limits):
            result = minimize(lambda u: (.5 * u @ H @ u + f @ u, H @ u + f),
                              np.clip(controls, -limits, limits), jac=True, method="L-BFGS-B",
                              bounds=list(zip(-limits, limits)),
                              options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 600})
            controls = result.x
        residual = float(np.linalg.norm(
            controls - np.clip(controls - H @ controls - f, -limits, limits), ord=np.inf
        ))
        return Plan(controls.reshape(length, system.m), d + S @ controls,
                    residual, residual <= 2e-6)


def plant_planner(system, Q, R=None):
    """Optimize a supplied objective with access to the numerical plant map."""
    x = ca.SX.sym("x", system.n)
    features = ca.Function("identity", [x], [x])
    return Planner(system.step_function, features, np.asarray, np.asarray, Q, system.bounds, R=R)


def central_planner(system, Q):
    if system.key in ("linear", "bilinear"):
        return CentralQuadraticPlanner(system, Q)
    return plant_planner(system, Q, system.R if system.input_diagonal is not None else None)


def rollout(system, initial, controls):
    states = np.empty((len(controls) + 1, system.n))
    states[0] = initial
    for i, control in enumerate(controls):
        states[i + 1] = system.step(states[i], control)
    return states


def execute(system, planner, initial, feedback):
    from time import perf_counter

    started = perf_counter()
    plan = planner.solve(initial)
    if not feedback:
        actual = rollout(system, initial, plan.controls)
        return Execution(actual, plan.predictions, plan.controls, np.array([plan.residual]),
                         np.array([plan.stationary]), perf_counter() - started)
    n, m, length = system.n, system.m, system.horizon
    actual, predictions = np.empty((length + 1, n)), np.empty((length + 1, n))
    controls, residuals = np.empty((length, m)), np.empty(length)
    stationary = np.empty(length, dtype=bool)
    actual[0] = predictions[0] = initial
    for k in range(length):
        if k:
            plan = planner.solve(actual[k], start=k, warm=plan.controls[1:])
        controls[k], predictions[k + 1] = plan.controls[0], plan.predictions[1]
        actual[k + 1] = system.step(actual[k], controls[k])
        residuals[k], stationary[k] = plan.residual, plan.stationary
    return Execution(actual, predictions, controls, residuals, stationary, perf_counter() - started)
