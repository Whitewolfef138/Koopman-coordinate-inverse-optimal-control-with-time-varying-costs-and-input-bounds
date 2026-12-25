"""Plant equations, dictionaries and fixed simulation settings."""
from dataclasses import dataclass
from functools import cached_property
from math import comb
from typing import Callable

import casadi as ca
import numpy as np


@dataclass(frozen=True)
class Lift:
    state_dim: int
    trig: tuple[tuple[str, int], ...] = ()
    constant: bool = False

    @property
    def dimension(self):
        return self.state_dim + len(self.trig) + int(self.constant)

    @property
    def constant_index(self):
        return self.dimension - 1 if self.constant else None

    def __call__(self, states):
        x = np.asarray(states)
        features = [getattr(np, function)(x[..., index:index + 1])
                    for function, index in self.trig]
        if self.constant:
            features.append(np.ones_like(x[..., :1]))
        return np.concatenate([x, *features], axis=-1)

    def symbolic(self, x):
        features = [getattr(ca, function)(x[index]) for function, index in self.trig]
        if self.constant:
            features.append(1)
        return ca.vertcat(x, *features)

    def jacobian(self, states):
        x = np.asarray(states)
        jacobian = np.zeros(x.shape[:-1] + (self.dimension, self.state_dim))
        jacobian[..., :self.state_dim, :] = np.eye(self.state_dim)
        for row, (function, index) in enumerate(self.trig, self.state_dim):
            angle = x[..., index]
            jacobian[..., row, index] = np.cos(angle) if function == "sin" else -np.sin(angle)
        return jacobian

    def uncertainty_bounds(self, states, state_noise):
        # A paired sine and cosine have squared derivative norm exactly one.
        multiplicity = max((sum(i == index for _, i in self.trig)
                            for index in range(self.state_dim)), default=0)
        lipschitz = np.sqrt(1 + int(multiplicity > 0))
        if len(self.trig) != len(set(self.trig)):
            lipschitz = np.sqrt(1 + multiplicity)
        # Each clean state lies within state_noise of its measured snapshot.
        max_state = float(np.linalg.norm(states, axis=-1).max()) + state_noise
        groups = len({index for _, index in self.trig})
        return float(lipschitz), float(np.sqrt(max_state**2 + groups + self.constant))


@dataclass(frozen=True)
class System:
    key: str
    title: str
    lift: Lift
    dt: float
    horizon: int
    bounds: tuple[float, ...]
    initial: tuple[float, ...]
    radius: tuple[float, ...]
    goal: tuple[float, ...]
    coefficients: tuple
    step_equation: Callable
    state_noise: float
    input_noise: float
    position_indices: tuple[int, ...] = ()
    attitude_indices: tuple[int, ...] = ()
    trace: float | None = None
    input_diagonal: tuple[float, ...] | None = None

    @property
    def n(self):
        return self.lift.state_dim

    @property
    def m(self):
        return len(self.bounds)

    @cached_property
    def R(self):
        return np.eye(self.m) if self.input_diagonal is None else np.diag(self.input_diagonal)

    @cached_property
    def step_function(self):
        x = ca.SX.sym("state", self.n)
        u = ca.SX.sym("input", self.m)
        return ca.Function(self.key, [x, u], [self.step_equation(x, u)])

    def step(self, state, control):
        successor = np.asarray(self.step_function(state, control)).ravel()
        if not np.isfinite(successor).all():
            raise FloatingPointError("Nonfinite simulated state")
        if self.key == "drone" and abs(successor[7] + self.goal[7]) >= np.pi / 2:
            raise ValueError("ZYX pitch chart exit")
        return successor

    def starts(self, random, count):
        return np.asarray(self.initial) + random.uniform(-1, 1, size=(count, self.n)) * self.radius


def phase_matrices(coefficients, horizon):
    coefficients = np.asarray(coefficients)
    phase = np.linspace(0, 1, horizon)
    degree = len(coefficients) - 1
    weights = [comb(degree, j) * (1 - phase)**(degree-j) * phase**j
               for j in range(degree + 1)]
    return np.einsum("jk,jab->kab", weights, coefficients)


LINEAR_A = np.array([[.96, .035, 0], [-.02, .955, .025], [.01, -.015, .95]])
LINEAR_B = np.array([[.09, .01], [.015, .075], [.045, -.035]])
BILINEAR_A = np.diag([.90, .88])
BILINEAR_B = np.array([[0., 0.], [.35, 0.]])
MOBILE_DT = .10
DRONE_DT = .05
GRAVITY = 9.81
DRONE_MASS = 4.34
DRONE_INERTIA = np.array([.082, .0845, .1377])
DRONE_GOAL = (.45, -.30, 1.25, 0., 0., 0., .06, -.05, .30, 0., 0., 0.)


def linear_step(x, u):
    return ca.DM(LINEAR_A) @ x + ca.DM(LINEAR_B) @ u


def bilinear_step(x, u):
    return (ca.DM(BILINEAR_A) + u[0] * ca.DM(BILINEAR_B)) @ x


def mobile_step(x, u):
    return x + MOBILE_DT * ca.vertcat(u[0] * ca.cos(x[2]), u[0] * ca.sin(x[2]), u[1])


def drone_step(x, u):
    # x is expressed relative to DRONE_GOAL. R is body-to-world ZYX.
    roll, pitch, yaw = (x[i] + DRONE_GOAL[i] for i in range(6, 9))
    sr, cr = ca.sin(roll), ca.cos(roll)
    sp, cp = ca.sin(pitch), ca.cos(pitch)
    sy, cy = ca.sin(yaw), ca.cos(yaw)
    thrust_axis = ca.vertcat(cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr)
    thrust = DRONE_MASS * GRAVITY * (1 + .45 * u[0])
    acceleration = thrust / DRONE_MASS * thrust_axis - GRAVITY * ca.DM([0, 0, 1])
    omega = x[9:12]
    wx, wy, wz = (omega[i] for i in range(3))
    roll_rate = wx + (sr * wy + cr * wz) * sp / cp
    pitch_rate = cr * wy - sr * wz
    yaw_rate = (sr * wy + cr * wz) / cp
    inertia = ca.DM(DRONE_INERTIA)
    torque = inertia * ca.DM([8., 8., 5.]) * u[1:4]
    body_rate_derivative = (torque - ca.cross(omega, inertia * omega)) / inertia
    return x + DRONE_DT * ca.vertcat(x[3:6], acceleration, roll_rate, pitch_rate,
                                    yaw_rate, body_rate_derivative)


def _diagonal(values):
    return tuple(tuple(row) for row in np.diag(values))


SYSTEMS = {
    "linear": System(
        "linear", "Three-state linear system", Lift(3, constant=True), .1, 28,
        (.75, .75), (0., 0., 0.), (1.15, 1.15, 1.15), (0., 0., 0.),
        (
            ((3., .55, .15), (.55, 2., -.12), (.15, -.12, .8)),
            ((2., -.45, -.1), (-.45, 4., .25), (-.1, .25, 1.2)),
            ((5., .8, .2), (.8, 2.5, -.15), (.2, -.15, .9)),
            ((7., -.7, -.1), (-.7, 6., .2), (-.1, .2, 2.2)),
        ), linear_step, .001, .001,
    ),
    "bilinear": System(
        "bilinear", "Two-state bilinear system", Lift(2), .1, 35,
        (np.inf,), (0., 0.), (1.25, 1.25), (0., 0.),
        (((.65, .12), (.12, .35)), ((.35, -.10), (-.10, .65))),
        bilinear_step, .0005, .0005, trace=1.,
    ),
    "mobile": System(
        "mobile", "Mobile unicycle", Lift(3, (("cos", 2), ("sin", 2)), True),
        MOBILE_DT, 120, (.22, 2.84), (0., 0., 0.), (.6, .6, np.pi), (0., 0., 0.),
        (
            ((3., .55, .08), (.55, 2., -.05), (.08, -.05, .12)),
            ((2., -.45, -.04), (-.45, 4., .09), (-.04, .09, .18)),
            ((5., .8, .07), (.8, 2.5, .04), (.07, .04, .10)),
            ((7., -.7, -.02), (-.7, 6., .03), (-.02, .03, .25)),
        ), mobile_step, .001, .001, (0, 1), (2,), input_diagonal=(.4, .04),
    ),
    "drone": System(
        "drone", "Six-degree-of-freedom quadrotor",
        Lift(12, tuple((f, index) for index in (6, 7, 8) for f in ("cos", "sin")), True),
        DRONE_DT, 32, (1., 1., 1., 1.),
        (-.50, .28, -.18, 0., 0., 0., -.06, .10, -.25, 0., 0., 0.),
        (.35, .27, .23, .12, .12, .10, .16, .16, .21, .22, .22, .20), DRONE_GOAL,
        tuple(_diagonal(row) for row in (
            [10, 10, 14, 1., 1., 1.2, 1., 1., 4., .2, .2, .3],
            [14, 12, 18, 1.5, 1.5, 2., 2., 2., 5., .3, .3, .4],
            [18, 18, 20, 3., 3., 3., 4., 4., 7., .7, .7, .7],
            [25, 25, 30, 6., 6., 7., 8., 8., 12., 1.2, 1.2, 1.2],
        )), drone_step, .0005, .0005, (0, 1, 2), (6, 7, 8),
    ),
}
