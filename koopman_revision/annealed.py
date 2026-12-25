"""The Pak, Lee and Kim annealed update with the shared fitted lifted rollout."""

import numpy as np

from .control import Plan, Planner, learned_stage


class AnnealedPlanner(Planner):
    """Transfer Eqs. (5)–(6) of arXiv:2609.28920v1 to the shared objective."""

    candidates = 256
    sigmas = tuple(np.geomspace(.5, .03, 5))

    def __init__(self, lift, A, B, Q, bounds, *, R=None, seed=20261121, temperature=.1):
        super().__init__(*learned_stage(lift, A, B, manifold=False), Q, bounds, R=R)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Annealing temperature must be finite and positive")
        self.temperature = temperature
        self.random = np.random.default_rng(seed)
        self.A = np.asarray(A)
        self.B = np.asarray(B)
        self.input_penalty = None if R is None else np.asarray(R)

    def batch_cost(self, initial, normalized, start):
        """Evaluate the common phase-indexed cost on one population of plans."""
        controls = normalized * self.scale
        count, length, _ = controls.shape
        z = np.broadcast_to(initial, (count, len(initial)))
        value = np.zeros(count)
        for k in range(length):
            u = controls[:, k]
            weighted_u = u if self.input_penalty is None else u @ self.input_penalty
            value += .5 * (np.einsum("ij,ij->i", z @ self.Q[start + k], z)
                           + np.einsum("ij,ij->i", weighted_u, u))
            if k < length - 1:
                successor = z @ self.A.T
                for i, matrix in enumerate(self.B):
                    successor += u[:, i, None] * (z @ matrix.T)
                z = successor
        return value

    def solve(self, state, start=0, warm=None):
        length = self.horizon - start
        if not 0 <= start < self.horizon:
            raise ValueError("The planning start must leave at least one stage")
        limits = self.bounds / self.scale
        initial = self.encode(state)
        nominal = (np.zeros((length, self.m)) if warm is None
                   else np.clip(np.asarray(warm) / self.scale, -limits, limits))
        if nominal.shape != (length, self.m) or not np.isfinite(nominal).all():
            raise ValueError("The warm start must have one finite command per remaining stage")

        for sigma in self.sigmas:
            noise = self.random.normal(size=(self.candidates, length, self.m))
            candidates = np.clip(nominal + sigma * noise, -limits, limits)
            scores = self.batch_cost(initial, candidates, start)
            finite = np.isfinite(scores)
            if not finite.any():
                raise ValueError("No finite candidate in the annealed population")
            costs = scores[finite]
            weights = np.exp(-(costs - costs.min()) / self.temperature)
            nominal = np.einsum("k,kij->ij", weights / weights.sum(), candidates[finite])

        # The common objective has zero terminal cost. The last input affects
        # only its own strictly convex effort term.
        nominal[-1] = 0.
        q = self.Q[start:].reshape(length, self.p**2).T
        _, gradient, predicted_next = self._function(length)(initial, nominal.T, q)
        gradient = np.asarray(gradient).T
        discrepancy = nominal - np.clip(nominal - gradient, -limits, limits)
        residual = float(np.max(np.abs(discrepancy)))
        predicted = self.decode(np.vstack((initial, np.asarray(predicted_next).T)))
        if not np.isfinite(predicted).all() or not np.isfinite(residual):
            raise ValueError("Nonfinite annealed plan prediction or stationarity residual")
        return Plan(nominal * self.scale, predicted, residual, residual <= self.tolerance)
