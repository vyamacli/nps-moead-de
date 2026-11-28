"""MOEA/D-DE (Li & Zhang 2009) with optional neural pre-selection of candidates.

Decomposition and constraint handling
-------------------------------------
* N uniformly spread weight vectors (Das-Dennis; for two objectives
  lambda_i = (i/(N-1), 1 - i/(N-1))), zero weights replaced by 1e-6.
* Neighbourhood B(i): the T = ceil(0.1 N) closest weight vectors (Euclidean distance).
* Normalised Tchebycheff function of subproblem j:
      g(x | lambda_j) = max_m lambda_jm |f_m(x) - z_m| / (n_m - z_m),
  z = ideal point over all evaluated solutions, n = nadir of the current population.
* Constrained comparison (Deb's feasibility rules with g as the objective): the smaller
  constraint violation wins; equal violation (in particular both feasible) -> the
  smaller g wins (ties accepted).

Generation loop (every subproblem i = 1..N once per generation, in order)
-------------------------------------------------------------------------
1. Mating pool P = B(i) with probability delta = 0.9, otherwise the whole population.
2. Offspring by DE/rand/1: y = x_i + F (x_r2 - x_r3), r2 != r3 drawn from P, each
   coordinate taken from the mutant with probability CR; clipping to the box; then
   polynomial mutation (eta_m = 20, per-variable probability 1/n, bounded form).
   F = 0.5, CR = 1.0 (Li & Zhang 2009).
   With a pre-selector: M = 3 offspring are generated from the same pool and the
   pre-selector chooses one of them (``preselect.NNPreselector``); only that one is
   evaluated.
3. Update of the ideal point; neighbourhood replacement: the members of P are visited in
   random order and replaced if the offspring is better on their subproblem, at most
   nr = 1 replacement per offspring.
Initial population: uniform random in the box, from ``numpy.random.default_rng(seed)``.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["TchebycheffCDP", "uniform_weights_2d", "MOEADDE"]


def uniform_weights_2d(n: int) -> np.ndarray:
    """Das-Dennis weight vectors for two objectives (n points, n - 1 partitions)."""
    p = n - 1
    return np.array([[1.0 * i / (1.0 * p), (p - i) / (1.0 * p)] for i in range(n)])


def _rand_vec(rng, size):
    """Uniform numbers on the open interval (0, 1)."""
    u = rng.random(size)
    z = u == 0.0
    while z.any():
        u[z] = rng.random(int(z.sum()))
        z = u == 0.0
    return u


def _unifrnd(rng, a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.minimum(a + (b - a) * _rand_vec(rng, a.size), b)


class TchebycheffCDP:
    """Constrained, normalised Tchebycheff comparison for subproblem j."""

    @staticmethod
    def gte(algo, j, f) -> float:
        z = algo.ideal
        s = np.maximum(algo.F.max(axis=0) - z, 1e-12)
        return float(np.max(algo.lam[j] * np.abs(np.asarray(f) - z) / s))

    def better_for(self, algo, j, f_new, cv_new, f_old, cv_old) -> bool:
        if cv_new == cv_old or (cv_new <= 0 and cv_old <= 0):
            return self.gte(algo, j, f_new) <= self.gte(algo, j, f_old)
        return cv_new < cv_old


class MOEADDE:
    """MOEA/D-DE for a two-objective constrained problem with a box-bounded x.

    ``run(evaluate)`` evaluates one solution at a time: ``evaluate(x, info) -> (f, cv)``
    with f the objective vector (minimised) and cv >= 0 the constraint violation;
    ``info`` describes the point (phase, generation, subproblem, chosen candidate).
    """

    def __init__(self, xl, xu, max_evals, seed=None, *, pop_size=50, T=None, delta=0.9,
                 nr=1, F=0.5, CR=1.0, eta_m=20.0, pm=None, preselector=None):
        self.xl = np.asarray(xl, dtype=float).copy()
        self.xu = np.asarray(xu, dtype=float).copy()
        self.n_var = self.xl.size
        self.n_obj = 2
        self.max_evals = int(max_evals)
        self.N = int(pop_size)
        self.rng = np.random.default_rng(seed)
        self.delta, self.nr = float(delta), int(nr)
        self.F_de, self.CR, self.eta_m, self.pm = float(F), float(CR), float(eta_m), pm
        self.preselector = preselector
        self.rule = TchebycheffCDP()
        self.lam = np.maximum(uniform_weights_2d(self.N), 1e-6)
        self.T = int(T) if T is not None else max(2, math.ceil(0.1 * self.N))
        d = np.linalg.norm(self.lam[:, None, :] - self.lam[None, :, :], axis=2)
        self.B = np.argsort(d, axis=1, kind="stable")[:, : self.T]
        self.ideal = np.full(self.n_obj, np.inf)
        self.pos = np.empty((self.N, self.n_var))
        self.F = np.empty((self.N, self.n_obj))
        self.CV = np.empty(self.N)
        self.n_evals = 0
        self.generation = 0

    # ------------------------------------------------------------------ operators
    def _offspring(self, i, pool):
        """DE/rand/1 (base vector x_i) + clipping + polynomial mutation."""
        rng, n, lo, hi = self.rng, self.n_var, self.xl, self.xu
        P = np.arange(self.N) if pool is None else np.asarray(pool)
        r2, r3 = P[rng.permutation(P.size)[:2]]
        x = self.pos[i]
        site = rng.random(n) < self.CR
        y = x.copy()
        y[site] = x[site] + self.F_de * (self.pos[r2][site] - self.pos[r3][site])
        y = np.minimum(np.maximum(y, lo), hi)
        pm = (1.0 / n) if self.pm is None else float(self.pm)
        e = self.eta_m + 1.0
        mut = rng.random(n) < pm
        mu = rng.random(n)
        rg = hi - lo
        d1 = (y - lo) / rg
        d2 = (hi - y) / rg
        a = mut & (mu <= 0.5)
        b = mut & (mu > 0.5)
        y[a] = y[a] + rg[a] * ((2 * mu[a] + (1 - 2 * mu[a]) * (1 - d1[a]) ** e) ** (1 / e) - 1)
        y[b] = y[b] + rg[b] * (1 - (2 * (1 - mu[b]) + 2 * (mu[b] - 0.5) * (1 - d2[b]) ** e) ** (1 / e))
        return np.clip(y, lo, hi)          # floating-point guard only

    def _evaluate(self, evaluate, x, info):
        f, cv = evaluate(x, info)
        f = np.asarray(f, dtype=float)
        cv = max(float(cv), 0.0)
        self.n_evals += 1
        np.minimum(self.ideal, f, out=self.ideal)
        return f, cv

    # ------------------------------------------------------------------ main loop
    def run(self, evaluate):
        rng, N = self.rng, self.N
        X0 = np.array([_unifrnd(rng, self.xl, self.xu) for _ in range(N)])
        for k in range(N):
            if self.n_evals >= self.max_evals:
                return self
            f, cv = self._evaluate(evaluate, X0[k], dict(phase="init", generation=0,
                                                         subproblem=k, candidate=-1))
            self.pos[k], self.F[k], self.CV[k] = X0[k], f, cv
        while self.n_evals < self.max_evals:
            self.generation += 1
            for i in range(N):
                if self.n_evals >= self.max_evals:
                    return self
                pool = self.B[i] if rng.random() < self.delta else None
                if self.preselector is None:
                    v, chosen = self._offspring(i, pool), -1
                else:
                    cands = np.array([self._offspring(i, pool)
                                      for _ in range(self.preselector.n_candidates)])
                    chosen = self.preselector.select(self, i, cands)
                    v = cands[chosen]
                f, cv = self._evaluate(evaluate, v, dict(phase="search", generation=self.generation,
                                                         subproblem=i, candidate=chosen))
                if self.n_evals >= self.max_evals:
                    return self
                self._replace_neighbours(i, v, f, cv, pool)
        return self

    def _replace_neighbours(self, i, v, f, cv, pool):
        P = np.arange(self.N) if pool is None else np.asarray(pool)
        n = 0
        for j in self.rng.permutation(P):
            if self.rule.better_for(self, int(j), f, cv, self.F[j], self.CV[j]):
                self.pos[j], self.F[j], self.CV[j] = v, f, cv
                n += 1
                if n >= self.nr:
                    break
