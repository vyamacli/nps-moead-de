"""Neural pre-selection of candidate solutions (numpy forward pass only).

A deep ensemble (Lakshminarayanan et al. 2017) of five multilayer perceptrons
(6 inputs -> 4 hidden layers of 256 SiLU units -> 3 outputs), trained once before the
optimisation and kept frozen, predicts for a candidate protocol (five stage currents and
the ambient temperature) the charging time, the maximum temperature rise and the minimum
anode potential. The ensemble mean is the prediction; the member spread gives the
probability of feasibility PF = prod Phi(-mu_g / sigma_g) over the predicted constraints
(Gardner et al. 2014).

Use inside the optimiser (classification-based pre-selection framework with M = 3
candidates, Zhang et al. 2018): for each subproblem, M candidates are generated, their
objectives and constraint violation are predicted, and the candidate that wins the
optimiser's OWN comparison rule on subproblem i (constrained Tchebycheff, see
``moead_de.TchebycheffCDP``) is chosen; ties go to the larger PF. Only the chosen
candidate is simulated.

Predicted constraints (problem scaling, 1 mV margin on the anode potential):
    g_phi = (1 mV - phi) / 0.1 V,   g_T = (T_amb + dT - 45) / (45 - T_amb),
    cv_pred = sum max(0, g)   (the SOC constraint is not predicted).
"""
from __future__ import annotations

import os
from math import erf, sqrt

import numpy as np

LB_I, UB_I, AMB_LO, AMB_HI = 0.2, 3.0, 10.0, 25.0
DEFAULT_ENSEMBLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "data", "deepens.npz")


def _phi(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


class NumpyEnsemble:
    """Forward pass of the stored ensemble (weights in an .npz file)."""

    def __init__(self, path=DEFAULT_ENSEMBLE):
        z = np.load(path)
        idx = sorted({int(k.split("_")[1]) for k in z.files if k.startswith("net_")})
        self.layers = [(z[f"net_{i}_W"], z[f"net_{i}_b"]) for i in idx]
        self.mu, self.sd = z["y_mu"], z["y_sd"]

    def predict_members(self, X):
        """X: (n, 6) = five currents [C] + ambient [degC] -> (members, n, 3) predictions of
        charging time [s], max temperature rise [K], min anode potential [V]."""
        X = np.asarray(X, float)
        Z = np.empty_like(X)
        Z[:, :5] = 2.0 * (X[:, :5] - LB_I) / (UB_I - LB_I) - 1.0
        Z[:, 5] = 2.0 * (X[:, 5] - AMB_LO) / (AMB_HI - AMB_LO) - 1.0
        h = np.broadcast_to(Z, (self.layers[0][0].shape[0],) + Z.shape)
        for k, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if k < len(self.layers) - 1:
                h = h / (1.0 + np.exp(-h))          # SiLU
        return h * self.sd + self.mu


class NNPreselector:
    """Pick one of ``n_candidates`` candidates per subproblem by predicted comparison."""

    def __init__(self, ensemble: NumpyEnsemble, ambient_c: float, n_candidates: int = 3,
                 margin_v: float = 1e-3):
        self.ens = ensemble
        self.amb = float(ambient_c)
        self.n_candidates = int(n_candidates)
        self.margin = margin_v
        self.n_calls = 0

    def predict(self, candidates):
        """Predicted objectives F (n, 2), constraint violation cv (n,) and PF (n,)."""
        X = np.array([np.r_[np.clip(np.asarray(c, float), LB_I, UB_I), self.amb]
                      for c in candidates])
        P = self.ens.predict_members(X)
        mu, sg = P.mean(0), P.std(0) + 1e-12
        F = mu[:, :2]
        gphi = (self.margin - mu[:, 2]) / 0.1
        gT = (self.amb + mu[:, 1] - 45.0) / (45.0 - self.amb)
        cv = np.maximum(0, gphi) + np.maximum(0, gT)
        pf = np.array([_phi((mu[k, 2] - self.margin) / sg[k, 2]) *
                       _phi((45.0 - self.amb - mu[k, 1]) / sg[k, 1]) for k in range(len(X))])
        return F, cv, pf

    def select(self, algo, i, candidates) -> int:
        """Index of the candidate chosen for subproblem i (algo provides the rule)."""
        self.n_calls += 1
        F, cv, pf = self.predict(candidates)
        rule = algo.rule
        best = 0
        for c in range(1, len(candidates)):
            cb = rule.better_for(algo, i, F[c], cv[c], F[best], cv[best])
            bc = rule.better_for(algo, i, F[best], cv[best], F[c], cv[c])
            if (cb and not bc) or (cb == bc and pf[c] > pf[best]):
                best = c
        return best


def load_preselector(ambient_c, path=None) -> NNPreselector:
    return NNPreselector(NumpyEnsemble(path or DEFAULT_ENSEMBLE), ambient_c)
