"""Non-dominated filtering and hypervolume for two minimised objectives."""
from __future__ import annotations

import numpy as np

HV_REF = 1.1   # reference point (1.1, 1.1) in normalised objectives


def nondominated_2d(F) -> np.ndarray:
    """Boolean mask of the non-dominated rows of an (n, 2) array (minimisation)."""
    F = np.asarray(F, dtype=float)
    o = np.lexsort((F[:, 1], F[:, 0]))
    keep = np.zeros(len(F), bool)
    best = np.inf
    for i in o:
        if F[i, 1] < best:
            keep[i] = True
            best = F[i, 1]
    return keep


def hypervolume_2d(F, ref=(HV_REF, HV_REF)) -> float:
    """Exact hypervolume of the points F (n, 2) with respect to ``ref`` (minimisation)."""
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    F = F[np.all(F < np.asarray(ref), axis=1)]
    if len(F) == 0:
        return 0.0
    P = F[nondominated_2d(F)]
    P = P[np.argsort(P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in P:
        hv += (ref[0] - x) * (prev_y - y)
        prev_y = y
    return float(hv)


def normalisation(F):
    """Ideal point and span of the non-dominated set of F (used to normalise objectives)."""
    F = np.asarray(F, dtype=float)
    P = F[nondominated_2d(F)]
    lo, hi = P.min(0), P.max(0)
    return lo, np.where(hi > lo, hi - lo, 1.0)


def progress_curves(F, feasible, lo, span):
    """Per evaluation count n = 1..len(F): hypervolume of the feasible points among the
    first n evaluations (objectives normalised by lo/span) and the best feasible
    charging time (NaN until the first feasible point)."""
    F = np.asarray(F, dtype=float)
    feasible = np.asarray(feasible, bool)
    hv = np.zeros(len(F))
    best = np.full(len(F), np.nan)
    front = np.empty((0, 2))
    bt = np.inf
    for k in range(len(F)):
        if feasible[k]:
            front = np.vstack([front, (F[k] - lo) / span])
            front = front[nondominated_2d(front)]
            bt = min(bt, F[k, 0])
        hv[k] = hypervolume_2d(front) if len(front) else 0.0
        best[k] = bt if np.isfinite(bt) else np.nan
    return hv, best
