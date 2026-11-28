"""Five-stage constant-current fast-charging problem (two objectives, three constraints).

Decision vector x : five stage currents in C-rate, box [0.2, 3.0]^5; stage k spans the k-th
                    of five equal SOC windows 10-24-38-52-66-80 %. Decoding = clip to the
                    box, no ordering imposed.
Objectives (min)  : f_time_s  charging time from 10 % to 80 % SOC [s]
                    f_dT_k    maximum cell temperature rise over ambient [K]
Constraints (<= 0 feasible, normalised)
    g_T   = (T_peak - 45 degC) / (45 degC - T_amb)        cell temperature limit
    g_soc = (0.80 - 1e-6 - SOC_end) / 0.70                target SOC reached
    g_phi = (0 V - phi_min) / 0.1 V                       anode potential >= 0 V vs Li/Li+
                                                          (lithium plating constraint)
Constraint violation CV = sum(max(0, g)); a non-finite g counts as violation 1.
Failed simulations: f_time 21600 s, f_dT 100 K.
"""
from __future__ import annotations

import math

import numpy as np

from .simulator import SimConfig, evaluate_protocol

N_STAGES = 5
LB, UB = 0.2, 3.0
SOC_START, SOC_END = 0.10, 0.80
V_MAX = 4.2
T_MAX_C = 45.0
PHI_MIN_V = 0.0
PHI_SCALE_V = 0.1
SOC_TOL = 1e-6
SOC_SCALE = SOC_END - SOC_START
FAIL_TIME_S, FAIL_DT_K = 6 * 3600.0, 100.0
SIM_CONFIG = SimConfig()


def decode(x) -> np.ndarray:
    """Decision vector -> stage currents [C]: clip to the box, no ordering."""
    return np.clip(np.asarray(x, dtype=float).ravel(), LB, UB).copy()


def simulate(currents, ambient_c, traces=False):
    return evaluate_protocol(list(currents), soc_start=SOC_START, soc_end=SOC_END,
                             ambient_c=ambient_c, v_max=V_MAX, t_max_c=T_MAX_C,
                             anode_potential_min_v=PHI_MIN_V, config=SIM_CONFIG, traces=traces)


def _nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


class ChargingProblem:
    """One problem instance at a given ambient temperature [degC]."""

    n_var, n_obj, n_constr = N_STAGES, 2, 3
    xl, xu = np.full(N_STAGES, LB), np.full(N_STAGES, UB)

    def __init__(self, ambient_c: float = 25.0):
        self.ambient_c = float(ambient_c)
        self.t_scale = T_MAX_C - self.ambient_c

    def quantities(self, r) -> dict:
        """Objectives, constraints and logged outputs of one simulation result."""
        failed = _nan(r.charge_time_s)
        q = dict(f_time_s=FAIL_TIME_S if failed else float(r.charge_time_s),
                 f_dT_k=FAIL_DT_K if _nan(r.max_temp_rise_k) else float(r.max_temp_rise_k))
        q["g_T"] = math.nan if _nan(r.peak_temp_c) else (r.peak_temp_c - T_MAX_C) / self.t_scale
        q["g_soc"] = (math.nan if _nan(r.soc_reached)
                      else (SOC_END - SOC_TOL - r.soc_reached) / SOC_SCALE)
        q["g_phi"] = (math.nan if _nan(r.min_anode_potential_v)
                      else (PHI_MIN_V - r.min_anode_potential_v) / PHI_SCALE_V)
        q["cv"] = float(sum(1.0 if math.isnan(q[k]) else max(0.0, q[k])
                            for k in ("g_T", "g_soc", "g_phi")))
        q["feasible"] = q["cv"] == 0.0
        q.update(peak_temp_c=r.peak_temp_c, min_anode_potential_mV=1e3 * r.min_anode_potential_v,
                 soc_reached=r.soc_reached, peak_voltage_v=r.peak_voltage_v,
                 cv_time_s=r.cv_time_s, plating_onset_mAh=1e3 * r.plating_loss_ah,
                 sei_loss_mAh=1e3 * r.sei_loss_ah, energy_loss_wh=r.energy_loss_wh,
                 sim_failed=bool(failed), sim_reason=r.reason, sim_wall_s=r.wall_time_s)
        return q

    @staticmethod
    def mo_arrays(q):
        """(F, G) for the optimiser; non-finite constraint values -> 1 (violated)."""
        F = np.array([q["f_time_s"], q["f_dT_k"]], dtype=float)
        G = np.array([q["g_T"], q["g_soc"], q["g_phi"]], dtype=float)
        G[~np.isfinite(G)] = 1.0
        return F, G

    def evaluate(self, x):
        """Simulate decision vector x. Returns (currents [C], objectives F, CV, quantities)."""
        c = decode(x)
        q = self.quantities(simulate(c, self.ambient_c))
        F, G = self.mo_arrays(q)
        cv = float(np.maximum(0.0, G).sum())
        return c, F, cv, q
