"""
Multi-stage constant-current (MSCC) fast-charging simulator built on PyBaMM.

``evaluate_protocol`` never raises; every failure is returned as an infeasible
result carrying whatever partial information exists.

Physics
-------
* Cell: LG M50 21700 (NMC811 / graphite-SiOx, 5 Ah nominal), PyBaMM parameter set
  ``OKane2022`` (Chen2020 electrochemistry + plating / SEI / mechanics parameters).
* Model: DFN with a lumped thermal model, partially reversible lithium plating and
  solvent-diffusion-limited SEI growth, plus the remaining options of the coupled
  degradation model of O'Kane et al. (PCCP 2022): SEI and plating porosity change,
  particle swelling and cracking, SEI on cracks, stress-driven loss of active material.
* Solver: IDAKLU, rtol 1e-5, atol 1e-7, mesh (x_n, x_s, x_p, r_n, r_p) = (10, 6, 10, 15, 15).

Charger semantics (SOC-scheduled stages)
----------------------------------------
Stage k spans SOC interval k (five equal windows from ``soc_start`` to ``soc_end``).
The external circuit is a current-limited constant-voltage charger::

    I_charge = min( I_stage(SOC), I such that V = V_max )

implemented as the algebraic complementarity residual
``min(I_cap - I_ch, K (V_max - V)) = 0`` (smoothed).  If a stage reaches V_max before
its SOC boundary it holds V_max (the current tapers) until the boundary is reached.
Stage switching is smoothed over +-0.5 % SOC with a sigmoid in charged capacity, so one
DAE solve covers the whole protocol.

SOC definition: PyBaMM's eSOH / OCV-window definition. SOC increments are charge
throughput divided by the cell's eSOH capacity (about 5.0 Ah); C-rates are relative
to the 5.0 Ah nominal capacity.

Anode potential (plating indicator): the minimum over time of the negative-electrode
surface potential difference (phi_s - phi_e) at the separator interface; lithium
plating is thermodynamically possible where it drops below 0 V vs Li/Li+.

Extra integrated quantities (part of the DAE system): a plating-onset charge
(Butler-Volmer plating rate where the plating overpotential is negative) and the
charge energy in / energy loss.
"""

from __future__ import annotations

import dataclasses
import math
import time
import traceback
import warnings
from dataclasses import dataclass, field

import numpy as np

V_MAX_DEFAULT = 4.20            # LG M50 charge voltage [V]
T_MAX_DEFAULT_C = 45.0          # LG M50 upper charge temperature [degC]
ANODE_POTENTIAL_MIN_DEFAULT_V = 0.0

_OUT_V = "Voltage [V]"
_OUT_I = "Current [A]"
_OUT_Q = "Discharge capacity [A.h]"
_OUT_T = "Volume-averaged cell temperature [K]"
_OUT_PHI_SEP = "Negative electrode surface potential difference at separator interface [V]"
_OUT_ETA_PL = "Plating overpotential vs Li [V]"  # defined in _Engine
_OUT_PL = "Loss of capacity to negative lithium plating [A.h]"
_OUT_DEAD = "Volume-averaged negative dead lithium concentration [mol.m-3]"
_OUT_SEI = "Loss of capacity to negative SEI [A.h]"
_OUT_QPL = "Plating onset charge [A.h]"
_OUT_EIN = "Charge energy in [W.h]"
_OUT_ELOSS = "Charge energy loss [W.h]"

# Options of the coupled degradation model of O'Kane et al., PCCP 24 (2022) 7909-7922
# (doi:10.1039/D2CP00417H), as in PyBaMM's coupled-degradation example.
OKANE2022_COUPLED_OPTIONS = (
    ("SEI porosity change", "true"),
    ("lithium plating porosity change", "true"),
    ("particle mechanics", ("swelling and cracking", "swelling only")),
    ("SEI on cracks", "true"),
    ("loss of active material", "stress-driven"),
)


@dataclass(frozen=True)
class SimConfig:
    """Model / numerics configuration. Hashable; one engine is cached per config."""

    model: str = "DFN"
    parameter_set: str = "OKane2022"
    plating: str = "partially reversible"
    sei: str = "solvent-diffusion limited"
    thermal: str = "lumped"
    n_stages: int = 5
    transition_soc: float = 0.005      # half-width of the smoothed stage switch (SOC fraction)
    rtol: float = 1e-5
    atol: float = 1e-7
    var_pts: tuple = (10, 6, 10, 15, 15)
    max_charge_time_s: float = 6 * 3600.0
    max_solver_steps: int = 20000
    extra_options: tuple = OKANE2022_COUPLED_OPTIONS

    def __post_init__(self):
        object.__setattr__(self, "var_pts", tuple(int(v) for v in self.var_pts))
        object.__setattr__(self, "extra_options",
                           tuple((str(k), v if not isinstance(v, list) else tuple(v))
                                 for k, v in self.extra_options))


@dataclass
class ChargeResult:
    charge_time_s: float = math.nan          # time to reach soc_end [s]
    max_temp_rise_k: float = math.nan        # max volume-averaged temperature - ambient [K]
    peak_temp_c: float = math.nan
    peak_voltage_v: float = math.nan
    min_anode_potential_v: float = math.nan  # min over t of phi_s - phi_e at the separator
    min_plating_overpotential_v: float = math.nan
    soc_reached: float = math.nan
    target_reached: bool = False
    plating_loss_ah: float = math.nan        # plating-onset charge (counted as irreversible)
    sei_loss_ah: float = math.nan
    energy_in_wh: float = math.nan
    energy_loss_wh: float = math.nan
    cv_time_s: float = 0.0                   # time spent voltage-limited (taper)
    mean_c_rate: float = math.nan
    completed: bool = False
    feasible: bool = False
    reason: str = ""
    termination: str = ""
    ambient_c: float = math.nan
    currents_c: tuple = ()
    wall_time_s: float = math.nan
    # time series (only when evaluate_protocol(..., traces=True))
    traces: dict = field(default_factory=dict)


class _Engine:
    """PyBaMM model, discretisation and solver, built once per process per SimConfig."""

    def __init__(self, cfg: SimConfig):
        import pybamm

        self.cfg = cfg
        t0 = time.perf_counter()
        pybamm.set_logging_level("ERROR")
        n = cfg.n_stages
        options = {
            "thermal": cfg.thermal,
            "lithium plating": cfg.plating,
            "SEI": cfg.sei,
        }
        for k_opt, v_opt in cfg.extra_options:
            options[k_opt] = v_opt
        pv = pybamm.ParameterValues(cfg.parameter_set)
        self.c_n_max = pv["Maximum concentration in negative electrode [mol.m-3]"]
        self.c_p_max = pv["Maximum concentration in positive electrode [mol.m-3]"]
        self.nominal_ah = pv["Nominal cell capacity [A.h]"]

        # eSOH capacity and stoichiometry window (SOC <-> concentration)
        base_model = getattr(pybamm.lithium_ion, cfg.model)(options)
        x0, y0 = pybamm.lithium_ion.get_initial_stoichiometries(0.0, pv, options=base_model.options)
        x1, y1 = pybamm.lithium_ion.get_initial_stoichiometries(1.0, pv, options=base_model.options)
        self.x0, self.x1, self.y0, self.y1 = map(float, (x0, x1, y0, y1))
        L_n = pv["Negative electrode thickness [m]"]
        eps_n = pv["Negative electrode active material volume fraction"]
        area = pv["Electrode height [m]"] * pv["Electrode width [m]"]
        F = 96485.33212
        self.capacity_ah = (self.x1 - self.x0) * self.c_n_max * eps_n * L_n * area * F / 3600.0

        pv.update(
            {
                "Ambient temperature [K]": "[input]",
                "Initial temperature [K]": "[input]",
                "Total heat transfer coefficient [W.m-2.K-1]": "[input]",
                "Initial concentration in negative electrode [mol.m-3]": "[input]",
                "Initial concentration in positive electrode [mol.m-3]": "[input]",
                # keep PyBaMM's own voltage cut-off out of the way of the CV hold;
                # V_max is enforced by the charger law below.
                "Upper voltage cut-off [V]": 4.6,
                "Lower voltage cut-off [V]": 2.0,
            },
            check_already_exists=False,
        )

        I_in = [pybamm.InputParameter(f"I{k}") for k in range(n)]
        Qb_in = [pybamm.InputParameter(f"Qb{k}") for k in range(1, n)]
        V_max = pybamm.InputParameter("V_max")
        k_s = pybamm.InputParameter("k_switch")
        K_v = 50.0   # A per V; scaling of the CV branch of the complementarity residual
        k_min = 20.0  # 1/A; smoothing of the min()

        def softmin(a, b):
            # = -log(exp(-k a) + exp(-k b)) / k, written in overflow-free form
            return pybamm.minimum(a, b) - pybamm.log(
                1 + pybamm.exp(-k_min * pybamm.AbsoluteValue(a - b))
            ) / k_min

        def i_cap(q):
            expr = I_in[0]
            for k in range(1, n):
                expr = expr + (I_in[k] - I_in[k - 1]) * pybamm.sigmoid(Qb_in[k - 1], q, k_s)
            return expr

        def charger(variables):
            I = variables["Current [A]"]  # positive = discharge
            V = variables["Voltage [V]"]
            q = -variables["Discharge capacity [A.h]"]  # A.h charged since start
            return softmin(i_cap(q) + I, K_v * (V_max - V))

        options_full = dict(options)
        options_full["operating mode"] = charger
        model = getattr(pybamm.lithium_ion, cfg.model)(options_full)

        q = -model.variables["Discharge capacity [A.h]"]
        I_ch = -model.variables["Current [A]"]
        V = model.variables["Voltage [V]"]
        model.events = [e for e in model.events if "voltage" not in e.name.lower()]
        model.events.append(
            pybamm.Event("Target SOC reached", pybamm.InputParameter("Q_target") - q)
        )
        model.events.append(
            pybamm.Event("Charge current stalled", I_ch - pybamm.InputParameter("I_stall"))
        )
        model.events.append(pybamm.Event("Minimum voltage", V - 2.5))
        i_var = model.variables["Current variable [A]"]
        model.initial_conditions[i_var] = -I_in[0]

        # Plating-onset charge: quadrature of the plating rate under thermodynamic plating
        # conditions only (eta_pl < 0), Butler-Volmer kinetics for a Li-metal phase of unit
        # activity with the O'Kane 2022 kinetic constants; eta = (phi_s - phi_e) + eta_SEI.
        eta_pl = (
            model.variables["Negative electrode surface potential difference [V]"]
            + model.variables["Negative electrode SEI film overpotential [V]"]
        )
        model.variables["Plating overpotential vs Li [V]"] = eta_pl
        T_n = model.variables["Negative electrode temperature [K]"]
        c_e_n = model.variables["Negative electrolyte concentration [mol.m-3]"]
        a_n = model.variables["Negative electrode surface area to volume ratio [m-1]"]
        k_pl = pybamm.Parameter("Lithium plating kinetic rate constant [m.s-1]")
        alpha = pybamm.Parameter("Lithium plating transfer coefficient")
        Fc, Rc = pybamm.constants.F, pybamm.constants.R
        FRT = Fc / (Rc * T_n)
        j_pl = Fc * k_pl * c_e_n * (
            pybamm.exp(alpha * FRT * (-eta_pl)) - pybamm.exp((1 - alpha) * FRT * eta_pl)
        )
        j_pl = pybamm.maximum(j_pl, pybamm.Scalar(0))
        L_n_p = pybamm.Parameter("Negative electrode thickness [m]")
        A_p = pybamm.Parameter("Electrode height [m]") * pybamm.Parameter("Electrode width [m]")
        rate_A = pybamm.x_average(a_n * j_pl) * L_n_p * A_p
        if rate_A.domain:
            rate_A = pybamm.yz_average(rate_A)
        q_pl = pybamm.Variable("Plating onset charge [A.h]", scale=1e-3)
        model.rhs[q_pl] = rate_A / 3600.0
        model.initial_conditions[q_pl] = pybamm.Scalar(0)
        model.variables["Plating onset charge [A.h]"] = q_pl
        model.variables["Plating onset current [A]"] = rate_A

        # Energy delivered to the terminals and the part dissipated (V - bulk OCV).
        U_ocv = None
        for nm in ("Bulk open-circuit voltage [V]", "Open-circuit voltage [V]"):
            if nm in model.variables:
                U_ocv = model.variables[nm]
                break
        e_in = pybamm.Variable("Charge energy in [W.h]", scale=10.0)
        e_loss = pybamm.Variable("Charge energy loss [W.h]", scale=1.0)
        model.rhs[e_in] = V * I_ch / 3600.0
        model.rhs[e_loss] = (V - U_ocv) * I_ch / 3600.0
        model.initial_conditions[e_in] = pybamm.Scalar(0)
        model.initial_conditions[e_loss] = pybamm.Scalar(0)
        model.variables["Charge energy in [W.h]"] = e_in
        model.variables["Charge energy loss [W.h]"] = e_loss

        geometry = model.default_geometry
        pv.process_model(model)
        pv.process_geometry(geometry)
        xn, xs, xp, rn, rp = cfg.var_pts
        var_pts = {"x_n": xn, "x_s": xs, "x_p": xp, "r_n": rn, "r_p": rp}
        mesh = pybamm.Mesh(geometry, model.default_submesh_types, var_pts)
        disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
        disc.process_model(model)
        self.model = model

        self.dead_conc_to_ah = L_n * area * F / 3600.0
        out_vars = [_OUT_V, _OUT_I, _OUT_Q, _OUT_T, _OUT_PHI_SEP, _OUT_ETA_PL, _OUT_PL,
                    _OUT_SEI, _OUT_QPL, _OUT_EIN, _OUT_ELOSS]
        if cfg.plating == "partially reversible":
            out_vars.append(_OUT_DEAD)
        self.solver = pybamm.IDAKLUSolver(
            rtol=cfg.rtol,
            atol=cfg.atol,
            output_variables=out_vars,
            on_failure="ignore",
            on_extrapolation="ignore",
            options={
                "max_num_steps": cfg.max_solver_steps,
                "num_steps_no_progress": 500,
                "t_no_progress": 1e-3,
                "silence_sundials_errors": True,
            },
        )
        self.build_time_s = time.perf_counter() - t0

    def initial_concentrations(self, soc):
        x = self.x0 + soc * (self.x1 - self.x0)
        y = self.y0 + soc * (self.y1 - self.y0)
        return x * self.c_n_max, y * self.c_p_max

    def solve(self, inputs, t_end):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.solver.solve(self.model, t_eval=[0.0, float(t_end)], inputs=inputs)


_ENGINES: dict = {}  # process-local cache {SimConfig: _Engine}


def get_engine(cfg: SimConfig) -> _Engine:
    eng = _ENGINES.get(cfg)
    if eng is None:
        eng = _Engine(cfg)
        _ENGINES[cfg] = eng
    return eng


def evaluate_protocol(
    currents_c,
    *,
    soc_start: float = 0.10,
    soc_end: float = 0.80,
    ambient_c: float = 25.0,
    h_w_m2k: float = 10.0,
    v_max: float = V_MAX_DEFAULT,
    t_max_c: float = T_MAX_DEFAULT_C,
    anode_potential_min_v: float = ANODE_POTENTIAL_MIN_DEFAULT_V,
    config: SimConfig | None = None,
    traces: bool = False,
) -> ChargeResult:
    """Simulate an MSCC charge from ``soc_start`` to ``soc_end``. Never raises.

    currents_c : N stage currents in C-rate (1C = 5.0 A), charging positive; stage k
        spans the k-th of N equal SOC windows.
    ambient_c : ambient (and initial cell) temperature [degC].
    h_w_m2k : total heat-transfer coefficient of the lumped thermal model.
    v_max : charger voltage ceiling (CV hold level).
    t_max_c, anode_potential_min_v : limits used for the ``feasible`` flag only.
    traces : also return the time series (time, SOC, current, voltage, temperature,
        anode potential) in ``result.traces``.
    """
    t_wall = time.perf_counter()
    res = ChargeResult(ambient_c=float(ambient_c))
    try:
        currents = np.asarray(currents_c, dtype=float).ravel()
        n = currents.size
        cfg = config or SimConfig(n_stages=n)
        if cfg.n_stages != n:
            cfg = dataclasses.replace(cfg, n_stages=n)
        res.currents_c = tuple(float(c) for c in currents)
        if n < 1 or not np.all(np.isfinite(currents)) or np.any(currents <= 0):
            res.reason = "invalid input: stage currents must be finite and > 0"
            return res
        if not (0.0 <= soc_start < soc_end <= 1.0):
            res.reason = "invalid input: need 0 <= soc_start < soc_end <= 1"
            return res
        breaks = np.linspace(soc_start, soc_end, n + 1)

        eng = get_engine(cfg)
        cap = eng.capacity_ah
        I_A = currents * eng.nominal_ah
        T_amb = float(ambient_c) + 273.15
        c_n0, c_p0 = eng.initial_concentrations(soc_start)
        q_target = (soc_end - soc_start) * cap
        k_switch = 2.0 / max(cfg.transition_soc * cap, 1e-9)
        inputs = {f"I{k}": float(I_A[k]) for k in range(n)}
        for k in range(1, n):
            inputs[f"Qb{k}"] = float((breaks[k] - soc_start) * cap)
        inputs.update(
            {
                "V_max": float(v_max),
                "k_switch": float(k_switch),
                "Q_target": float(q_target),
                "I_stall": float(min(0.02 * eng.nominal_ah, 0.5 * I_A.min())),
                "Ambient temperature [K]": T_amb,
                "Initial temperature [K]": T_amb,
                "Total heat transfer coefficient [W.m-2.K-1]": float(h_w_m2k),
                "Initial concentration in negative electrode [mol.m-3]": float(c_n0),
                "Initial concentration in positive electrode [mol.m-3]": float(c_p0),
            }
        )
        sol = eng.solve(inputs, cfg.max_charge_time_s)
        _fill_from_solution(res, sol, eng, inputs, soc_start, T_amb, cfg, t_max_c,
                            anode_potential_min_v)
        if traces and len(sol.t) > 1:
            q = -_entries(sol, _OUT_Q)
            res.traces = {
                "time_s": np.asarray(sol.t, dtype=float),
                "soc": soc_start + q / cap,
                "current_c": -_entries(sol, _OUT_I) / eng.nominal_ah,
                "voltage_v": _entries(sol, _OUT_V),
                "temperature_c": _entries(sol, _OUT_T) - 273.15,
                "anode_potential_v": _entries(sol, _OUT_PHI_SEP),
                "soc_breaks": breaks,
            }
    except Exception as exc:  # never raise into the optimiser
        res.completed = False
        res.feasible = False
        res.reason = f"exception: {type(exc).__name__}: {str(exc)[:200]}"
        res.traces = {"traceback": traceback.format_exc(limit=3)}
    finally:
        res.wall_time_s = time.perf_counter() - t_wall
    return res


def _entries(sol, name):
    return np.asarray(sol[name].entries, dtype=float)


def _fill_from_solution(res, sol, eng, inputs, soc_start, T_amb, cfg, t_max_c, phi_min_v):
    t = np.asarray(sol.t, dtype=float)
    term = getattr(sol, "termination", "") or ""
    res.termination = str(term)
    if t.size < 2:
        res.reason = f"solver failed at start ({term})"
        return
    V = _entries(sol, _OUT_V)
    q = -_entries(sol, _OUT_Q)
    T = _entries(sol, _OUT_T)
    phi = _entries(sol, _OUT_PHI_SEP)
    eta = _entries(sol, _OUT_ETA_PL)
    sei = _entries(sol, _OUT_SEI)
    cap = eng.capacity_ah

    res.soc_reached = float(soc_start + q[-1] / cap)
    res.peak_voltage_v = float(np.max(V))
    res.peak_temp_c = float(np.max(T) - 273.15)
    res.max_temp_rise_k = float(np.max(T) - T_amb)
    res.min_anode_potential_v = float(np.min(phi))
    res.min_plating_overpotential_v = float(np.min(eta))
    qpl = _entries(sol, _OUT_QPL)
    res.plating_loss_ah = float(max(qpl[-1] - qpl[0], 0.0))
    res.sei_loss_ah = float(sei[-1] - sei[0])
    res.charge_time_s = float(t[-1])
    res.mean_c_rate = float(q[-1] / max(t[-1], 1e-9) * 3600.0 / eng.nominal_ah)
    vl = V >= inputs["V_max"] - 1e-3
    res.cv_time_s = float(np.sum(np.diff(t)[vl[1:] & vl[:-1]]))
    e_in = _entries(sol, _OUT_EIN)
    e_loss = _entries(sol, _OUT_ELOSS)
    res.energy_in_wh = float(e_in[-1] - e_in[0])
    res.energy_loss_wh = float(e_loss[-1] - e_loss[0])

    reached = q[-1] >= inputs["Q_target"] * (1 - 1e-6) - 1e-9
    res.target_reached = bool(reached)
    res.completed = bool(reached)
    if not reached:
        tl = res.termination.lower()
        if "stalled" in tl:
            res.reason = "voltage-limited: current tapered to stall before target SOC"
        elif "minimum voltage" in tl:
            res.reason = "minimum-voltage event"
        elif t[-1] >= cfg.max_charge_time_s * (1 - 1e-9):
            res.reason = "time limit reached before target SOC"
        else:
            res.reason = f"solver stopped early: {term}"[:200]
        res.charge_time_s = math.nan
        res.feasible = False
        return

    viol = []
    if inputs["V_max"] - res.peak_voltage_v < -1e-3:   # 1 mV tolerance on the CV hold
        viol.append(f"V_max exceeded by {res.peak_voltage_v - inputs['V_max']:.4f} V")
    if res.peak_temp_c > t_max_c:
        viol.append(f"T_max exceeded by {res.peak_temp_c - t_max_c:.2f} K")
    if res.min_anode_potential_v < phi_min_v:
        viol.append(f"anode potential {res.min_anode_potential_v*1e3:.1f} mV < "
                    f"{phi_min_v*1e3:.1f} mV (plating)")
    res.feasible = not viol
    res.reason = "; ".join(viol)
