"""Run the neural pre-selection-assisted MOEA/D-DE (or plain MOEA/D-DE) on the
five-stage fast-charging problem and save the evaluated protocols and figures.

    python run_demo.py                       # proposed method, 25 degC, 300 simulations
    python run_demo.py --temp 10 --seed 7
    python run_demo.py --plain --out output_plain

Outputs in --out: evaluations.csv (one row per simulation), summary.json,
fig1_front.png, fig2_traces.png, fig3_progress.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import npsmoead  # noqa: E402
from npsmoead.metrics import nondominated_2d, normalisation, progress_curves  # noqa: E402
from npsmoead.moead_de import MOEADDE  # noqa: E402
from npsmoead.preselect import load_preselector  # noqa: E402
from npsmoead.problem import ChargingProblem, simulate  # noqa: E402


def run(temp, budget, seed, plain, verbose=True):
    """One optimisation run; returns a DataFrame with one row per simulation."""
    prob = ChargingProblem(temp)
    pre = None if plain else load_preselector(temp)
    algo = MOEADDE(prob.xl, prob.xu, budget, seed, pop_size=50, preselector=pre)
    rows = []
    t0 = time.perf_counter()

    def evaluate(x, info):
        c, F, cv, q = prob.evaluate(x)
        row = dict(eval=len(rows) + 1, **info)
        row.update({f"I{k + 1}_C": float(c[k]) for k in range(len(c))})
        row.update(q)
        rows.append(row)
        n = len(rows)
        if verbose and (n % 25 == 0 or n == budget):
            feas = [r for r in rows if r["feasible"]]
            best = min((r["f_time_s"] for r in feas), default=float("nan"))
            print(f"  {n:4d}/{budget} simulations  feasible {len(feas):4d}  "
                  f"best feasible time {best:7.1f} s  elapsed {time.perf_counter() - t0:6.0f} s",
                  flush=True)
        return F, cv

    algo.run(evaluate)
    df = pd.DataFrame(rows)
    df.attrs["wall_s"] = time.perf_counter() - t0
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--temp", type=float, default=25.0, choices=[25.0, 10.0],
                    help="ambient temperature in degC (25 or 10; the network covers 10-25)")
    ap.add_argument("--budget", type=int, default=300, help="number of simulations (default 300)")
    ap.add_argument("--seed", type=int, default=31, help="random seed (default 31)")
    ap.add_argument("--plain", action="store_true", help="plain MOEA/D-DE (no pre-selection)")
    ap.add_argument("--out", default="output", help="output folder (default ./output)")
    ap.add_argument("--replot", action="store_true",
                    help="only redraw the figures from <out>/evaluations.csv (no optimisation)")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    method = "MOEA/D-DE" if a.plain else "NPS-MOEA/D-DE"
    os.makedirs(a.out, exist_ok=True)
    print(f"package: {os.path.dirname(npsmoead.__file__)}")
    if a.replot:
        df = pd.read_csv(os.path.join(a.out, "evaluations.csv"))
        with open(os.path.join(a.out, "summary.json"), encoding="utf-8") as fh:
            old = json.load(fh)
        method, a.temp, a.budget, a.seed = old["method"], old["ambient_c"], old["budget"], old["seed"]
        df.attrs["wall_s"] = old["wall_s"]
        df = df.drop(columns=["method", "nondominated"])
        print(f"redrawing the figures of {method}: ambient {a.temp:g} degC, budget {a.budget}, "
              f"seed {a.seed}")
    else:
        print(f"{method}: ambient {a.temp:g} degC, budget {a.budget}, seed {a.seed}")
        print("building the PyBaMM model (first simulation takes longer) ...", flush=True)
        df = run(a.temp, a.budget, a.seed, a.plain)
    feas = df[df.feasible]
    F = feas[["f_time_s", "f_dT_k"]].to_numpy()
    df["nondominated"] = False
    if len(feas):
        df.loc[feas.index[nondominated_2d(F)], "nondominated"] = True
    df.insert(0, "method", method)
    if not a.replot:
        df.to_csv(os.path.join(a.out, "evaluations.csv"), index=False)   # full precision

    from npsmoead import plotting
    summary = dict(method=method, ambient_c=a.temp, budget=a.budget, seed=a.seed,
                   n_simulations=int(len(df)), n_feasible=int(len(feas)),
                   front_size=int(df.nondominated.sum()), wall_s=round(df.attrs["wall_s"], 1))
    if len(feas):
        lo, span = normalisation(F)
        hv, best = progress_curves(df[["f_time_s", "f_dT_k"]].to_numpy(), df.feasible.to_numpy(),
                                   lo, span)
        b = feas.loc[feas.f_time_s.idxmin()]
        cur = [float(b[f"I{k + 1}_C"]) for k in range(5)]
        summary.update(best_feasible_time_s=round(float(b.f_time_s), 2),
                       best_feasible_dT_k=round(float(b.f_dT_k), 3),
                       best_protocol_C=[round(c, 4) for c in cur],
                       hv_final=round(float(hv[-1]), 5),
                       hv_normalisation=dict(ideal=lo.tolist(), span=span.tolist()))
        plotting.plot_front(df, os.path.join(a.out, "fig1_front.png"), a.temp)
        r = simulate(cur, a.temp, traces=True)
        plotting.plot_traces(r.traces, cur, os.path.join(a.out, "fig2_traces.png"), a.temp,
                             "; fastest feasible protocol")
        plotting.plot_progress([(method, hv, best, plotting.BLUE)],
                               os.path.join(a.out, "fig3_progress.png"))
    else:
        print("no feasible protocol found, so no figures were drawn; increase --budget")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"results written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
