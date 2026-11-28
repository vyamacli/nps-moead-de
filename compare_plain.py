"""Compare the proposed method with plain MOEA/D-DE (same seed, temperature and budget).

    python compare_plain.py                          # runs both in parallel (2 processes)
    python compare_plain.py --proposed output --plain output_plain   # reuse finished runs

Writes fig4_comparison.png (hypervolume and best feasible charging time against the number
of simulations). The hypervolume of both runs is normalised by the non-dominated set of
the feasible evaluations of the two runs together.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from npsmoead import plotting  # noqa: E402
from npsmoead.metrics import normalisation, progress_curves  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--proposed", default="output", help="output folder of the proposed run")
    ap.add_argument("--plain", default="output_plain", help="output folder of the plain run")
    ap.add_argument("--temp", default="25")
    ap.add_argument("--budget", default="300")
    ap.add_argument("--seed", default="31")
    ap.add_argument("--fig", default="fig4_comparison.png")
    a = ap.parse_args(argv)
    runs = [(a.proposed, []), (a.plain, ["--plain"])]
    todo = [(d, extra) for d, extra in runs
            if not os.path.exists(os.path.join(d, "evaluations.csv"))]
    procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "run_demo.py"), "--temp", a.temp,
                               "--budget", a.budget, "--seed", a.seed, "--out", d] + extra)
             for d, extra in todo]
    if any(p.wait() for p in procs):
        sys.exit("a run failed")
    dfs = [pd.read_csv(os.path.join(d, "evaluations.csv")) for d, _ in runs]
    allF = np.vstack([df.loc[df.feasible, ["f_time_s", "f_dT_k"]].to_numpy() for df in dfs])
    lo, span = normalisation(allF)
    curves = []
    for df, col in zip(dfs, (plotting.BLUE, plotting.ORANGE)):
        hv, best = progress_curves(df[["f_time_s", "f_dT_k"]].to_numpy(),
                                   df.feasible.to_numpy(), lo, span)
        curves.append((df.method.iloc[0], hv, best, col))
        print(f"{df.method.iloc[0]:14s} feasible {int(df.feasible.sum()):4d}/{len(df)}  "
              f"HV {hv[-1]:.4f}  best feasible time {np.nanmin(best):.1f} s")
    plotting.plot_progress(curves, a.fig)
    print(f"figure written to {os.path.abspath(a.fig)}")


if __name__ == "__main__":
    main()
