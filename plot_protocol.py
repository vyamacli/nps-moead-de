"""Simulate one five-stage protocol (stage currents in C-rate) and plot its traces.

    python plot_protocol.py 1.5 1.4 1.2 1.0 0.8
    python plot_protocol.py 2 2 1.5 1 0.8 --temp 10 --out protocol_T10.png
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from npsmoead import plotting  # noqa: E402
from npsmoead.problem import LB, UB, ChargingProblem, simulate  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("currents", type=float, nargs=5, help="five stage currents in C-rate")
    ap.add_argument("--temp", type=float, default=25.0, help="ambient temperature in degC")
    ap.add_argument("--out", default="protocol.png", help="output PNG file")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    cur = [min(max(c, LB), UB) for c in a.currents]
    if cur != a.currents:
        print(f"currents clipped to [{LB}, {UB}] C: {cur}")
    r = simulate(cur, a.temp, traces=True)
    q = ChargingProblem(a.temp).quantities(r)
    print(f"charging time {q['f_time_s']:.1f} s, max temperature rise {q['f_dT_k']:.2f} K, "
          f"peak temperature {q['peak_temp_c']:.2f} degC, "
          f"min anode potential {q['min_anode_potential_mV']:.2f} mV, "
          f"SOC reached {100 * q['soc_reached']:.2f} %, feasible: {q['feasible']}")
    if not r.traces or "soc" not in r.traces:
        sys.exit(f"simulation failed: {r.reason}")
    plotting.plot_traces(r.traces, cur, a.out, a.temp,
                         "" if q["feasible"] else "; constraints violated")
    print(f"figure written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
