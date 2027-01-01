# NPS-MOEA/D-DE for multi-objective fast charging of a lithium-ion cell

Minimal demonstration code for the article *"A Neural Pre-Selection-Assisted MOEA/D-DE for
Multi-Objective Fast Charging Optimization of Lithium-Ion Batteries Under a Lithium Plating
Constraint"*, published in *Biomimetics* **2027**, *12*(1), 22:
https://www.mdpi.com/2313-7673/12/1/22

> **Licence.** This repository is released under the MIT License (see `LICENSE`).

**What this repository is:** a minimal implementation of the method. It runs the proposed
optimiser (or plain MOEA/D-DE) on the five-stage constant-current charging problem with
PyBaMM, saves every simulated protocol and draws figures.

**What it is not:** the code of the full study. The competing algorithms, the benchmark
suites, the statistical analysis, the network training code and the per-run records of
the study are not included. The full code and the per-run records of the study are
available from the author on request.

## Citation

If you use this code, please cite:

Yamaçlı, V. A Neural Pre-Selection-Assisted MOEA/D-DE for Multi-Objective Fast Charging
Optimization of Lithium-Ion Batteries Under a Lithium Plating Constraint. *Biomimetics* **2027**,
*12*(1), 22. https://www.mdpi.com/2313-7673/12/1/22

## Problem

* Cell: LG M50 21700 (NMC811 / graphite-SiOx, 5 Ah), PyBaMM parameter set `OKane2022`.
* Model: DFN with a lumped thermal model and the coupled degradation options of O'Kane et
  al. (2022) (partially reversible lithium plating, solvent-diffusion-limited SEI, SEI and
  plating porosity change, particle swelling and cracking, SEI on cracks, stress-driven
  loss of active material); IDAKLU solver.
* Protocol: five constant-current stages over equal SOC windows from 10 % to 80 % SOC;
  at 4.2 V the charger holds the voltage and the current tapers.
* Decision variables: the five stage currents, each in [0.2, 3] C.
* Objectives (minimised): charging time and maximum cell temperature rise.
* Constraints: cell temperature <= 45 °C; anode potential (negative-electrode surface
  potential difference at the separator interface) >= 0 V vs Li/Li+ (lithium plating);
  target SOC reached.
* Ambient temperature: 25 °C or 10 °C.

## Method in brief

MOEA/D-DE (Li & Zhang 2009) with population 50, Das-Dennis weight vectors, neighbourhood
size 5, mating from the neighbourhood with probability 0.9, DE/rand/1 (F = 0.5, CR = 1.0)
with polynomial mutation, a normalised Tchebycheff function with constraint-domination,
and at most one replacement per offspring. Neural pre-selection: for every subproblem,
three DE candidates are generated; a pre-trained ensemble of five neural networks predicts
their charging time, temperature rise and minimum anode potential; the candidate that wins
the optimiser's own constrained Tchebycheff comparison on the predictions (ties: larger
predicted probability of feasibility) is the only one simulated. The network is never
retrained during a run, and every reported value comes from a PyBaMM simulation.

The network file `data/deepens.npz` (4.0 MB; five multilayer perceptrons, 4 x 256 SiLU
units) was trained on 54,240 simulations of this problem and is used unchanged.

## Requirements

Python 3.12 (tested with 3.12.4 on 64-bit Windows) and the packages in
`requirements.txt` (PyBaMM 26.10, NumPy, SciPy, pandas, Matplotlib):

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

All scripts run from the repository folder and need nothing outside it.

| Command | What it does | Run time* |
|---|---|---|
| `python run_demo.py` | Proposed method, 25 °C, 300 simulations, seed 31; writes `output/` | ~5 min |
| `python run_demo.py --temp 10 --seed 7 --out output_T10` | other temperature / seed | ~5 min |
| `python run_demo.py --plain --out output_plain` | plain MOEA/D-DE (no pre-selection) | ~5 min |
| `python compare_plain.py` | runs both of the above in parallel (or reuses `output/` and `output_plain/`) and plots both curves | ~5 min |
| `python plot_protocol.py 1.5 1.4 1.2 1.0 0.8` | simulates and plots one protocol given as five C-rates | ~10 s |
| `python run_demo.py --out output --replot` | redraws the figures of a finished run from its CSV | ~10 s |

\* one process per run on a desktop PC (about 0.9 s per simulation plus a few seconds to
build the PyBaMM model); the paper's runs use 3000 simulations. With a small budget (for
example 60 simulations at 10 °C) a run may end without any feasible protocol; no figures
are drawn then.

`run_demo.py` writes to the `--out` folder:

* `evaluations.csv`: one row per simulation, in evaluation order: phase, generation,
  subproblem, chosen candidate, the five currents (C), objectives, constraint values,
  constraint violation, feasibility, peak temperature, minimum anode potential, reached
  SOC and a flag for the non-dominated feasible protocols;
* `summary.json`: number of feasible simulations, front size, fastest feasible protocol,
  final hypervolume;
* `fig1_front.png`: all evaluations in objective space with the feasible non-dominated front;
  (b) zooms into the fast end;
* `fig2_traces.png`: current, voltage, cell temperature and anode potential against SOC for
  the fastest feasible protocol found, with the limits;
* `fig3_progress.png`: hypervolume and best feasible charging time against the number of
  simulations.

The hypervolume uses objectives normalised by the ideal and nadir of the non-dominated
feasible set of the run (of both runs in `compare_plain.py`) and the reference point
(1.1, 1.1); values are therefore comparable only within one figure.

## Sample outputs

`examples/` holds the outputs of `python run_demo.py` (25 °C, 300 simulations, seed 31:
`evaluations.csv`, `summary.json`, `fig1`–`fig3`) and the figure of `python
compare_plain.py` with the same settings (`fig4_comparison.png`; the plain run's own files
are not included).

| 25 °C, 300 simulations, seed 31 | NPS-MOEA/D-DE | plain MOEA/D-DE |
|---|---|---|
| Feasible simulations | 136 | 12 |
| Non-dominated feasible protocols | 22 | 8 |
| Fastest feasible charge (10→80 % SOC) | 1924 s (32.1 min), ΔT = 19.4 K | 2512 s (41.9 min), ΔT = 16.2 K |
| Hypervolume (joint normalisation, `fig4`) | 0.982 | 0.764 |

The fastest feasible protocol found by the proposed method is 1.73 / 1.96 / 1.19 / 1.35 /
0.94 C. Both runs start from the same initial population (same seed), so their curves
coincide for the first 50 simulations.

![Non-dominated front](examples/fig1_front.png)

![Traces of the fastest feasible protocol](examples/fig2_traces.png)

![Progress against the number of simulations](examples/fig3_progress.png)

![Proposed vs plain MOEA/D-DE](examples/fig4_comparison.png)

A short run like this one shows the mechanics, not the results of the paper (3000
simulations, 30 seeds).

## Notes

* PyBaMM may print a one-time notice about optional telemetry on first import; set the
  environment variable `PYBAMM_DISABLE_TELEMETRY=true` to switch it off.
* Results depend slightly on the PyBaMM / SUNDIALS build; use the versions in
  `requirements.txt` to reproduce the sample outputs.
