"""Matplotlib figures of the demonstration scripts."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import nondominated_2d  # noqa: E402
from .problem import PHI_MIN_V, T_MAX_C, V_MAX  # noqa: E402

BLUE, ORANGE, GREY, LIGHT, INK = "#2a78d6", "#eb6834", "#7a7a7a", "#bdbdbd", "#333333"
LIMIT = "#555555"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 8,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "lines.linewidth": 1.6,
    })


def _letter(ax, label, letter):
    """x-axis label with the panel letter centred below it."""
    ax.set_xlabel(f"{label}\n\n({letter})")


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------ figure 1
def plot_front(df, path, temp_c):
    """(a) all evaluations in objective space with the feasible non-dominated front;
    (b) the fast end of the front."""
    set_style()
    feas = df[df.feasible]
    inf = df[~df.feasible & ~df.sim_failed]
    F = feas[["f_time_s", "f_dT_k"]].to_numpy()
    P = F[nondominated_2d(F)] if len(F) else np.empty((0, 2))
    P = P[np.argsort(P[:, 0])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for k, ax in enumerate(axes):
        ax.scatter(inf.f_time_s / 60, inf.f_dT_k, s=9, marker="x", lw=0.6, color=LIGHT,
                   label="Infeasible evaluations", zorder=1)
        ax.scatter(feas.f_time_s / 60, feas.f_dT_k, s=10, color=GREY, alpha=0.55, lw=0,
                   label="Feasible evaluations", zorder=2)
        if len(P):
            ax.plot(P[:, 0] / 60, P[:, 1], "-o", color=BLUE, ms=4, lw=1.2,
                    mec="white", mew=0.6, label="Non-dominated front", zorder=3)
        ax.set_ylabel("Maximum temperature rise (K)")
    _letter(axes[0], "Charging time (min)", "a")
    _letter(axes[1], "Charging time (min)", "b")
    note = f"Ambient {temp_c:g} °C"
    if len(P):
        tmin = P[0, 0]
        for ax in axes:
            ax.scatter([tmin / 60], [P[0, 1]], s=70, facecolors="none", edgecolors=INK,
                       lw=0.9, zorder=4, label="Fastest feasible protocol" if ax is axes[0] else None)
        x0, x1 = 0.96 * tmin, 1.5 * tmin
        win = np.vstack([F[(F[:, 0] >= x0) & (F[:, 0] <= x1)], P[P[:, 0] <= 1.2 * x1]])
        y0, y1 = win[:, 1].min(), win[:, 1].max()
        pad = max(0.06 * (y1 - y0), 0.4)
        axes[1].set_xlim(x0 / 60, x1 / 60)
        axes[1].set_ylim(y0 - pad, y1 + pad)
        axes[0].set_xlim(left=0)
        axes[0].set_ylim(bottom=0)
        note = f"Fastest feasible protocol: {tmin/60:.1f} min, {P[0, 1]:.1f} K; " + note
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04),
               columnspacing=1.2, handletextpad=0.4)
    fig.text(0.99, 0.0, note, ha="right", va="bottom", fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, path)


# ------------------------------------------------------------------------------ figure 2
def plot_traces(tr, currents, path, temp_c, title_note=""):
    """Current, voltage, temperature and anode potential against SOC for one protocol."""
    set_style()
    soc = 100 * tr["soc"]
    br = 100 * np.asarray(tr["soc_breaks"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=False)
    panels = [
        (axes[0, 0], tr["current_c"], "Current (C-rate)", None, "a"),
        (axes[0, 1], tr["voltage_v"], "Voltage (V)", (V_MAX, "4.2 V limit", 1), "b"),
        (axes[1, 0], tr["temperature_c"], "Cell temperature (°C)", (T_MAX_C, "45 °C limit", 1), "c"),
        (axes[1, 1], 1e3 * tr["anode_potential_v"], "Anode potential vs Li/Li$^{+}$ (mV)",
         (1e3 * PHI_MIN_V, "0 mV plating limit", -1), "d"),
    ]
    for ax, y, lab, lim, letter in panels:
        for b in br[1:-1]:
            ax.axvline(b, color="#ececec", lw=0.8, zorder=0)
        ax.plot(soc, y, color=BLUE, zorder=3)
        if lim is not None:      # label on the side of the limit line that the trace avoids
            ax.axhline(lim[0], color=LIMIT, ls="--", lw=0.9, zorder=2)
            ax.annotate(lim[1], xy=(0.98, lim[0]), xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 3 * lim[2]), textcoords="offset points", ha="right",
                        va="bottom" if lim[2] > 0 else "top", fontsize=7, color=LIMIT)
        ax.set_ylabel(lab)
        ax.set_xlim(br[0], br[-1])
        ax.set_xticks(br)
        ax.grid(axis="x", visible=False)
        _letter(ax, "State of charge (%)", letter)
    ax = axes[0, 0]
    for k, c in enumerate(currents):
        ax.text(0.5 * (br[k] + br[k + 1]), c, f"{c:.2f}C", ha="center", va="bottom",
                fontsize=7, color=INK)
    ax.set_ylim(0, max(3.2, 1.12 * max(currents)))
    tmax = float(np.max(tr["temperature_c"]))
    axes[1, 0].set_ylim(min(temp_c - 1, float(np.min(tr["temperature_c"])) - 1),
                        max(T_MAX_C + 2, tmax + 1))
    pv = 1e3 * tr["anode_potential_v"]
    axes[1, 1].set_ylim(min(-0.12 * min(pv.max(), 250), pv.min() - 5), min(pv.max() + 10, 250))
    vmin = float(np.min(tr["voltage_v"]))
    axes[0, 1].set_ylim(vmin - 0.05, V_MAX + 0.08)
    note = f"Ambient {temp_c:g} °C; charging time {tr['time_s'][-1]/60:.1f} min" + title_note
    fig.text(0.99, 0.0, note, ha="right", va="bottom", fontsize=7, color=GREY)
    fig.tight_layout()
    _save(fig, path)


# ------------------------------------------------------------------------------ figure 3
def plot_progress(curves, path):
    """curves: list of (label, hv array, best-time array, colour)."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for label, hv, best, col in curves:
        n = np.arange(1, len(hv) + 1)
        axes[0].plot(n, hv, color=col, label=label)
        axes[1].plot(n, best / 60, color=col, label=label)
    axes[0].set_ylabel("Hypervolume (normalised)")
    axes[1].set_ylabel("Best feasible charging time (min)")
    _letter(axes[0], "Number of simulations", "a")
    _letter(axes[1], "Number of simulations", "b")
    for ax in axes:
        ax.set_xlim(0, max(len(c[1]) for c in curves))
    if len(curves) > 1:
        axes[0].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, path)
