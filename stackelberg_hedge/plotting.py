"""Shared matplotlib style and the mean +/- std band helper for the figures."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 12,
                     "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 10})

FLOOR = 1e-5   # regret can be <= 0 (the comparator is a single fixed action); clip for the log axis


def loglog_band(ax, t, curves, label=None, color=None, ls="-"):
    """Mean of the curves (one per seed) on log-log axes with a +/- 1 std band; values are clipped at FLOOR."""
    C = np.clip(np.array(curves), FLOOR, None)
    m, sd = C.mean(0), C.std(0)
    line, = ax.loglog(t, m, label=label, color=color, ls=ls)
    ax.fill_between(t, np.clip(m - sd, FLOOR, None), m + sd, color=line.get_color(), alpha=0.12)
    return line
