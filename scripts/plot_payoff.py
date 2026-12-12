"""Average payoff over time (Fig. 7-style): Hedge, greedy FTL, random, best fixed action in hindsight,
and the payoff if the learning agents always sat at the equilibrium of the current option.

Usage:  python scripts/plot_payoff.py [--T 20000] [--seeds 10] [--out results]

Note: the 'hindsight' line is computed against Hedge's own realized play, so it is a fair comparator
for Hedge only, not for random or FTL (whose own play would give a different line).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from switching_hedge import ENVS, run                                                      # noqa: E402
from switching_hedge.metrics import average_payoff, average_hindsight_payoff, average_equilibrium_payoff  # noqa: E402
from switching_hedge.plotting import plt                                                   # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--T", type=int, default=20000)
parser.add_argument("--seeds", type=int, default=10)
parser.add_argument("--out", default="results")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
t = np.arange(1, args.T + 1)
H = 100

fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
for ax, (ename, make) in zip(axs, ENVS.items()):
    env = make()
    curves = {"Hedge, H=100": [], "Greedy FTL, H=100": [], "Random, H=100": []}
    hindsight, equilibrium = [], []
    for seed in range(args.seeds):
        for label, kind in [("Hedge, H=100", "hedge"), ("Greedy FTL, H=100", "ftl"), ("Random, H=100", "random")]:
            r = run(env, kind, H, env.switch_mode, seed, args.T)
            curves[label].append(average_payoff(env, r))
            if kind == "hedge":
                hindsight.append(average_hindsight_payoff(env, r))
                equilibrium.append(average_equilibrium_payoff(env, r, env.equilibrium))
    for (label, c), color in zip(curves.items(), ["tab:orange", "tab:purple", "tab:gray"]):
        C = np.array(c); m, sd = C.mean(0), C.std(0)
        ax.plot(t, m, color=color, label=label, ls="-" if "Hedge" in label else "--")
        ax.fill_between(t, m - sd, m + sd, color=color, alpha=0.15)
    ax.plot(t, np.mean(hindsight, 0), color="tab:blue", label="Best fixed action in hindsight (vs Hedge's play)")
    ax.plot(t, np.mean(equilibrium, 0), color="tab:green", ls=":", lw=2, label="Equilibrium of the current option")
    ax.set_xscale("log"); ax.set_title(ename); ax.set_xlabel("T (rounds)")
    finals = {k: float(np.mean([c[-1] for c in v])) for k, v in curves.items()}
    finals["hindsight (vs Hedge's play)"] = float(np.mean([c[-1] for c in hindsight]))
    finals["equilibrium of current option"] = float(np.mean([c[-1] for c in equilibrium]))
    print(ename, {k: round(v, 3) for k, v in finals.items()})
axs[0].set_ylabel("Average payoff per learning agent"); axs[1].legend(fontsize=7, loc="center right")
plt.tight_layout(); plt.savefig(f"{args.out}/FINAL_reward.png", dpi=160)
print("saved", f"{args.out}/FINAL_reward.png")
