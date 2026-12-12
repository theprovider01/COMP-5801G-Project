"""Run every experiment of the report and write all figures and results/summary.csv.

Usage:  python scripts/run_experiments.py [--T 20000] [--seeds 10] [--out results]

Produces, in --out:
  summary.csv                         final eps_T, direct empirical-CCE gap (mean and max over seeds), mean number of switches (Table 2)
  Env{1,2}_A_regret_vs_H.png          Hedge's regret for each block length H and a no switching
  Env{1,2}_B_baselines.png            Hedge vs the baselines at H = 100
  Env{1,2}_C_lag.png                  share of post-switch blocks that never reach the new equilibrium
  FINAL_regret_with_baselines.png     Figure 1 of the report (both environments)
  FINAL_lag.png                       Figure 2 of the report
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from switching_hedge import ENVS, run                                  # noqa: E402
from switching_hedge.metrics import never_reach_share                  # noqa: E402
from switching_hedge.plotting import plt, loglog_band                  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--T", type=int, default=20000, help="rounds per run")
parser.add_argument("--seeds", type=int, default=10, help="independent runs per configuration")
parser.add_argument("--out", default="results", help="output folder")
args = parser.parse_args()
T, NSEEDS, OUT = args.T, args.seeds, args.out
os.makedirs(OUT, exist_ok=True)
t = np.arange(1, T + 1)

# (label, learning agent rule, block length H, switching agent mode or None for the environment's default rule)
CONFIGS = [("Hedge, H=10", "hedge", 10, None), ("Hedge, H=100", "hedge", 100, None),
           ("Hedge, H=1000", "hedge", 1000, None), ("Hedge, no switching", "hedge", T, "fixed"),
           ("Random, H=100", "random", 100, None), ("Greedy FTL, H=100", "ftl", 100, None)]
STYLE = {"Hedge, H=10": ("tab:blue", "-"), "Hedge, H=100": ("tab:orange", "-"), "Hedge, H=1000": ("tab:green", "-"),
         "Hedge, no switching": ("tab:red", "-"), "Greedy FTL, H=100": ("tab:purple", "--"), "Random, H=100": ("tab:gray", "--")}

rows, ALL, LAG = [], {}, {}
for ename, make in ENVS.items():
    env = make()
    tag = "".join(ename.split()[:2])                                     # "Env1", "Env2"
    results = {}
    for label, kind, H, mode in CONFIGS:
        runs = [run(env, kind, H, mode or env.switch_mode, s, T) for s in range(NSEEDS)]
        results[label] = (runs, H)
        eps = np.mean([r.eps[-1] for r in runs]); gap = np.mean([r.cce_gap for r in runs]); sw = np.mean([r.n_switches for r in runs])
        gap_max = np.max([r.cce_gap for r in runs])      # the epsilon that holds for every one of the runs
        rows.append([ename, label, f"{eps:.5f}", f"{gap:.5f}", f"{gap_max:.5f}", f"{sw:.0f}"])
        print(ename, label, f"eps_T={eps:.5f} CCEgap mean={gap:.5f} max={gap_max:.5f} switches={sw:.0f}", flush=True)
    ALL[ename] = {n: [r.eps for r in rs] for n, (rs, _) in results.items()}

    # Fig A: effect of H on Hedge's regret
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n in ["Hedge, H=10", "Hedge, H=100", "Hedge, H=1000", "Hedge, no switching"]:
        loglog_band(ax, t, ALL[ename][n], label=n)
    ax.set(xlabel="T (rounds)", ylabel=r"$\varepsilon_T=\max_i R_i(T)/T$", title=f"{ename}: learning agents' average regret"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_A_regret_vs_H.png", dpi=150); plt.close()

    # Fig B: baselines
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n in ["Hedge, H=100", "Greedy FTL, H=100", "Random, H=100"]:
        loglog_band(ax, t, ALL[ename][n], label=n)
    ax.set(xlabel="T (rounds)", ylabel=r"$\varepsilon_T$", title=f"{ename}: Hedge vs baselines (H=100)"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_B_baselines.png", dpi=150); plt.close()

    # Fig C: lag after a switch (H = 100)
    LAG[ename] = {n: never_reach_share(env, results[n][0], 100) for n in ["Hedge, H=100", "Greedy FTL, H=100"]}
    print(ename, "never-reach share:", {k: f"{v:.0f}%" for k, v in LAG[ename].items()}, flush=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    vals = list(LAG[ename].values())
    ax.bar(["Hedge", "Greedy FTL"], vals, color=["tab:blue", "tab:orange"])
    for i, v in enumerate(vals): ax.text(i, v + 1, f"{v:.0f}%", ha="center")
    ax.set(ylim=(0, 110), ylabel="% of post-switch blocks that never\nreach the new equilibrium", title=ename)
    plt.tight_layout(); plt.savefig(f"{OUT}/{tag}_C_lag.png", dpi=150); plt.close()

# FINAL figure 1: regret and baselines, both environments
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
for ax, ename in zip(axs, ALL):
    for n, (c, ls) in STYLE.items():
        loglog_band(ax, t, ALL[ename][n], label=n, color=c, ls=ls)
    ax.set_title(ename); ax.set_xlabel("T (rounds)")
axs[0].set_ylabel(r"$\varepsilon_T=\max_i R_i(T)/T$"); axs[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(f"{OUT}/FINAL_regret_with_baselines.png", dpi=160); plt.close()

# FINAL figure 2: lag
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
for ax, ename in zip(axs, LAG):
    vals = list(LAG[ename].values())
    ax.bar(["Hedge", "Greedy FTL"], vals, color=["tab:blue", "tab:orange"])
    for i, v in enumerate(vals): ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=12)
    ax.set_ylim(0, 112); ax.set_title(ename)
axs[0].set_ylabel("% of post-switch blocks that\nnever reach the new equilibrium")
plt.tight_layout(); plt.savefig(f"{OUT}/FINAL_lag.png", dpi=160); plt.close()

with open(f"{OUT}/summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["env", "config", "eps_T_final", "direct_CCE_gap_mean", "direct_CCE_gap_max_over_seeds", "mean_switches"]); w.writerows(rows)
print("figures and summary.csv written to", OUT)
