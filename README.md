# Hedge followers under a block-switching leader

Code for the project report *Showing That No-Regret Followers Reach an Empirical ε-CCE Despite a
Non-Stationary, Block-Switching Leader* (Sakshum Sharma, University of Ottawa, December 2026).

A non-learning **leader** holds one of 3 options for blocks of `H` rounds. Two coupled **followers**
each run **Hedge** (full information) in a repeated, stateless, general-sum game. Because the leader's
option changes the followers' payoff table at every block boundary, the followers' problem is
**non-stationary**; `H` sets how often. The code measures the followers' average regret (which equals the
empirical CCE gap), compares Hedge with random and greedy follow-the-leader followers, and measures whether
the followers reach the equilibrium of the leader's current option after a switch.

## Setup

```bash
pip install -r requirements.txt        # numpy, matplotlib (pytest optional)
python tests/test_basics.py            # sanity checks (a few seconds)
```

Tested with Python 3.13, numpy 2.x and matplotlib 3.x.

## Reproduce the report

```bash
python scripts/run_experiments.py --T 20000 --seeds 10 --out results    # Figures 1-2, Table 2 (full run, several minutes)
python scripts/plot_payoff.py     --T 20000 --seeds 10 --out results    # average-payoff figure (FINAL_reward.png)
```

For a quick check (seconds): `python scripts/run_experiments.py --T 2000 --seeds 2 --out /tmp/quick`.
Runs are seeded (`seed = 0 .. seeds-1`), so results are reproducible. The committed files in `results/` come from
the full run (`T = 20000`, 10 seeds).

## From the report to the code

| Report | Code |
|---|---|
| 4.1 Environment 1 (payoffs, Table 1) | `stackelberg_hedge/envs.py` → `make_env1` |
| 4.1 Environment 2 (level-based foraging) | `stackelberg_hedge/envs.py` → `make_env2` |
| 4.1 Leader rules (reactive, rotating, fixed) | `stackelberg_hedge/leaders.py` → `next_option` |
| 3.3 Hedge; 4.2 baselines (random, greedy FTL) | `stackelberg_hedge/followers.py` → `policy` |
| 3.1 The repeated game (information, timing) | `stackelberg_hedge/simulate.py` → `run` |
| 3.4 Empirical ε-CCE gap | `stackelberg_hedge/simulate.py` → `empirical_cce_gap` |
| 4.3 Result 1: regret and baselines (Figure 1, Table 2) | `scripts/run_experiments.py` → `FINAL_regret_with_baselines.png`, `summary.csv` |
| 4.4 Result 2: cost of switching | `summary.csv` (rows `Hedge, H=…` and `fixed leader`; column `mean_switches`) |
| 4.5 Result 3: lag after a switch (Figure 2) | `stackelberg_hedge/metrics.py` → `block_lag`, `never_reach_share`; `FINAL_lag.png` |
| Average-payoff figure | `scripts/plot_payoff.py`; `stackelberg_hedge/metrics.py` |

## Repository layout

```
stackelberg_hedge/   envs.py  followers.py  leaders.py  simulate.py  metrics.py  plotting.py
scripts/             run_experiments.py  plot_payoff.py
tests/               test_basics.py
results/             figures and summary.csv from the full run
```

## What is measured

* **`eps` (the curve in Figure 1).** For each follower, the regret of its *expected* play (sum over rounds of the
  expected loss under its Hedge distribution minus the loss of the best fixed action in hindsight), divided by the
  number of rounds, maximised over the two followers. It can be below zero, because the comparator is one fixed
  action; such points are clipped at 1e-5 on the log axes.
* **`cce_gap` (`direct_CCE_gap` in `summary.csv`).** The same quantity computed directly from the realized play:
  the largest gain, over the two followers, from replacing the realized play by one fixed action
  (`empirical_cce_gap`). By the identity in Step 1 of the proof it equals the realized average regret.
* **Lag.** After a real switch of the leader's option, a block "reaches" the new equilibrium if some window of 10
  consecutive rounds has at least 90 % of rounds with both followers at that option's equilibrium. The window and the
  threshold are our own choices (`block_lag`, arguments `w` and `thr`).

## Notes and limitations

* The leader has no payoff and does not learn. Environment 1's reactive rule ("move on" from the outcome the followers
  settled into) is **not** a best response; it only makes the leader depend on the followers' play.
* Hedge does not use the leader's current option to choose its action; the option enters only through the losses
  added to the cumulative scores after each round. This is why followers lag after a switch.
* Environment 2, option 2 (levels 1, 1) has two pure equilibria (the two "split" cells); the lag statistic counts
  either one. Environment 1 has a unique equilibrium per option.
* The "best fixed action in hindsight" line in the payoff figure is computed against Hedge's own play, so it is a
  fair comparator for Hedge only.
* Two small hand-designed games, 10 seeds. See the report's conclusion for what the results do and do not show.
