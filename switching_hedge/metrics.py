"""Statistics computed from runs: lag after a switch, average payoff curves."""
import numpy as np

from .envs import Environment
from .simulate import RunResult


def block_lag(env: Environment, x: int, a1: np.ndarray, a2: np.ndarray, H: int, w: int = 10, thr: float = 0.9) -> int:
    """First round index j of a block at which the learning agents have reached the equilibrium of option x.

    'Reached' means: some window of w consecutive rounds (starting at j) in which at least
    a fraction thr of the rounds have both learning agents at the equilibrium of option x.
    Returns H if no such window exists (the block never reaches it). The window length
    w = 10 and threshold thr = 0.9 are our own choices (report, Section 4.5).
    """
    hit = env.target[x](a1, a2).astype(float)
    for j in range(0, H - w + 1):
        if hit[j:j + w].mean() >= thr:
            return j
    return H


def never_reach_share(env: Environment, runs: list, H: int) -> float:
    """Percentage of post-switch blocks (blocks whose option differs from the previous block's)
    in which the learning agents never reach the new option's equilibrium.

    The first block is excluded because there is no switch before it.
    """
    never = []
    for r in runs:
        for b in range(1, len(r.xs) // H):
            if r.xs[b * H] == r.xs[(b - 1) * H]:
                continue                                  # not a real switch
            s = slice(b * H, (b + 1) * H)
            never.append(block_lag(env, r.xs[b * H], r.acts[s, 0], r.acts[s, 1], H) >= H)
    return 100.0 * float(np.mean(never))


def average_payoff(env: Environment, r: RunResult) -> np.ndarray:
    """Running average payoff per learning agent (mean of the two learning agents), length T."""
    M, xs, acts = env.M, r.xs, r.acts
    pay = np.mean([M[i, xs, acts[:, i], acts[:, 1 - i]] for i in range(2)], axis=0)
    return np.cumsum(pay) / np.arange(1, len(xs) + 1)


def average_hindsight_payoff(env: Environment, r: RunResult) -> np.ndarray:
    """Running average payoff of the best fixed action in hindsight against the realized play of the others
    (per learning agent, then averaged over learning agents)."""
    M, xs, acts = env.M, r.xs, r.acts
    best = np.mean([np.max([np.cumsum(M[i, xs, k, acts[:, 1 - i]]) for k in range(2)], axis=0) for i in range(2)], axis=0)
    return best / np.arange(1, len(xs) + 1)


def average_equilibrium_payoff(env: Environment, r: RunResult, equilibrium: dict) -> np.ndarray:
    """Running average payoff if, in every round, the learning agents sat at the equilibrium of the current option.

    ``equilibrium`` maps option x to the pair of action indices (learning agent 0, learning agent 1).
    """
    M, xs = env.M, r.xs
    pay = np.mean([[M[i, x, equilibrium[x][i], equilibrium[x][1 - i]] for x in xs] for i in range(2)], axis=0)
    return np.cumsum(pay) / np.arange(1, len(xs) + 1)
