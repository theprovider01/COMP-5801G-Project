"""Learning agent rules (report, Sections 3.3 and 4.2).

Every rule maps a learning agent's cumulative loss vector S (S[a] = sum of past losses of
action a, over ALL past rounds regardless of the switching agent's option) and the round index t
(0-based) to a probability vector over its two actions.
"""
import numpy as np

LN_B = np.log(2)          # ln b with b = 2 actions


def policy(kind: str, S: np.ndarray, t: int) -> np.ndarray:
    """Action distribution of a learning agent.

    kind = "hedge":  p(a) proportional to exp(-eta_t * S[a]), eta_t = sqrt(8 ln b / (t + 1)).
                     No gradient step: only the cumulative scores are used. The switching agent's
                     current option does NOT enter the choice; it only enters the losses
                     that are added to S after the round.
    kind = "random": uniform over actions every round (never learns).
    kind = "ftl":    greedy follow-the-leader, plays the action with the lowest cumulative
                     loss (deterministic, no no-regret guarantee).
    """
    if kind == "hedge":
        eta = np.sqrt(8 * LN_B / (t + 1))
        w = np.exp(-eta * (S - S.min()))                 # subtract the min for numerical stability
        return w / w.sum()
    if kind == "random":
        return np.array([0.5, 0.5])
    if kind == "ftl":
        p = np.zeros(2)
        p[int(np.argmin(S))] = 1.0
        return p
    raise ValueError(f"unknown learning agent rule: {kind!r}")
