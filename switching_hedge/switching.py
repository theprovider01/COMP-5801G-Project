"""Switching-agent option rules (report, Section 4.1).

The switching agent has no payoff and does not learn. It holds one option for a block of H rounds
and the rule below picks the option of the next block. The theorem in the report holds
for any such rule.
"""
import numpy as np


def reactive_rule(prev_acts: np.ndarray) -> int:
    """Environment 1's rule: 'move on' from the outcome the learning agents settled into.

    ``prev_acts`` has shape (H, 2): the learning agents' actions in the last block. Each round
    is classified as profile 2 if the learning agents matched, 0 if they played (A, B), and 1 if
    they played (B, A). The switching agent then picks the option that follows the most common
    profile in the cycle 0 -> 1 -> 2 -> 0. This is NOT a best response (the switching agent has no
    payoff); it is only a rule that makes the switching agent depend on the learning agents' play and
    keep switching.
    """
    profile = np.where(prev_acts[:, 0] == prev_acts[:, 1], 2, np.where(prev_acts[:, 0] == 0, 0, 1))
    votes = [np.mean((profile + 1) % 3 == k) for k in range(3)]
    return int(np.argmax(votes))


def next_option(mode: str, x: int, prev_acts: np.ndarray) -> int:
    """Option for the next block.

    mode = "reactive": reactive_rule (Environment 1).
    mode = "rotate":   0 -> 1 -> 2 -> 0 every block (Environment 2).
    mode = "fixed":    never switch (stationary control).
    """
    if mode == "fixed":
        return x
    if mode == "rotate":
        return (x + 1) % 3
    if mode == "reactive":
        return reactive_rule(prev_acts)
    raise ValueError(f"unknown switching agent mode: {mode!r}")
