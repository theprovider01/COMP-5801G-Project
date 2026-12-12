"""Environments (report, Section 4.1).

Both environments are stateless repeated games with two learning agents (i = 0, 1), each with
b = 2 actions (0 = "A", 1 = "B"), and a switching agent with 3 options x in {0, 1, 2}.
The payoff of learning agent i is stored in a single array

    M[i, x, a, a_other]   in [0, 1]

= learning agent i's payoff when the switching agent's option is x, learning agent i plays a and the other
learning agent plays a_other. Learning agent i's loss is 1 - M[i, x, a, a_other].

Each environment also carries ``target``: for every switching agent option x, a function
(a1, a2) -> boolean array that marks the rounds in which both learning agents are at the
unique equilibrium of option x. It is used only by the lag statistic (metrics.py).
"""
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np


@dataclass
class Environment:
    """Payoff tensor plus the equilibrium markers used by the lag statistic."""
    name: str
    M: np.ndarray                                              # shape (2, 3, 2, 2)
    target: Dict[int, Callable[[np.ndarray, np.ndarray], np.ndarray]]
    switch_mode: str                                           # default switching agent rule: "reactive" or "rotate"
    equilibrium: Dict[int, tuple]                              # option -> (action of learning agent 0, action of learning agent 1) at its equilibrium


def make_env1() -> Environment:
    """Environment 1: hand-built 2x2 game.

    Payoff of learning agent i = base[i][x, a] + coupling[x] * 1[a == a_other].
    The coupling term is a -0.3 penalty for matching under options 0 and 1 and a +0.3
    bonus under option 2. Base payoffs are chosen so each option has a different unique
    equilibrium:  option 0 -> (A, B),  option 1 -> (B, A),  option 2 -> (A, A).
    """
    base = [np.array([[0.9, 0.5], [0.5, 0.9], [0.6, 0.2]]),   # learning agent 0: rows = option, cols = own action
            np.array([[0.5, 0.9], [0.9, 0.5], [0.6, 0.2]])]   # learning agent 1
    coupling = np.array([-0.3, -0.3, 0.3])
    M = np.zeros((2, 3, 2, 2))
    for i in range(2):
        for x in range(3):
            for a in range(2):
                for b in range(2):
                    M[i, x, a, b] = base[i][x, a] + coupling[x] * (a == b)
    target = {0: lambda a1, a2: (a1 == 0) & (a2 == 1),
              1: lambda a1, a2: (a1 == 1) & (a2 == 0),
              2: lambda a1, a2: (a1 == 0) & (a2 == 0)}
    return Environment("Env 1 (hand-built 2x2)", M, target, "reactive", {0: (0, 1), 1: (1, 0), 2: (0, 0)})


def make_env2(value: float = 0.9) -> Environment:
    """Environment 2: stateless level-based foraging.

    Each learning agent goes to food A (0) or food B (1). A food with level L pays only if at
    least L foragers are on it, and its value is split among the foragers on it. The
    switching agent's option sets the levels (L_A, L_B): option 0 -> (1, 2), option 1 -> (2, 1),
    option 2 -> (1, 1). Equilibria: option 0 -> both on A, option 1 -> both on B,
    option 2 -> split (one on each).
    """
    levels = np.array([[1, 2], [2, 1], [1, 1]])
    M = np.zeros((2, 3, 2, 2))
    for i in range(2):
        for x in range(3):
            for a in range(2):
                for b in range(2):
                    n_on_food = 1 + (a == b)                    # foragers on learning agent i's food
                    M[i, x, a, b] = value / n_on_food if n_on_food >= levels[x][a] else 0.0
    target = {0: lambda a1, a2: (a1 == 0) & (a2 == 0),
              1: lambda a1, a2: (a1 == 1) & (a2 == 1),
              2: lambda a1, a2: a1 != a2}
    return Environment("Env 2 (stateless LBF)", M, target, "rotate", {0: (0, 0), 1: (1, 1), 2: (0, 1)})


# name -> constructor. The default switching agent rule of each environment is stored on the Environment.
ENVS = {"Env 1 (hand-built 2x2)": make_env1, "Env 2 (stateless LBF)": make_env2}
