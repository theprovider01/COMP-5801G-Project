"""Hedge followers under a block-switching leader in a repeated, stateless game.

Modules
-------
envs        Environment 1 (hand-built 2x2) and Environment 2 (stateless level-based foraging).
followers   Follower action distributions: Hedge, uniform random, greedy follow-the-leader.
leaders     Leader option rules: reactive, rotating, fixed.
simulate    The repeated-game loop and the metrics computed from one run.
metrics     Lag statistic and average-payoff curves used in the figures.

See README.md for how the code maps to the report.
"""
from .envs import ENVS, Environment, make_env1, make_env2
from .simulate import RunResult, run
