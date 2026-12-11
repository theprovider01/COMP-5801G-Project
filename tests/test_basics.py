"""Sanity checks. Run with:  python -m pytest tests   (or: python tests/test_basics.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stackelberg_hedge import ENVS, run                      # noqa: E402
from stackelberg_hedge.followers import policy               # noqa: E402


def test_payoffs_in_unit_interval():
    for make in ENVS.values():
        M = make().M
        assert M.min() >= 0 and M.max() <= 1


def test_target_markers_are_exactly_the_pure_equilibria():
    """The cells marked by env.target[x] are exactly the pure Nash equilibria of option x.
    Environment 1 has a unique one per option; Environment 2's option 2 has two (the two 'split' cells)."""
    for make in ENVS.values():
        env = make()
        for x in range(3):
            nash = {(a, b) for a in range(2) for b in range(2)
                    if env.M[0, x, a, b] >= env.M[0, x, 1 - a, b] and env.M[1, x, b, a] >= env.M[1, x, 1 - b, a]}
            marked = {(a, b) for a in range(2) for b in range(2) if bool(env.target[x](np.array(a), np.array(b)))}
            assert nash == marked, (env.name, x, nash, marked)
            assert env.equilibrium[x] in nash
            if env.name.startswith("Env 1"):
                assert len(nash) == 1


def test_hedge_is_a_distribution():
    p = policy("hedge", np.array([3.0, 7.0]), 10)
    assert np.isclose(p.sum(), 1) and (p > 0).all() and p[0] > p[1]


def test_cce_gap_is_nonnegative_and_small_for_hedge():
    env = ENVS["Env 1 (hand-built 2x2)"]()
    r = run(env, "hedge", 100, env.leader_mode, seed=0, T=3000)
    assert r.cce_gap >= 0 and r.cce_gap < 0.05 and r.eps[-1] < 0.05


def test_fixed_leader_never_switches():
    env = ENVS["Env 2 (stateless LBF)"]()
    assert run(env, "hedge", 50, "fixed", seed=0, T=500).n_switches == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
