"""The repeated game and the quantities measured on it (report, Sections 3 and 4).

One round t = 0, ..., T-1:
  1. At the start of each block (every H rounds) the switching agent picks the next option x_t.
  2. Both learning agents draw their actions independently from their current distributions.
  3. Each learning agent computes the loss of each of its actions against the other learning agent's
     actual action and the current option, and adds it to its cumulative scores S.
"""
from dataclasses import dataclass

import numpy as np

from .envs import Environment
from .learners import policy
from .switching import next_option


@dataclass
class RunResult:
    eps: np.ndarray        # eps[t] = max_i pseudo-regret_i(t+1) / (t+1)   (see run() docstring)
    cce_gap: float         # direct empirical CCE gap, computed from the realized play
    n_switches: int        # number of rounds at which the switching agent's option actually changed
    xs: np.ndarray         # switching agent option in every round, shape (T,)
    acts: np.ndarray       # learning agents' actions, shape (T, 2)


def run(env: Environment, kind: str, H: int, switch_mode: str, seed: int, T: int) -> RunResult:
    """Simulate one run of T rounds.

    kind         learning agent rule, "hedge" | "random" | "ftl" (learners.policy)
    H            block length: the switching agent may change option every H rounds
    switch_mode  "reactive" | "rotate" | "fixed" (switching.next_option)

    Returned metrics:
      eps       The curve plotted in the report. For learning agent i it is
                (sum_t <p_t, loss_t> - min_a sum_t loss_t(a)) / t, i.e. the regret of the
                *expected* play (pseudo-regret), maximised over the two learning agents.
      cce_gap   Report Step 1 computed directly: max_i [ best fixed deviation's average payoff
                minus the average payoff actually obtained ] on the realized play. The theorem
                says this equals the realized average regret; it differs from eps[-1] only by
                the sampling noise bounded in Step 3.
    """
    M = env.M
    rng = np.random.default_rng(seed)
    S = np.zeros((2, 2))                 # cumulative loss of each action, per learning agent
    expected_loss = np.zeros(2)          # cumulative expected loss under the played distribution
    x = 0
    xs = np.empty(T, int)
    acts = np.empty((T, 2), int)
    eps = np.empty(T)
    n_switches = 0

    for t in range(T):
        if t > 0 and t % H == 0 and switch_mode != "fixed":
            new_x = next_option(switch_mode, x, acts[t - H:t])
            n_switches += int(new_x != x)
            x = new_x
        P = [policy(kind, S[i], t) for i in range(2)]
        a = [int(rng.choice(2, p=P[i])) for i in range(2)]
        xs[t], acts[t] = x, a
        for i in range(2):
            loss = 1 - M[i, x, :, a[1 - i]]            # loss of each own action vs the other's actual action
            expected_loss[i] += P[i] @ loss
            S[i] += loss
        eps[t] = max(expected_loss[i] - S[i].min() for i in range(2)) / (t + 1)

    return RunResult(eps, empirical_cce_gap(M, xs, acts), n_switches, xs, acts)


def empirical_cce_gap(M: np.ndarray, xs: np.ndarray, acts: np.ndarray) -> float:
    """Largest gain, over the two learning agents, from replacing the realized play by one fixed action.

    This is the epsilon of the empirical CCE of Section 3.4: for learning agent i it is
    max_{a'} mean_t M[i, x_t, a', a_t^{-i}] - mean_t M[i, x_t, a_t^i, a_t^{-i}].
    """
    gap = 0.0
    for i in range(2):
        obtained = np.mean(M[i, xs, acts[:, i], acts[:, 1 - i]])
        best_fixed = max(np.mean(M[i, xs, k, acts[:, 1 - i]]) for k in range(2))
        gap = max(gap, best_fixed - obtained)
    return float(gap)
