"""Exact (robust) value iteration for tabular environments.

    Q(s, a) = R(s, a) + gamma * W(V(s'))        V(s) = max_a Q(s, a)        V(terminal) = 0

R is the expected reward and W the expectation over s' ~ P(.|s, a) when eps = 0 (non-robust). When eps > 0 both are
replaced by their worst case over the total-variation ball of radius eps around P(.|s, a) (robust), in the same split
form as the backup of the robust planners (robust reward + gamma * robust value).

    q_star = solve(env, gamma=0.99, eps=0.1)
    q_star[state]        # array: Q*(state, a) for every legal action a
"""
from __future__ import annotations

import os
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.algorithms.planner.robust_uct import compute_robust_value  # noqa: E402


def is_terminal(env, s: int) -> bool:
    return env.is_terminal(s) if hasattr(env, "is_terminal") else env.tile(s) in "HG"


def is_goal(env, s: int) -> bool:
    return s == env.goal if hasattr(env, "goal") else env.tile(s) == "G"


def legal_actions(env, s: int) -> range:
    return range(env.max_bet(s)) if hasattr(env, "max_bet") else range(env.action_space.n)


def mean_under(values: np.ndarray, probs: np.ndarray, eps: float) -> float:
    """E_p[values] when eps = 0, else its worst case (lowest value) over the TV ball of radius eps around p."""
    if eps == 0:
        return float(probs @ values)
    return float(compute_robust_value(values, probs, "tv", eps))


class _Transition(NamedTuple):
    probabilities: np.ndarray
    next_states: np.ndarray
    nonterminal: np.ndarray
    immediate_reward: float


def _transition(env, state: int, action: int, eps: float) -> _Transition:
    """Precompute the parts of a Bellman update that stay fixed across iterations."""
    probabilities, next_states = zip(*env.P[state][action])
    probabilities = np.asarray(probabilities)
    next_states = np.asarray(next_states)
    nonterminal = np.array([not is_terminal(env, n) for n in next_states])

    if eps > 0 and hasattr(env, "outcomes"):
        # Different demand outcomes can produce the same state but different rewards.
        reward_probs, _, rewards = zip(*env.outcomes(state, action))
    else:
        reward_probs = probabilities
        if hasattr(env, "reward"):
            rewards = [env.reward(state, action, n) for n in next_states]
        else:
            rewards = [float(is_goal(env, n)) for n in next_states]

    immediate = mean_under(np.asarray(rewards), np.asarray(reward_probs), eps)
    return _Transition(probabilities, next_states, nonterminal, immediate)


def solve(env, gamma: float, eps: float, tol: float = 1e-10,
          max_iter: int = 100_000) -> dict[int, np.ndarray]:
    """Return Q*[state][action] for each nonterminal state in the exact model."""
    # Keep actions in their original order so the array index is the action ID.
    model = {
        state: [_transition(env, state, action, eps) for action in legal_actions(env, state)]
        for state in range(env.num_states)
        if not is_terminal(env, state)
    }

    values = np.zeros(env.num_states)
    for _ in range(max_iter):
        # Every action uses the previous iteration's values. Terminal values stay zero.
        new_values = np.zeros(env.num_states)
        q_values = {}
        for state, actions in model.items():
            scores = []
            for transition in actions:
                future = values[transition.next_states] * transition.nonterminal
                continuation = mean_under(future, transition.probabilities, eps)
                scores.append(transition.immediate_reward + gamma * continuation)
            q_values[state] = np.array(scores)
            new_values[state] = max(scores, default=0.0)

        if np.max(np.abs(new_values - values)) < tol:
            return q_values
        values = new_values

    raise RuntimeError(f"value iteration did not converge in {max_iter} iterations (eps={eps})")
