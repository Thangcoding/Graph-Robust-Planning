"""Regression checks for the model shared across search depths."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from algorithms.base import Action
from algorithms.planner.robust_uct import compute_robust_reward, compute_robust_value
from algorithms.planner.robust_uct_ms import GSRobustUCTMS, RobustUCTMSPlannerConfig


@pytest.mark.parametrize("power", [1, 2, 4, 32, math.inf])
@pytest.mark.parametrize("epsilon", [0, .2, .7])
def test_shared_model_backup(power, epsilon):
    cfg = RobustUCTMSPlannerConfig(p=power, uncertainty_budget=epsilon)
    planner = GSRobustUCTMS(config=cfg)
    shallow = planner.new_node(0, 0, False)
    deep = planner.new_node(0, 2, False)
    for node in (shallow, deep):
        node.actions = {0: Action(), 1: Action(T=2, Q=.4)}
        node.T = 2
    # This edge exists in the graph but has no local observations yet.
    planner.get_or_create(shallow, 0, 2, False)
    samples = []
    counts = {1: 0, 2: 0}
    visits = {shallow: 0, deep: 0}
    for node, state, reward in [(deep, 2, .5), (shallow, 1, .5), (deep, 1, 1.),
                                (shallow, 2, 0.), (deep, 2, .5), (shallow, 1, 1.)]:
        child, _ = planner.get_or_create(node, 0, state, False)
        planner.backup([(node, 0, reward, child)], child, state / 3)
        visits[node] += 1
        counts[state] += 1
        samples.append(reward)
        local = [c.state for c, n in node.actions[0].next.items() if n]
        mass = sum(counts[s] for s in local)
        future = compute_robust_value([s / 3 for s in local],
                                      [counts[s] / mass for s in local], "tv", epsilon)
        q = compute_robust_reward(samples, epsilon) + cfg.gamma * future
        n = visits[node]
        expected = max(q, .4) if math.isinf(power) else (
            (n * q**power + 2 * .4**power) / (n + 2)) ** (1 / power)
        assert node.actions[0].Q == pytest.approx(q, abs=1e-12)
        assert node.actions[0].T == n
        assert node.V == pytest.approx(expected, abs=1e-12)
    assert planner.model[(0, 0)]["R"] == samples
    planner.reset()
    assert planner.model == {}


def test_zero_reward_history_before_and_after_first_success(monkeypatch):
    from algorithms.planner import robust_uct_ms

    calls = []

    def record(samples, budget, kind):
        calls.append(list(samples))
        return compute_robust_reward(samples, budget, kind)

    monkeypatch.setattr(robust_uct_ms, "compute_robust_reward", record)
    planner = GSRobustUCTMS(config=RobustUCTMSPlannerConfig(p=1, uncertainty_budget=.2))
    node = planner.new_node(0, 0, False)
    node.actions = {0: Action()}
    child, _ = planner.get_or_create(node, 0, 1, True)
    samples = []
    for reward in [0., 0., 0., 1., 0.]:
        samples.append(reward)
        planner.backup([(node, 0, reward, child)], child, 0.)
        assert node.actions[0].Q == compute_robust_reward(samples, .2)
    assert calls == [samples[:4], samples]
