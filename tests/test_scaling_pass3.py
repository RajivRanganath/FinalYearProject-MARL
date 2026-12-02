import math

from deployment import evaluate_scaling as p1
from deployment import evaluate_scaling_pass3 as p3
from deployment.evaluate_all import EntropyThreshold


def test_pass3_runner_matches_locked_runner_and_hybrid_limits():
    seed, n = 201, 8
    qmix = lambda: p3._replicas("n8", "qmix", True)[0]
    assert p3.run_episode(EntropyThreshold(), n, seed) == p1.run_episode(EntropyThreshold(), n, seed)
    pure_q = p1.run_episode(qmix(), n, seed)
    assert p3.run_episode(qmix(), n, seed) == pure_q
    assert p3.run_episode(p3.Hybrid(qmix(), 0.0), n, seed) == pure_q
    assert p3.run_episode(p3.Hybrid(qmix(), math.inf), n, seed) == p1.run_episode(EntropyThreshold(), n, seed)


def test_capacity_override_changes_contention():
    wide = p3.run_episode(EntropyThreshold(), 8, 201, capacity=8)
    assert wide["channel_blocks"] == 0
    assert p3.run_episode(EntropyThreshold(), 8, 201)["channel_blocks"] > 0
