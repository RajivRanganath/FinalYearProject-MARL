from deployment.evaluate_all import EntropyThreshold
from deployment.evaluate_scaling_pass3 import run_episode
from deployment.evaluate_scaling_pass4 import TunedThreshold


def test_tuned_threshold_reduces_to_rule_and_thins_samples():
    base = run_episode(EntropyThreshold(), 8, 201)
    assert run_episode(TunedThreshold(0.6, 1.0), 8, 201) == base
    thinned = run_episode(TunedThreshold(0.6, 0.25), 8, 201)
    assert thinned["energy"] < base["energy"]
    assert run_episode(TunedThreshold(0.6, 0.25), 8, 201) == thinned  # seeded, reproducible
