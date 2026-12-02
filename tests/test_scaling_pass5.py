from deployment.evaluate_scaling_pass3 import run_episode
from deployment.evaluate_scaling_pass4 import SEEDS3, _replicas
from deployment.evaluate_scaling_pass5 import Thinned


def test_thinning_reduces_to_qmix_and_thins_samples():
    plain = _replicas(8, "qmix", SEEDS3)[0]
    base = run_episode(plain, 8, 201)
    assert run_episode(Thinned(plain, 8, 1.0), 8, 201) == base  # p=1 is plain QMIX, GRU reset included
    thinned = run_episode(Thinned(plain, 8, 0.25), 8, 201)
    assert thinned["energy"] < base["energy"]
    assert run_episode(Thinned(plain, 8, 0.25), 8, 201) == thinned  # seeded, reproducible
    assert run_episode(plain, 8, 201) == base  # wrapper leaves the replica reusable
