"""Phase 2 scaling study: the env really runs N agents through a 2-packet channel."""

import numpy as np

import shared_config
from environment.scaled_env import ScaledIoTSensorEnv
from training.env_wrapper import IoTSensorEnvWrapper


def test_eight_agents_share_two_packet_channel():
    env = ScaledIoTSensorEnv(scenario="volatile", regime="coordinated", seed=7, num_agents=8)
    obs, _ = env.reset(seed=7)
    assert len(obs) == 8
    for _ in range(20):
        _, _, _, _, infos = env.step({a: shared_config.ACTION_SAMPLE for a in env.possible_agents})
        assert sum(int(i["sample_delivered"]) for i in infos.values()) <= 2


def test_wrapper_state_scales_with_agents():
    w = IoTSensorEnvWrapper(scenario="volatile", regime="coordinated", seed=7, num_agents=16)
    assert len(w.get_obs()) == 16
    assert w.get_state_size() == 16 * shared_config.ENV_OBS_DIM == len(w.get_state())


def test_default_is_unchanged_four_agent_env():
    env = ScaledIoTSensorEnv(scenario="volatile", regime="coordinated", seed=7)
    assert env.possible_agents == [f"agent_{i}" for i in range(shared_config.NUM_AGENTS)]
