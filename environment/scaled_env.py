"""Phase 2 scaling study: the unchanged environment at any agent count.

``IoTSensorEnv`` and ``policy_runtime`` are hash-locked by the historical
confirmation protocol, so the agent count is varied here instead of there.
"""

from __future__ import annotations

from typing import Any, Iterable

from gymnasium.spaces import Box, Discrete
import numpy as np

import shared_config
from environment.multi_agent_env import MultiAgentSensorEnv
from environment.pettingzoo_env import IoTSensorEnv


class ScaledIoTSensorEnv(IoTSensorEnv):
    def __init__(
        self,
        scenario: str = "stable",
        regime: str = "independent",
        seed: Any = None,
        num_agents: int = shared_config.NUM_AGENTS,
        channel_capacity: Any = None,
        **kwargs: Any,
    ):
        super().__init__(scenario=scenario, regime=regime, seed=seed, **kwargs)
        if num_agents != shared_config.NUM_AGENTS:
            self._resize(num_agents, scenario, regime, seed, kwargs)
        if channel_capacity is not None:
            # Pass 3 control: regime_cfg is a per-instance copy, so this never touches shared_config.
            self.underlying_env.regime_cfg["channel_capacity"] = int(channel_capacity)

    def _resize(self, num_agents: int, scenario: str, regime: str, seed: Any, kwargs: dict) -> None:
        kwargs.pop("render_mode", None)
        self.possible_agents = [f"agent_{i}" for i in range(num_agents)]
        self.agents = self.possible_agents[:]
        self.underlying_env = MultiAgentSensorEnv(
            num_agents=num_agents, scenario=scenario, regime=regime, seed=seed, **kwargs
        )
        self.action_spaces = {a: Discrete(shared_config.NUM_ACTIONS) for a in self.possible_agents}
        self.observation_spaces = {
            a: Box(0.0, 1.0, (shared_config.ENV_OBS_DIM,), np.float32) for a in self.possible_agents
        }


def reset_policy(policy: Any, agent_ids: Iterable[str]) -> None:
    """Reset a recurrent runtime and give every agent (not only 0-3) a zero state."""
    policy.reset()
    hidden = getattr(policy, "hidden", None)
    if hidden:
        template = next(iter(hidden.values()))
        for aid in agent_ids:
            if aid not in hidden:
                hidden[aid] = template * 0
