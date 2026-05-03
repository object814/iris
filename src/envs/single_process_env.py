from typing import Any, Tuple

import numpy as np

from .done_tracker import DoneTrackerEnv


class SingleProcessEnv(DoneTrackerEnv):
    def __init__(self, env_fn):
        super().__init__(num_envs=1)
        self.env = env_fn()
        # Continuous action space: expose action dimensionality for the agent /
        # collector to build their Gaussian policy and the world model's
        # action projection.
        self.act_dim = int(self.env.action_space.shape[0])
        self.proprio_dim = int(getattr(self.env, "proprio_dim", 0))

    @property
    def last_proprio(self) -> np.ndarray:
        """(1, proprio_dim) float32 — most recent proprio after reset/step."""
        p = getattr(self.env, "last_proprio", np.zeros(self.proprio_dim, dtype=np.float32))
        return p[None, ...]  # (1, D)

    def should_reset(self) -> bool:
        return self.num_envs_done == 1

    def reset(self) -> np.ndarray:
        self.reset_done_tracker()
        obs = self.env.reset()
        return obs[None, ...]

    def step(self, action) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        # action is expected to be ndarray of shape (1, act_dim).
        obs, reward, done, _ = self.env.step(np.asarray(action[0], dtype=np.float32))
        done = np.array([done])
        self.update_done_tracker(done)
        return obs[None, ...], np.array([reward]), done, None

    def render(self) -> None:
        self.env.render()

    def close(self) -> None:
        self.env.close()
