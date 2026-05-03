"""
metaworld_env.py

Factory + thin adapter to run Metaworld (gymnasium, continuous action, dict obs)
inside IRIS's classic-gym collection pipeline.

Pipeline:
    gymnasium Meta-World/MT1
      -> ProprioMultiImageObsWrapper  (multi-camera stacked as HxWx(3*N))
      -> RewardTuningWrapper          (step penalty + success bonus)
      -> _StripObsToImage             (ndarray obs = image only)
      -> _Gymnasium2GymContinuous     (classic-gym API, continuous Box action)

The resulting env exposes:
    - observation_space : gym.spaces.Box(uint8, (H, W, 3*num_cameras))
    - action_space      : gym.spaces.Box(float32, (act_dim,))   -- continuous
    - reset()           -> obs (ndarray)
    - step(action)      -> obs, reward, done, info

IRIS was originally written for Atari (discrete actions). This module lets us
plug Metaworld in without changing the high-level training loop; the continuous
action is fed directly to the world model via a linear projection (see
models/world_model.py) so there is no discretisation.
"""
from __future__ import annotations

import os
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["XDG_RUNTIME_DIR"] = "/tmp"
os.environ["EGL_LOG_LEVEL"] = "fatal"
import warnings
warnings.filterwarnings("ignore", message="Constant.*may be too high")
warnings.filterwarnings("ignore", message=".*Please upgrade to Gymnasium.*")
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import gym  # classic gym (what IRIS uses)
import gymnasium


# Make the Metaworld package importable when IRIS is launched from inside
# third_party/iris (its CWD). The repo root sits three levels up.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import metaworld  # noqa: F401 — registers the Meta-World gymnasium envs
from metaworld.wrappers import ProprioMultiImageObsWrapper  # noqa: E402


class _StripObsToImage(gymnasium.ObservationWrapper):
    """Reduce the ProprioMultiImage dict obs to the raw stacked image.

    IRIS's collector / tokenizer expects `obs` to be a plain ndarray of shape
    (H, W, C). The 'proprio' field is preserved on the wrapper so the
    collection pipeline can access it via ``env.last_proprio``.
    """

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, gymnasium.spaces.Dict)
        assert "image" in env.observation_space.spaces
        self.observation_space = env.observation_space.spaces["image"]
        # Expose proprio dim for downstream code.
        proprio_space = env.observation_space.spaces.get("proprio")
        self.proprio_dim = int(proprio_space.shape[0]) if proprio_space is not None else 0
        self.last_proprio = np.zeros(self.proprio_dim, dtype=np.float32)

    def observation(self, obs):
        self.last_proprio = np.asarray(obs["proprio"], dtype=np.float32)
        return obs["image"]


class _RewardTuningWrapperV2(gymnasium.Wrapper):
    """Linear remap of Metaworld's raw reward into a target range.

    Mirrors `dreamerv3/envs/metaworld_wrappers.RewardTuningWrapperV2`. Raw
    Metaworld reward is in [-1, 1] (dense shaped). Remapping to [-1, 0] means
    *every* step has a non-positive reward, so the agent can't farm reward by
    lingering at the goal state — it has to actually end the episode to stop
    accumulating negative return. This matches what dreamerv3 uses for its
    Metaworld runs, keeping the IRIS↔dreamer comparison apples-to-apples.
    """

    def __init__(
        self,
        env: gymnasium.Env,
        original_reward_range: tuple = (-1.0, 1.0),
        target_reward_range: tuple = (-1.0, 0.0),
    ):
        super().__init__(env)
        self._orig_min, self._orig_max = original_reward_range
        self._target_min, self._target_max = target_reward_range

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        normed = (float(reward) - self._orig_min) / (self._orig_max - self._orig_min)
        scaled = self._target_min + normed * (self._target_max - self._target_min)
        return obs, scaled, terminated, truncated, info


class _Gymnasium2GymContinuous:
    """Adapt a gymnasium env with Box obs + Box action to classic-gym API.

    Returns observations as plain ndarray, step returns (obs, rew, done, info),
    reset returns obs only. Both obs and action spaces become `gym.spaces.Box`.

    Proprioception is surfaced via ``last_proprio`` (float32 ndarray) which is
    updated on every reset/step call, mirroring ``_StripObsToImage.last_proprio``.
    """

    def __init__(self, env: gymnasium.Env):
        # We don't call gym.Wrapper.__init__ with env because env is a gymnasium
        # env; we just store it and reimplement the surface we need.
        self.env = env

        # --- Observation space: expect Box ---
        gobs = env.observation_space
        assert isinstance(gobs, gymnasium.spaces.Box), (
            f"Expected gymnasium Box obs, got {type(gobs)}"
        )
        self.observation_space = gym.spaces.Box(
            low=gobs.low, high=gobs.high, shape=gobs.shape, dtype=gobs.dtype
        )

        # --- Action space: continuous Box ---
        gact = env.action_space
        assert isinstance(gact, gymnasium.spaces.Box), (
            f"Expected gymnasium Box action, got {type(gact)}"
        )
        self.action_space = gym.spaces.Box(
            low=gact.low, high=gact.high, shape=gact.shape, dtype=gact.dtype
        )

        # Metadata IRIS looks at
        self.metadata = getattr(env, "metadata", {})
        self.spec = None
        self.unwrapped = env.unwrapped

        # Expose proprioception from the inner _StripObsToImage wrapper.
        self.proprio_dim = getattr(env, "proprio_dim", 0)

    @property
    def last_proprio(self) -> np.ndarray:
        return getattr(self.env, "last_proprio", np.zeros(self.proprio_dim, dtype=np.float32))

    def reset(self, **kwargs):
        obs, _ = self.env.reset(**kwargs)
        return np.asarray(obs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(
            np.asarray(action, dtype=np.float32)
        )
        done = bool(terminated or truncated)
        return np.asarray(obs), float(reward), done, info

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()


def make_metaworld(
    id: str,
    size: int = 128,
    camera_names: Optional[List[str]] = None,
    max_episode_steps: int = 500,
):
    """Build a classic-gym Metaworld env for IRIS.

    Args:
        id: Metaworld task id (e.g. 'drawer-open-v3').
        size: square image side length (both H and W).
        camera_names: list of Mujoco camera names; obs channels = 3 * len.
        max_episode_steps: episode horizon applied via gymnasium TimeLimit.

    Returns:
        classic-gym env with uint8 (H,W,3N) obs and continuous Box action.
    """
    if camera_names is None:
        camera_names = ["topview", "front", "gripperPOV"]

    env = gymnasium.make(
        "Meta-World/MT1",
        env_name=id,
        render_mode="rgb_array",
        max_episode_steps=max_episode_steps,
    )
    env = ProprioMultiImageObsWrapper(
        env,
        image_height=size,
        image_width=size,
        camera_names=camera_names,
    )
    # Mirror dreamerv3's RewardTuningWrapperV2: remap raw Metaworld reward from
    # [-1, 1] to [-1, 0] so the agent can never earn positive reward by stalling.
    env = _RewardTuningWrapperV2(env)
    env = _StripObsToImage(env)
    env = _Gymnasium2GymContinuous(env)
    return env
