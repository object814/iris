from dataclasses import dataclass
from typing import Any, Optional, Union
import sys

from einops import rearrange
import numpy as np
import torch
from torch.distributions import Normal
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dataset import Batch
from envs.world_model_env import WorldModelEnv
from models.tokenizer import Tokenizer
from models.world_model import WorldModel
from utils import compute_lambda_returns, LossWithIntermediateLosses


@dataclass
class ActorCriticOutput:
    # Gaussian policy parameters, already transformed: mean is tanh-squashed,
    # std is in [min_std, max_std]. Shapes: (B, 1, act_dim).
    actor_mean: torch.FloatTensor
    actor_std: torch.FloatTensor
    means_values: torch.FloatTensor


@dataclass
class ImagineOutput:
    observations: torch.ByteTensor
    actions: torch.FloatTensor           # continuous, in [-1, 1]
    action_log_probs: torch.FloatTensor  # log-prob of sampled actions under the policy
    values: torch.FloatTensor
    rewards: torch.FloatTensor
    ends: torch.BoolTensor
    entropies: torch.FloatTensor         # policy entropy per step


class ActorCritic(nn.Module):
    """Actor-critic with a dreamer-style continuous Gaussian policy.

    Parametrization matches dreamerv3's default `dist='normal'` actor:
        mean = tanh(raw_mean)
        std  = (max_std - min_std) * sigmoid(raw_std + 2.0) + min_std
    Samples are drawn directly from Normal(mean, std) (no tanh squash on the
    sample), then clipped to [-1, 1] at the environment boundary. Log-prob
    and entropy are the raw Normal values summed over action dims.

    The CNN trunk and LSTM are unchanged from the original IRIS actor-critic;
    only the final heads and the imagination loop differ. The CNN's input
    channel count and the LSTM's flattened dimension are derived from
    `in_channels` and `resolution` instead of being hardcoded to (3, 64, 64).
    """

    def __init__(
        self,
        act_dim: int,
        in_channels: int = 3,
        resolution: int = 64,
        min_std: float = 0.1,
        max_std: float = 1.0,
        use_original_obs: bool = False,
        proprio_dim: int = 0,
    ) -> None:
        super().__init__()
        self.use_original_obs = use_original_obs
        self.act_dim = int(act_dim)
        self.in_channels = int(in_channels)
        self.resolution = int(resolution)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.proprio_dim = int(proprio_dim)

        # 4 maxpool stages each halve H and W, ending at `resolution // 16`.
        assert self.resolution % 16 == 0, (
            f"resolution={self.resolution} must be divisible by 16 (four maxpool stages)"
        )
        final_spatial = self.resolution // 16
        flat_dim = final_spatial * final_spatial * 64

        self.conv1 = nn.Conv2d(self.in_channels, 32, 3, stride=1, padding=1)
        self.maxp1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.maxp2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.maxp3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(64, 64, 3, stride=1, padding=1)
        self.maxp4 = nn.MaxPool2d(2, 2)

        # When proprio is available, project it and concatenate with CNN features.
        lstm_input_dim = flat_dim
        if self.proprio_dim > 0:
            self.proprio_encoder = nn.Sequential(
                nn.Linear(self.proprio_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 128),
            )
            lstm_input_dim = flat_dim + 128

        self.lstm_dim = 512
        self.lstm = nn.LSTMCell(lstm_input_dim, self.lstm_dim)
        self.hx, self.cx = None, None

        self.critic_linear = nn.Linear(self.lstm_dim, 1)
        # Dreamer-style Gaussian policy: raw mean + raw std heads per action dim.
        # The raw outputs are transformed in forward() to get the final (mean, std).
        self.actor_mean_linear = nn.Linear(self.lstm_dim, self.act_dim)
        self.actor_std_linear = nn.Linear(self.lstm_dim, self.act_dim)

    def __repr__(self) -> str:
        return "actor_critic"

    def clear(self) -> None:
        self.hx, self.cx = None, None

    def reset(
        self,
        n: int,
        burnin_observations: Optional[torch.Tensor] = None,
        mask_padding: Optional[torch.Tensor] = None,
        burnin_proprio: Optional[torch.Tensor] = None,
    ) -> None:
        device = self.conv1.weight.device
        self.hx = torch.zeros(n, self.lstm_dim, device=device)
        self.cx = torch.zeros(n, self.lstm_dim, device=device)
        if burnin_observations is not None:
            assert (
                burnin_observations.ndim == 5
                and burnin_observations.size(0) == n
                and mask_padding is not None
                and burnin_observations.shape[:2] == mask_padding.shape
            )
            for i in range(burnin_observations.size(1)):
                if mask_padding[:, i].any():
                    p_i = burnin_proprio[:, i] if burnin_proprio is not None else None
                    with torch.no_grad():
                        self(burnin_observations[:, i], mask_padding[:, i], proprio=p_i)

    def prune(self, mask: np.ndarray) -> None:
        self.hx = self.hx[mask]
        self.cx = self.cx[mask]

    def forward(
        self,
        inputs: torch.FloatTensor,
        mask_padding: Optional[torch.BoolTensor] = None,
        proprio: Optional[torch.FloatTensor] = None,
    ) -> ActorCriticOutput:
        assert inputs.ndim == 4 and inputs.shape[1:] == (
            self.in_channels, self.resolution, self.resolution,
        ), f"actor_critic expected (B,{self.in_channels},{self.resolution},{self.resolution}), got {tuple(inputs.shape)}"
        assert 0 <= inputs.min() <= 1 and 0 <= inputs.max() <= 1
        assert mask_padding is None or (
            mask_padding.ndim == 1
            and mask_padding.size(0) == inputs.size(0)
            and mask_padding.any()
        )
        x = inputs[mask_padding] if mask_padding is not None else inputs

        x = x.mul(2).sub(1)
        x = F.relu(self.maxp1(self.conv1(x)))
        x = F.relu(self.maxp2(self.conv2(x)))
        x = F.relu(self.maxp3(self.conv3(x)))
        x = F.relu(self.maxp4(self.conv4(x)))
        x = torch.flatten(x, start_dim=1)

        # Fuse proprioception with CNN features before LSTM.
        if self.proprio_dim > 0 and proprio is not None:
            p = proprio[mask_padding] if mask_padding is not None else proprio
            p_feat = self.proprio_encoder(p)  # (B_masked, 128)
            x = torch.cat([x, p_feat], dim=-1)

        if mask_padding is None:
            self.hx, self.cx = self.lstm(x, (self.hx, self.cx))
        else:
            self.hx[mask_padding], self.cx[mask_padding] = self.lstm(
                x, (self.hx[mask_padding], self.cx[mask_padding])
            )

        raw_mean = self.actor_mean_linear(self.hx)
        raw_std = self.actor_std_linear(self.hx)
        # Dreamer-v3 parametrization (see dreamerv3/networks.py::dist('normal')):
        # mean squashed into [-1, 1] via tanh; std mapped into [min_std, max_std]
        # via shifted sigmoid. The +2.0 shift biases std toward the upper end of
        # the range early in training (more exploration).
        actor_mean = torch.tanh(raw_mean)
        actor_std = (self.max_std - self.min_std) * torch.sigmoid(raw_std + 2.0) + self.min_std

        actor_mean = rearrange(actor_mean, "b a -> b 1 a")
        actor_std = rearrange(actor_std, "b a -> b 1 a")
        means_values = rearrange(self.critic_linear(self.hx), "b 1 -> b 1 1")

        return ActorCriticOutput(actor_mean, actor_std, means_values)

    # ---- Dreamer-style Normal policy helpers ------------------------------

    @staticmethod
    def _sample_normal(mean: torch.Tensor, std: torch.Tensor):
        """Reparameterised sample from Normal(mean, std) (dreamer-style).

        Returns (action, log_prob_summed_over_dims, entropy_summed_over_dims).
        The sample is NOT tanh-squashed — just like dreamerv3's `dist='normal'`
        actor. Out-of-range components are clipped to [-1, 1] at the env
        boundary.
        """
        base = Normal(mean, std)
        action = base.rsample()
        log_prob = base.log_prob(action).sum(dim=-1)
        entropy = base.entropy().sum(dim=-1)
        return action, log_prob, entropy

    # ---- Losses + imagination ---------------------------------------------

    def compute_loss(
        self,
        batch: Batch,
        tokenizer: Tokenizer,
        world_model: WorldModel,
        imagine_horizon: int,
        gamma: float,
        lambda_: float,
        entropy_weight: float,
        **kwargs: Any,
    ) -> LossWithIntermediateLosses:
        assert not self.use_original_obs
        outputs = self.imagine(batch, tokenizer, world_model, horizon=imagine_horizon)

        with torch.no_grad():
            lambda_returns = compute_lambda_returns(
                rewards=outputs.rewards,
                values=outputs.values,
                ends=outputs.ends,
                gamma=gamma,
                lambda_=lambda_,
            )[:, :-1]

        values = outputs.values[:, :-1]

        log_probs = outputs.action_log_probs[:, :-1]
        entropies = outputs.entropies[:, :-1]
        advantages = (lambda_returns - values.detach())

        loss_actions = -(log_probs * advantages).mean()
        loss_entropy = -entropy_weight * entropies.mean()
        loss_values = F.mse_loss(values, lambda_returns)

        return LossWithIntermediateLosses(
            loss_actions=loss_actions,
            loss_values=loss_values,
            loss_entropy=loss_entropy,
        )

    def imagine(
        self,
        batch: Batch,
        tokenizer: Tokenizer,
        world_model: WorldModel,
        horizon: int,
        show_pbar: bool = False,
    ) -> ImagineOutput:
        assert not self.use_original_obs
        initial_observations = batch["observations"]
        mask_padding = batch["mask_padding"]
        initial_proprio = batch.get("proprioceptions")  # (B, L, D) or None
        assert initial_observations.ndim == 5 and initial_observations.shape[2:] == (
            self.in_channels, self.resolution, self.resolution,
        )
        assert mask_padding[:, -1].all()
        device = initial_observations.device
        wm_env = WorldModelEnv(tokenizer, world_model, device)

        all_actions = []
        all_action_log_probs = []
        all_entropies = []
        all_values = []
        all_rewards = []
        all_ends = []
        all_observations = []

        burnin_observations = (
            torch.clamp(
                tokenizer.encode_decode(
                    initial_observations[:, :-1], should_preprocess=True, should_postprocess=True
                ),
                0, 1,
            )
            if initial_observations.size(1) > 1
            else None
        )
        burnin_proprio = initial_proprio[:, :-1] if initial_proprio is not None and initial_observations.size(1) > 1 else None
        self.reset(
            n=initial_observations.size(0),
            burnin_observations=burnin_observations,
            mask_padding=mask_padding[:, :-1],
            burnin_proprio=burnin_proprio,
        )

        # Seed the imagination with the last real observation (and its proprio).
        init_proprio = initial_proprio[:, -1] if initial_proprio is not None else None
        obs = wm_env.reset_from_initial_observations(initial_observations[:, -1], initial_proprio=init_proprio)
        for k in tqdm(range(horizon), disable=not show_pbar, desc="Imagination", file=sys.stdout):

            all_observations.append(obs)

            # Pass the current predicted proprio to the actor-critic.
            cur_proprio = wm_env.last_proprio  # (B, D) or None
            outputs_ac = self(obs, proprio=cur_proprio)
            # Sample action from Normal(tanh_mean, std) — dreamer-style.
            action, log_prob, entropy = self._sample_normal(
                outputs_ac.actor_mean, outputs_ac.actor_std,
            )
            # action shape: (B, 1, act_dim). Squeeze time dim for world model
            # step, and clip to the env action bounds so the world model sees
            # actions in the same range it was trained on.
            action_step = action.squeeze(1).clamp(-1.0, 1.0)

            obs, reward, done, _ = wm_env.step(
                action_step, should_predict_next_obs=(k < horizon - 1)
            )

            all_actions.append(action)
            all_action_log_probs.append(log_prob)
            all_entropies.append(entropy)
            all_values.append(outputs_ac.means_values)
            all_rewards.append(torch.as_tensor(reward, device=device).reshape(-1, 1))
            all_ends.append(torch.as_tensor(done, device=device).reshape(-1, 1))

        self.clear()

        return ImagineOutput(
            observations=torch.stack(all_observations, dim=1).mul(255).byte(),  # (B, T, C, H, W)
            actions=torch.cat(all_actions, dim=1),                               # (B, T, act_dim)
            action_log_probs=torch.cat(all_action_log_probs, dim=1),             # (B, T)
            values=rearrange(torch.cat(all_values, dim=1), "b t 1 -> b t"),      # (B, T)
            rewards=torch.cat(all_rewards, dim=1).to(device),                    # (B, T)
            ends=torch.cat(all_ends, dim=1).to(device),                          # (B, T)
            entropies=torch.cat(all_entropies, dim=1),                           # (B, T)
        )
