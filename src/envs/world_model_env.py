import random
from typing import List, Optional, Union

import gym
from einops import rearrange
import numpy as np
from PIL import Image
import torch
from torch.distributions.categorical import Categorical
import torchvision


class WorldModelEnv:
    """Imagined environment backed by the learned IRIS world model.

    Adapted for the continuous-action / regression-reward world model:
      - `step` accepts a float action tensor `(B, act_dim)` instead of an
        integer action token, and internally projects it to the transformer
        embedding via `world_model.embed_actions`.
      - Sampled observation tokens are re-embedded via
        `world_model.embed_obs_tokens` before being fed back to the transformer.
      - Rewards are read from the regression head directly (no Categorical).
      - When the world model has a proprio head, `step` also returns predicted
        proprioception.
    """

    def __init__(self, tokenizer: torch.nn.Module, world_model: torch.nn.Module, device: Union[str, torch.device], env: Optional[gym.Env] = None) -> None:

        self.device = torch.device(device)
        self.world_model = world_model.to(self.device).eval()
        self.tokenizer = tokenizer.to(self.device).eval()

        self.keys_values_wm, self.obs_tokens, self._num_observations_tokens = None, None, None
        self.last_proprio = None  # (B, proprio_dim) — set on reset/step

        self.env = env

    @property
    def num_observations_tokens(self) -> int:
        return self._num_observations_tokens

    @torch.no_grad()
    def reset(self) -> torch.FloatTensor:
        assert self.env is not None
        obs = torchvision.transforms.functional.to_tensor(self.env.reset()).to(self.device).unsqueeze(0)  # (1, C, H, W) in [0., 1.]
        return self.reset_from_initial_observations(obs)

    @torch.no_grad()
    def reset_from_initial_observations(self, observations: torch.FloatTensor, initial_proprio: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:
        obs_tokens = self.tokenizer.encode(observations, should_preprocess=True).tokens    # (B, C, H, W) -> (B, K)
        _, num_observations_tokens = obs_tokens.shape
        if self.num_observations_tokens is None:
            self._num_observations_tokens = num_observations_tokens

        _ = self.refresh_keys_values_with_initial_obs_tokens(obs_tokens)
        self.obs_tokens = obs_tokens
        self.last_proprio = initial_proprio  # (B, D) or None

        return self.decode_obs_tokens()

    @torch.no_grad()
    def refresh_keys_values_with_initial_obs_tokens(self, obs_tokens: torch.LongTensor) -> torch.FloatTensor:
        n, num_observations_tokens = obs_tokens.shape
        assert num_observations_tokens == self.num_observations_tokens
        self.keys_values_wm = self.world_model.transformer.generate_empty_keys_values(n=n, max_tokens=self.world_model.config.max_tokens)
        input_embeds = self.world_model.embed_obs_tokens(obs_tokens)
        outputs_wm = self.world_model(input_embeds, past_keys_values=self.keys_values_wm)
        return outputs_wm.output_sequence  # (B, K, E)

    @torch.no_grad()
    def step(self, action: torch.Tensor, should_predict_next_obs: bool = True):
        """Step the imagined world model.

        Args:
            action: `(B, act_dim)` float tensor — continuous action to ingest.
            should_predict_next_obs: whether to also roll forward the obs tokens.

        Returns:
            (obs, reward, done, info) where obs is `(B, C, H, W)` float in [0,1]
            (or None when `should_predict_next_obs=False`), reward / done are
            float/bool ndarrays of shape `(B,)`.
        """
        assert self.keys_values_wm is not None and self.num_observations_tokens is not None

        num_passes = 1 + self.num_observations_tokens if should_predict_next_obs else 1

        output_sequence, obs_tokens = [], []

        if self.keys_values_wm.size + num_passes > self.world_model.config.max_tokens:
            _ = self.refresh_keys_values_with_initial_obs_tokens(self.obs_tokens)

        # First pass: feed the action embedding.
        if not isinstance(action, torch.Tensor):
            action = torch.as_tensor(action)
        action = action.to(self.device).float()
        if action.ndim == 1:
            action = action.unsqueeze(0)
        assert action.ndim == 2 and action.size(-1) == self.world_model.act_dim, (
            f"action shape {tuple(action.shape)} incompatible with act_dim={self.world_model.act_dim}"
        )
        current_embed = self.world_model.embed_actions(action.unsqueeze(1))  # (B, 1, E)

        reward = None
        done = None
        pred_proprio = None
        for k in range(num_passes):  # assumption that there is only one action token.
            outputs_wm = self.world_model(current_embed, past_keys_values=self.keys_values_wm)
            output_sequence.append(outputs_wm.output_sequence)

            if k == 0:
                reward = outputs_wm.pred_rewards.squeeze(-1).squeeze(-1)  # (B,)
                done = Categorical(logits=outputs_wm.logits_ends).sample().bool().reshape(-1)  # (B,)
                if outputs_wm.pred_proprio is not None:
                    pred_proprio = outputs_wm.pred_proprio.squeeze(1)  # (B, proprio_dim)

            if k < self.num_observations_tokens:
                obs_tok = Categorical(logits=outputs_wm.logits_observations).sample()  # (B, 1)
                obs_tokens.append(obs_tok)
                current_embed = self.world_model.embed_obs_tokens(obs_tok)             # (B, 1, E)

        output_sequence = torch.cat(output_sequence, dim=1)   # (B, 1 + K, E)
        self.obs_tokens = torch.cat(obs_tokens, dim=1) if obs_tokens else self.obs_tokens  # (B, K)

        if pred_proprio is not None:
            self.last_proprio = pred_proprio

        obs = self.decode_obs_tokens() if should_predict_next_obs else None
        reward_out = reward.detach().cpu().numpy().reshape(-1).astype(np.float32)
        done_out = done.detach().cpu().numpy().reshape(-1).astype(bool)
        return obs, reward_out, done_out, None

    @torch.no_grad()
    def render_batch(self) -> List[Image.Image]:
        frames = self.decode_obs_tokens().detach().cpu()
        frames = rearrange(frames, 'b c h w -> b h w c').mul(255).numpy().astype(np.uint8)
        return [Image.fromarray(frame) for frame in frames]

    @torch.no_grad()
    def decode_obs_tokens(self) -> List[Image.Image]:
        embedded_tokens = self.tokenizer.embedding(self.obs_tokens)     # (B, K, E)
        z = rearrange(embedded_tokens, 'b (h w) e -> b e h w', h=int(np.sqrt(self.num_observations_tokens)))
        rec = self.tokenizer.decode(z, should_postprocess=True)         # (B, C, H, W)
        return torch.clamp(rec, 0, 1)

    @torch.no_grad()
    def render(self):
        assert self.obs_tokens.shape == (1, self.num_observations_tokens)
        return self.render_batch()[0]
