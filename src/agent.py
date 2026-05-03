from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Normal

from models.actor_critic import ActorCritic
from models.tokenizer import Tokenizer
from models.world_model import WorldModel
from utils import extract_state_dict


class Agent(nn.Module):
    def __init__(self, tokenizer: Tokenizer, world_model: WorldModel, actor_critic: ActorCritic):
        super().__init__()
        self.tokenizer = tokenizer
        self.world_model = world_model
        self.actor_critic = actor_critic

    @property
    def device(self):
        return self.actor_critic.conv1.weight.device

    def load(self, path_to_checkpoint: Path, device: torch.device, load_tokenizer: bool = True, load_world_model: bool = True, load_actor_critic: bool = True) -> None:
        agent_state_dict = torch.load(path_to_checkpoint, map_location=device)
        if load_tokenizer:
            self.tokenizer.load_state_dict(extract_state_dict(agent_state_dict, 'tokenizer'))
        if load_world_model:
            self.world_model.load_state_dict(extract_state_dict(agent_state_dict, 'world_model'))
        if load_actor_critic:
            self.actor_critic.load_state_dict(extract_state_dict(agent_state_dict, 'actor_critic'))

    def act(self, obs: torch.FloatTensor, should_sample: bool = True, temperature: float = 1.0, proprio: torch.FloatTensor = None) -> torch.FloatTensor:
        """Produce a continuous action in [-1, 1].

        Uses the dreamer-style `Normal(tanh(raw_mean), std)` policy. Sampled
        actions are clipped to [-1, 1] at the env boundary. `should_sample=False`
        returns the mean directly (deterministic greedy mode). `temperature`
        multiplies the learned std (>1 = more exploration, <1 = more greedy).
        """
        input_ac = obs if self.actor_critic.use_original_obs else torch.clamp(
            self.tokenizer.encode_decode(obs, should_preprocess=True, should_postprocess=True), 0, 1,
        )
        outputs = self.actor_critic(input_ac, proprio=proprio)
        mean = outputs.actor_mean[:, -1]  # (B, act_dim), already tanh-squashed
        std = outputs.actor_std[:, -1]    # (B, act_dim), already in [min_std, max_std]
        if should_sample:
            action = Normal(mean, std * float(temperature)).sample()
        else:
            action = mean
        return action.clamp(-1.0, 1.0)
