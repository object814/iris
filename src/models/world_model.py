from dataclasses import dataclass
from typing import Any, Optional, Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import Batch
from .kv_caching import KeysValues
from .slicer import Head
from .tokenizer import Tokenizer
from .transformer import Transformer, TransformerConfig
from utils import init_weights, LossWithIntermediateLosses


@dataclass
class WorldModelOutput:
    output_sequence: torch.FloatTensor
    logits_observations: torch.FloatTensor
    # For continuous actions the reward head is a regression (scalar mean),
    # not a 3-class categorical like stock IRIS.
    pred_rewards: torch.FloatTensor
    logits_ends: torch.FloatTensor
    pred_proprio: Optional[torch.FloatTensor] = None  # (B, L, proprio_dim)


class WorldModel(nn.Module):
    """World model adapted for continuous-action environments.

    Key changes vs. the original discrete-action IRIS world model:

    1. Actions are embedded via a `nn.Linear(act_dim, embed_dim)` projection
       instead of an `nn.Embedding` lookup. The world model does not predict
       actions, so we do not need an action vocabulary at all. (Suggested by
       the IRIS authors for continuous control.)

    2. `forward` consumes pre-built input embeddings `(B, T, E)` instead of
       integer tokens. Callers build the mixed obs-token / action-embedding
       sequence themselves via `embed_obs_tokens` / `embed_actions`.

    3. The reward head is a scalar regression (MSE) rather than a 3-class
       categorical over `sign(r)`. Metaworld's dense rewards are non-negative,
       which collapses the sign-bucket head to a trivial constant predictor.
    """

    def __init__(self, obs_vocab_size: int, act_dim: int, config: TransformerConfig, proprio_dim: int = 0) -> None:
        super().__init__()
        self.obs_vocab_size = obs_vocab_size
        self.act_dim = act_dim
        self.proprio_dim = proprio_dim
        self.config = config
        self.transformer = Transformer(config)

        # Per-block layout: [K obs tokens, 1 action token].
        # Positional patterns used by the Head slicers below.
        all_but_last_obs_tokens_pattern = torch.ones(config.tokens_per_block)
        all_but_last_obs_tokens_pattern[-2] = 0
        act_tokens_pattern = torch.zeros(self.config.tokens_per_block)
        act_tokens_pattern[-1] = 1

        self.pos_emb = nn.Embedding(config.max_tokens, config.embed_dim)

        # --- Input embedders ---
        # Obs tokens: integer codebook indices -> embed_dim
        self.obs_embedding = nn.Embedding(obs_vocab_size, config.embed_dim)
        # Actions: continuous vector -> embed_dim (linear projection)
        self.action_projection = nn.Linear(act_dim, config.embed_dim)

        # --- Heads ---
        # Next-obs-token head: read at every non-terminal obs position.
        self.head_observations = Head(
            max_blocks=config.max_blocks,
            block_mask=all_but_last_obs_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, obs_vocab_size),
            ),
        )

        # Reward head: scalar regression read at every action position.
        self.head_rewards = Head(
            max_blocks=config.max_blocks,
            block_mask=act_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, 1),
            ),
        )

        # Episode-end head: binary (keep as 2-way categorical).
        self.head_ends = Head(
            max_blocks=config.max_blocks,
            block_mask=act_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, 2),
            ),
        )

        # Proprioception prediction head: predicts next proprio at action positions.
        if proprio_dim > 0:
            self.head_proprio = Head(
                max_blocks=config.max_blocks,
                block_mask=act_tokens_pattern,
                head_module=nn.Sequential(
                    nn.Linear(config.embed_dim, config.embed_dim),
                    nn.ReLU(),
                    nn.Linear(config.embed_dim, proprio_dim),
                ),
            )

        self.apply(init_weights)

    def __repr__(self) -> str:
        return "world_model"

    # ---- Embedding helpers (used by compute_loss and WorldModelEnv) --------

    def embed_obs_tokens(self, obs_tokens: torch.LongTensor) -> torch.FloatTensor:
        """(B, T) int -> (B, T, E)."""
        return self.obs_embedding(obs_tokens)

    def embed_actions(self, actions: torch.FloatTensor) -> torch.FloatTensor:
        """(B, T, act_dim) float -> (B, T, E)."""
        return self.action_projection(actions)

    # ---- Forward over pre-built input embeddings ---------------------------

    def forward(
        self,
        input_embeds: torch.FloatTensor,
        past_keys_values: Optional[KeysValues] = None,
    ) -> WorldModelOutput:
        assert input_embeds.ndim == 3, f"expected (B,T,E), got {tuple(input_embeds.shape)}"
        num_steps = input_embeds.size(1)
        assert num_steps <= self.config.max_tokens
        prev_steps = 0 if past_keys_values is None else past_keys_values.size

        sequences = input_embeds + self.pos_emb(
            prev_steps + torch.arange(num_steps, device=input_embeds.device)
        )

        x = self.transformer(sequences, past_keys_values)

        logits_observations = self.head_observations(x, num_steps=num_steps, prev_steps=prev_steps)
        pred_rewards = self.head_rewards(x, num_steps=num_steps, prev_steps=prev_steps)
        logits_ends = self.head_ends(x, num_steps=num_steps, prev_steps=prev_steps)
        pred_proprio = self.head_proprio(x, num_steps=num_steps, prev_steps=prev_steps) if self.proprio_dim > 0 else None

        return WorldModelOutput(x, logits_observations, pred_rewards, logits_ends, pred_proprio)

    # ---- Training loss -----------------------------------------------------

    def compute_loss(self, batch: Batch, tokenizer: Tokenizer, **kwargs: Any) -> LossWithIntermediateLosses:
        with torch.no_grad():
            obs_tokens = tokenizer.encode(batch["observations"], should_preprocess=True).tokens  # (B, L, K)

        B, L, K = obs_tokens.shape
        actions = batch["actions"]
        assert actions.dtype.is_floating_point, (
            f"Expected continuous (float) actions, got dtype {actions.dtype}"
        )
        assert actions.ndim == 3 and actions.shape[:2] == (B, L) and actions.shape[-1] == self.act_dim, (
            f"actions shape {tuple(actions.shape)} incompatible with (B,L,act_dim)=({B},{L},{self.act_dim})"
        )

        # Build the (B, L*(K+1), E) input sequence: K obs embeds + 1 action embed per block.
        obs_embeds = self.embed_obs_tokens(obs_tokens)                 # (B, L, K, E)
        act_embeds = self.embed_actions(actions).unsqueeze(2)          # (B, L, 1, E)
        block_embeds = torch.cat([obs_embeds, act_embeds], dim=2)      # (B, L, K+1, E)
        input_embeds = rearrange(block_embeds, "b l k e -> b (l k) e")

        outputs = self(input_embeds)

        labels_observations, labels_ends = self._compute_labels(
            obs_tokens, batch["ends"], batch["mask_padding"]
        )

        # --- Next obs token classification (unchanged) ---
        logits_observations = rearrange(outputs.logits_observations[:, :-1], "b t o -> (b t) o")
        loss_obs = F.cross_entropy(logits_observations, labels_observations)

        # --- Reward regression (MSE on masked positions) ---
        pred_rewards = outputs.pred_rewards.squeeze(-1)                # (B, L)
        reward_mask = batch["mask_padding"].float()                    # (B, L)
        reward_sq_err = (pred_rewards - batch["rewards"]) ** 2
        loss_rewards = (reward_sq_err * reward_mask).sum() / reward_mask.sum().clamp_min(1.0)

        # --- Episode-end classification (unchanged shape: 2-way) ---
        loss_ends = F.cross_entropy(
            rearrange(outputs.logits_ends, "b t e -> (b t) e"), labels_ends
        )

        # --- Proprio regression (MSE on masked positions) ---
        losses = dict(loss_obs=loss_obs, loss_rewards=loss_rewards, loss_ends=loss_ends)
        if self.proprio_dim > 0 and "proprioceptions" in batch:
            pred_proprio = outputs.pred_proprio                          # (B, L, proprio_dim)
            target_proprio = batch["proprioceptions"]                    # (B, L, proprio_dim)
            proprio_mask = batch["mask_padding"].float().unsqueeze(-1)   # (B, L, 1)
            proprio_sq_err = (pred_proprio - target_proprio) ** 2       # (B, L, D)
            loss_proprio = (proprio_sq_err * proprio_mask).sum() / (proprio_mask.sum() * self.proprio_dim).clamp_min(1.0)
            losses["loss_proprio"] = loss_proprio

        return LossWithIntermediateLosses(**losses)

    def _compute_labels(
        self,
        obs_tokens: torch.Tensor,
        ends: torch.Tensor,
        mask_padding: torch.BoolTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert torch.all(ends.sum(dim=1) <= 1)  # at most one done per segment
        mask_fill = torch.logical_not(mask_padding)
        labels_observations = rearrange(
            obs_tokens.masked_fill(mask_fill.unsqueeze(-1).expand_as(obs_tokens), -100),
            "b t k -> b (t k)",
        )[:, 1:]
        labels_ends = ends.masked_fill(mask_fill, -100)
        return labels_observations.reshape(-1), labels_ends.reshape(-1)
