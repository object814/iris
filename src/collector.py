import random
import sys
from typing import List, Optional, Union

from einops import rearrange
import numpy as np
import torch
from tqdm import tqdm
import wandb

from agent import Agent
from dataset import EpisodesDataset
from envs import SingleProcessEnv, MultiProcessEnv
from episode import Episode
from utils import EpisodeDirManager


class UniformContinuousHeuristic:
    """Epsilon-exploration policy: sample uniformly from [-1, 1]^act_dim."""

    def __init__(self, act_dim: int):
        self.act_dim = int(act_dim)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        batch = obs.size(0)
        return torch.empty(batch, self.act_dim, device=obs.device).uniform_(-1.0, 1.0)


class Collector:
    def __init__(self, env: Union[SingleProcessEnv, MultiProcessEnv], dataset: EpisodesDataset, episode_dir_manager: EpisodeDirManager) -> None:
        self.env = env
        self.dataset = dataset
        self.episode_dir_manager = episode_dir_manager
        self.obs = self.env.reset()
        self.episode_ids = [None] * self.env.num_envs
        self.heuristic = UniformContinuousHeuristic(self.env.act_dim)
        self.proprio_dim = getattr(self.env, "proprio_dim", 0)

    @torch.no_grad()
    def collect(self, agent: Agent, epoch: int, epsilon: float, should_sample: bool, temperature: float, burn_in: int, *, num_steps: Optional[int] = None, num_episodes: Optional[int] = None):
        assert self.env.act_dim == agent.world_model.act_dim
        assert 0 <= epsilon <= 1

        assert (num_steps is None) != (num_episodes is None)
        should_stop = lambda steps, episodes: steps >= num_steps if num_steps is not None else episodes >= num_episodes

        to_log = []
        steps, episodes = 0, 0
        returns = []
        observations, actions, rewards, dones = [], [], [], []
        proprioceptions = [] if self.proprio_dim > 0 else None

        burnin_obs_rec, mask_padding, burnin_proprio = None, None, None
        if set(self.episode_ids) != {None} and burn_in > 0:
            current_episodes = [self.dataset.get_episode(episode_id) for episode_id in self.episode_ids]
            segmented_episodes = [episode.segment(start=len(episode) - burn_in, stop=len(episode), should_pad=True) for episode in current_episodes]
            mask_padding = torch.stack([episode.mask_padding for episode in segmented_episodes], dim=0).to(agent.device)
            burnin_obs = torch.stack([episode.observations for episode in segmented_episodes], dim=0).float().div(255).to(agent.device)
            burnin_obs_rec = torch.clamp(agent.tokenizer.encode_decode(burnin_obs, should_preprocess=True, should_postprocess=True), 0, 1)
            if self.proprio_dim > 0 and segmented_episodes[0].proprioceptions is not None:
                burnin_proprio = torch.stack([ep.proprioceptions for ep in segmented_episodes], dim=0).to(agent.device)

        agent.actor_critic.reset(n=self.env.num_envs, burnin_observations=burnin_obs_rec, mask_padding=mask_padding, burnin_proprio=burnin_proprio)
        pbar = tqdm(total=num_steps if num_steps is not None else num_episodes, desc=f'Experience collection ({self.dataset.name})', file=sys.stdout)

        while not should_stop(steps, episodes):

            observations.append(self.obs)
            if self.proprio_dim > 0:
                proprioceptions.append(self.env.last_proprio)  # (N, proprio_dim)
            obs = rearrange(torch.FloatTensor(self.obs).div(255), 'n h w c -> n c h w').to(agent.device)
            proprio_t = torch.FloatTensor(self.env.last_proprio).to(agent.device) if self.proprio_dim > 0 else None
            act = agent.act(obs, should_sample=should_sample, temperature=temperature, proprio=proprio_t).cpu().numpy()

            if random.random() < epsilon:
                act = self.heuristic.act(obs).cpu().numpy()

            self.obs, reward, done, _ = self.env.step(act)

            actions.append(act)
            rewards.append(reward)
            dones.append(done)

            new_steps = len(self.env.mask_new_dones)
            steps += new_steps
            pbar.update(new_steps if num_steps is not None else 0)

            # Warning: with EpisodicLifeEnv + MultiProcessEnv, reset is ignored if not a real done.
            # Thus, segments of experience following a life loss and preceding a general done are discarded.
            # Not a problem with a SingleProcessEnv.

            if self.env.should_reset():
                self.add_experience_to_dataset(observations, actions, rewards, dones, proprioceptions if self.proprio_dim > 0 else None)

                new_episodes = self.env.num_envs
                episodes += new_episodes
                pbar.update(new_episodes if num_episodes is not None else 0)

                for episode_id in self.episode_ids:
                    episode = self.dataset.get_episode(episode_id)
                    self.episode_dir_manager.save(episode, episode_id, epoch)
                    metrics_episode = {k: v for k, v in episode.compute_metrics().__dict__.items()}
                    metrics_episode['episode_num'] = episode_id
                    to_log.append({f'{self.dataset.name}/{k}': v for k, v in metrics_episode.items()})
                    returns.append(metrics_episode['episode_return'])

                self.obs = self.env.reset()
                self.episode_ids = [None] * self.env.num_envs
                agent.actor_critic.reset(n=self.env.num_envs)
                observations, actions, rewards, dones = [], [], [], []
                proprioceptions = [] if self.proprio_dim > 0 else None

        # Add incomplete episodes to dataset, and complete them later.
        if len(observations) > 0:
            self.add_experience_to_dataset(observations, actions, rewards, dones, proprioceptions if self.proprio_dim > 0 else None)

        agent.actor_critic.clear()

        metrics_collect = {
            '#episodes': len(self.dataset),
            '#steps': sum(map(len, self.dataset.episodes)),
        }
        if len(returns) > 0:
            metrics_collect['return'] = np.mean(returns)
        metrics_collect = {f'{self.dataset.name}/{k}': v for k, v in metrics_collect.items()}
        to_log.append(metrics_collect)

        return to_log

    def add_experience_to_dataset(self, observations: List[np.ndarray], actions: List[np.ndarray], rewards: List[np.ndarray], dones: List[np.ndarray], proprioceptions: List[np.ndarray] = None) -> None:
        assert len(observations) == len(actions) == len(rewards) == len(dones)
        arrays = [observations, actions, rewards, dones]
        if proprioceptions is not None and len(proprioceptions) > 0:
            arrays.append(proprioceptions)
        swapped = list(map(lambda arr: np.swapaxes(arr, 0, 1), arrays))  # (T, N, ...) -> (N, T, ...)
        for i in range(swapped[0].shape[0]):
            o, a, r, d = swapped[0][i], swapped[1][i], swapped[2][i], swapped[3][i]
            p = swapped[4][i] if len(swapped) > 4 else None
            episode = Episode(
                observations=torch.ByteTensor(o).permute(0, 3, 1, 2).contiguous(),  # channel-first
                actions=torch.FloatTensor(np.asarray(a, dtype=np.float32)),          # (T, act_dim) continuous
                rewards=torch.FloatTensor(r),
                ends=torch.LongTensor(d),
                mask_padding=torch.ones(d.shape[0], dtype=torch.bool),
                proprioceptions=torch.FloatTensor(np.asarray(p, dtype=np.float32)) if p is not None else None,
            )
            if self.episode_ids[i] is None:
                self.episode_ids[i] = self.dataset.add_episode(episode)
            else:
                self.dataset.update_episode(self.episode_ids[i], episode)
