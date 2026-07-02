# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from longformer import Longformer
import utils


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, c, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(
            -1.0 + eps,
            1.0 - eps,
            h + 2 * self.pad,
            device=x.device,
            dtype=x.dtype,
        )[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(
            0,
            2 * self.pad + 1,
            size=(n, 1, 1, 2),
            device=x.device,
            dtype=x.dtype,
        )
        shift *= 2.0 / (h + 2 * self.pad)

        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()

        assert len(obs_shape) == 3
        self.repr_dim = 32 * 35 * 35

        self.convnet = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
        )

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        h = self.convnet(obs)
        h = h.view(h.shape[0], -1)
        return h


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )

        self.policy = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_shape[0]),
        )

        self.apply(utils.weight_init)

    def forward(self, obs, std):
        h = self.trunk(obs)
        mu = torch.tanh(self.policy(h))
        std = torch.ones_like(mu) * std
        return utils.TruncatedNormal(mu, std)


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )

        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        self.apply(utils.weight_init)

    def forward(self, obs, action):
        h = self.trunk(obs)
        h_action = torch.cat([h, action], dim=-1)
        q1 = self.Q1(h_action)
        q2 = self.Q2(h_action)
        return q1, q2


class RCAgent:
    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        lr,
        feature_dim,
        hidden_dim,
        critic_target_tau,
        num_expl_steps,
        update_every_steps,
        stddev_schedule,
        stddev_clip,
        use_tb,
        temporal_type="longformer",
        temporal_args=None,
        value_pred_lr=1e-4,
        frames=64,
        lambda_reg=1.0,
        lambda_cls=1.0,
        lambda_key=1.0,
        key_temperature=1.0,
        key_sample_ratio=0.25,
        aux_update_after_steps=4000,
        aux_update_every_steps=1,
    ):
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip

        self.frames = int(frames)
        self.num_classes = 2000
        self.lambda_reg = float(lambda_reg)
        self.lambda_cls = float(lambda_cls)
        self.lambda_key = float(lambda_key)
        self.key_temperature = float(key_temperature)
        self.key_sample_ratio = float(key_sample_ratio)
        self.aux_update_after_steps = int(aux_update_after_steps)
        self.aux_update_every_steps = max(int(aux_update_every_steps), 1)
        self.spatial2temporal = Rearrange("(b f) d -> b f d", f=self.frames)

        if temporal_args is None:
            temporal_args = {
                "dim": feature_dim * 2,
                "depth": 3,
                "heads": 1,
                "dim_head": 64,
                "mlp_dim": 256,
                "attention_window": 32,
                "attention_mode": "sliding_chunks",
                "dropout": 0.1,
                "emb_dropout": 0.1,
                "pool": "cls",
            }
        temporal_args = Namespace(**temporal_args)

        if temporal_type != "longformer":
            raise ValueError("RC currently implements temporal_type='longformer'.")

        self.temporal_transformer = Longformer(
            seq_len=self.frames,
            dim=temporal_args.dim,
            depth=temporal_args.depth,
            heads=temporal_args.heads,
            dim_head=temporal_args.dim_head,
            mlp_dim=temporal_args.mlp_dim,
            attention_window=temporal_args.attention_window,
            attention_mode=temporal_args.attention_mode,
            dropout=temporal_args.dropout,
            emb_dropout=temporal_args.emb_dropout,
            pool=temporal_args.pool,
        ).to(device)

        self.encoder = Encoder(obs_shape).to(device)
        self.actor = Actor(
            self.encoder.repr_dim,
            action_shape,
            feature_dim,
            hidden_dim,
        ).to(device)
        self.critic = Critic(
            self.encoder.repr_dim,
            action_shape,
            feature_dim,
            hidden_dim,
        ).to(device)
        self.critic_target = Critic(
            self.encoder.repr_dim,
            action_shape,
            feature_dim,
            hidden_dim,
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.proj_s = nn.Sequential(
            nn.Linear(self.encoder.repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        ).to(device)
        self.action_emb = nn.Linear(action_shape[0], feature_dim).to(device)
        self.mlphead_cls = nn.Sequential(
            nn.LayerNorm(temporal_args.dim),
            nn.Linear(temporal_args.dim, self.num_classes),
        ).to(device)
        self.mlphead_pre = nn.Sequential(
            nn.LayerNorm(temporal_args.dim),
            nn.Linear(temporal_args.dim, 1),
        ).to(device)
        self.mlphead_token = nn.Sequential(
            nn.LayerNorm(temporal_args.dim),
            nn.Linear(temporal_args.dim, 1),
        ).to(device)

        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.longformer_optimizer = torch.optim.Adam(
            list(self.temporal_transformer.parameters())
            + list(self.mlphead_pre.parameters())
            + list(self.mlphead_cls.parameters())
            + list(self.mlphead_token.parameters())
            + list(self.action_emb.parameters())
            + list(self.proj_s.parameters()),
            lr=value_pred_lr,
            weight_decay=1e-4,
        )

        self.value_loss_cls = nn.CrossEntropyLoss()
        self.value_loss_pre = nn.MSELoss()
        self.aug = RandomShiftsAug(pad=4)

        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)
        self.critic_target.train(training)
        self.temporal_transformer.train(training)
        self.proj_s.train(training)
        self.action_emb.train(training)
        self.mlphead_cls.train(training)
        self.mlphead_pre.train(training)
        self.mlphead_token.train(training)

    def act(self, obs, step, eval_mode):
        obs = torch.as_tensor(obs, device=self.device)
        obs = self.encoder(obs.unsqueeze(0))
        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(obs, stddev)
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
            if step < self.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.cpu().numpy()[0]

    def update_critic(self, obs, action, reward, discount, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            dist = self.actor(next_obs, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            target_V = torch.min(target_Q1, target_Q2)
            target_Q = reward + discount * target_V

        Q1, Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()

        if self.use_tb:
            metrics["critic_target_q"] = target_Q.mean().item()
            metrics["critic_q1"] = Q1.mean().item()
            metrics["critic_q2"] = Q2.mean().item()
            metrics["critic_loss"] = critic_loss.item()
        return metrics

    def update_actor(self, obs, step):
        metrics = dict()

        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(obs, stddev)
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        Q1, Q2 = self.critic(obs, action)
        actor_loss = -torch.min(Q1, Q2).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        if self.use_tb:
            metrics["actor_loss"] = actor_loss.item()
            metrics["actor_logprob"] = log_prob.mean().item()
            metrics["actor_ent"] = dist.entropy().sum(dim=-1).mean().item()
        return metrics

    def update_rc(
        self,
        obs,
        action,
        episode_values,
        next_obs,
        reward,
        discount,
        step,
    ):
        metrics = dict()
        episode_values = episode_values.float()
        action = action.float()
        reward = reward.float()
        discount = discount.float()
        obs = self.aug(obs.float())
        next_obs = self.aug(next_obs.float())

        x_enc = self.proj_s(self.encoder(obs))
        a_vis = self.action_emb(action)
        token_features = self.spatial2temporal(torch.cat([x_enc, a_vis], dim=1))
        x_cls, all_attentions = self.temporal_transformer(token_features)

        cls_attentions = all_attentions[:, :, 0, :]
        key_targets = self._attention_to_key_targets(cls_attentions, token_features.shape[1])

        pred_return = self.mlphead_pre(x_cls).squeeze(-1)
        episode_values_normalized = episode_values / 1000.0
        loss_pre = self.value_loss_pre(pred_return, episode_values_normalized)

        if self.lambda_cls > 0:
            class_labels = (episode_values * 2).clamp(0, self.num_classes - 1).long()
            cls_logits = self.mlphead_cls(x_cls)
            loss_cls = self.value_loss_cls(cls_logits, class_labels)
        else:
            loss_cls = torch.zeros((), device=obs.device)

        key_scores = self.mlphead_token(token_features).squeeze(-1)
        loss_key = F.mse_loss(torch.softmax(key_scores, dim=1), key_targets.detach())
        rc_loss = (
            self.lambda_reg * loss_pre
            + self.lambda_cls * loss_cls
            + self.lambda_key * loss_key
        )

        self.encoder_opt.zero_grad(set_to_none=True)
        self.longformer_optimizer.zero_grad(set_to_none=True)
        rc_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.temporal_transformer.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.mlphead_cls.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.mlphead_pre.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.mlphead_token.parameters(), max_norm=1.0)
        self.encoder_opt.step()
        self.longformer_optimizer.step()

        metrics.update(
            self._update_key_prioritized_critic(
                obs,
                reward,
                action,
                next_obs,
                discount,
                key_scores.detach(),
                step,
            )
        )

        if self.use_tb:
            metrics["rc_loss"] = rc_loss.item()
            metrics["rc_reg_loss"] = loss_pre.item()
            metrics["rc_cls_loss"] = loss_cls.item()
            metrics["key_loss"] = loss_key.item()
            metrics["key_score_mean"] = key_scores.detach().mean().item()
        return metrics

    def _update_key_prioritized_critic(
        self,
        obs,
        reward,
        action,
        next_obs,
        discount,
        key_scores,
        step,
    ):
        important_obs, important_reward, important_actions, important_discounts, important_next_obs = (
            self._sample_key_prioritized_transitions(
                obs,
                reward,
                action,
                next_obs,
                discount,
                key_scores,
            )
        )

        xi_enc = self.encoder(important_obs)
        with torch.no_grad():
            xin_enc = self.encoder(important_next_obs)
            stddev = utils.schedule(self.stddev_schedule, step)
            dist = self.actor(xin_enc, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(xin_enc, next_action)
            target_V = torch.min(target_Q1, target_Q2)
            target_Q = important_reward + important_discounts * target_V

        Q1, Q2 = self.critic(xi_enc, important_actions)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()

        if self.use_tb:
            return {"key_critic_loss": critic_loss.item()}
        return {}

    def _attention_to_key_targets(self, cls_attentions, seq_len):
        token_scores = cls_attentions[:, :, -seq_len:].mean(dim=1)
        token_scores = token_scores.clamp_min(0)
        denom = token_scores.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return token_scores / denom

    def _sample_key_prioritized_transitions(self, obs, reward, action, next_obs, discount, key_scores):
        batch_size, seq_len = key_scores.shape
        flat_scores = key_scores.reshape(-1)
        total = flat_scores.numel()
        num_samples = max(1, min(total, int(total * self.key_sample_ratio)))

        temperature = max(float(self.key_temperature), 1e-6)
        probs = torch.softmax(flat_scores / temperature, dim=0)
        if torch.isnan(probs).any() or probs.sum() <= 0:
            probs = torch.full_like(probs, 1.0 / total)

        indices = torch.multinomial(probs, num_samples=num_samples, replacement=False)
        obs_reshaped = obs.view(batch_size, seq_len, *obs.shape[1:])
        action_reshaped = action.view(batch_size, seq_len, -1)
        reward_reshaped = reward.view(batch_size, seq_len, -1)
        discount_reshaped = discount.view(batch_size, seq_len, -1)
        next_obs_reshaped = next_obs.view(batch_size, seq_len, *next_obs.shape[1:])

        batch_indices = indices // seq_len
        frame_indices = indices % seq_len
        return (
            obs_reshaped[batch_indices, frame_indices],
            reward_reshaped[batch_indices, frame_indices],
            action_reshaped[batch_indices, frame_indices],
            discount_reshaped[batch_indices, frame_indices],
            next_obs_reshaped[batch_indices, frame_indices],
        )

    def update(self, replay_iter, aux_replay_iter, step):
        metrics = dict()
        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = utils.to_torch(batch, self.device)
        action = action.float()
        reward = reward.float()
        discount = discount.float()

        obs = self.aug(obs.float())
        next_obs = self.aug(next_obs.float())
        obs = self.encoder(obs)
        with torch.no_grad():
            next_obs = self.encoder(next_obs)

        if self.use_tb:
            metrics["batch_reward"] = reward.mean().item()

        metrics.update(self.update_critic(obs, action, reward, discount, next_obs, step))
        metrics.update(self.update_actor(obs.detach(), step))
        utils.soft_update_params(self.critic, self.critic_target, self.critic_target_tau)

        do_aux_update = (
            step > self.aux_update_after_steps
            and step % self.aux_update_every_steps == 0
        )
        if do_aux_update:
            aux_batch = next(aux_replay_iter)
            aux_obs, aux_action, aux_episode_rewards, _, aux_next_obs, aux_rewards, aux_discounts = (
                utils.to_torch(aux_batch, self.device)
            )
            metrics.update(
                self.update_rc(
                    aux_obs,
                    aux_action,
                    aux_episode_rewards,
                    aux_next_obs,
                    aux_rewards,
                    aux_discounts,
                    step,
                )
            )

        return metrics
