'''Episode-level assistance for single- or multi-rank PHP training.

Set assist_prob before rollout. Existing episodes retain their draw.
'''
import torch

from phase_f_loss import FTakeoverMixin, STOP_FRAMES
from phase_reset_ab import LOW, RAW, SLOTS


class AdaptiveMixin(FTakeoverMixin):
    # Reuse F's [-15, 30) frame window but not its iteration schedule.
    _stage = 1

    def setup_takeover(self):
        if (self.storage.step or hasattr(self, '_f_stats') or self.config.distillation_warmup_steps
                or self.config.distill_loss_type != 'mse' or self.config.empirical_normalization
                or abs(self.env.dt - .02) > 1e-6 or STOP_FRAMES[self._stage] != 30):
            raise RuntimeError('Expected a fresh 50 Hz PHP student after restore')
        ends = self.windows.ends
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        if not torch.equal((self.windows.anchor - starts)[list(SLOTS)], ends.new_tensor(RAW)):
            raise RuntimeError('Expected the raw F reference clock')
        self.assist_prob = float(getattr(self, 'assist_prob', .8))
        seed = 371213 + 100003 * int(getattr(self, 'gpu_global_rank', 0)) + self.current_learning_iteration
        self._assist_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.storage.register('teacher_driven', (1,), dtype=torch.bool)
        self._f_active = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        self._f_blocked = torch.zeros_like(self._f_active)
        self._chosen = torch.zeros_like(self._f_active)
        self._fresh = torch.ones_like(self._f_active)
        self._f_stats = torch.zeros((2, 14), dtype=torch.long, device=self.device)
        self._f_demo = None
        return dict(treatment='adaptive', assist_prob=self.assist_prob, draw_seed=seed,
                    first_frame=-15, end_frame_exclusive=30, anchors='raw',
                    takeover_loss='valid_teacher_bc_only', dagger_loss_coef=self.config.dagger_loss_coef)

    def _takeover_mask(self, cmd, labels, stage):
        # PHP may replace a reference without ending the physical episode.
        fresh = self._fresh | cmd.motion_end_reset.flatten().bool()
        low = cmd.motion.motion_idxs.flatten()[cmd.time_steps.flatten()] == LOW
        draw = torch.rand(fresh.shape, device=self.device, generator=self._assist_rng)
        self._chosen = torch.where(fresh, low & (draw < self.assist_prob), self._chosen)
        self._f_active = self._f_active & ~fresh
        self._f_blocked = (self._f_blocked & ~fresh) | ~self._chosen
        self._f_stats[stage, 12:].add_(torch.stack(((fresh & low).sum(), (fresh & self._chosen).sum())))
        was_active = self._f_active
        driven = super()._takeover_mask(cmd, labels, stage)
        self._chosen = self._chosen & ~(was_active & ~driven)
        return driven

    def _after_control(self, dones, stage):
        self._fresh = dones.flatten().bool().clone()
        super()._after_control(dones, stage)

    def takeover_stats(self, clear=True):
        names = ('steps', 'low_steps', 'low_valid', 'window_steps', 'window_valid',
                 'teacher_steps', 'entries', 'handovers', 'lost_handovers', 'ended_on_teacher',
                 'student_presentations', 'teacher_presentations', 'low_episodes', 'selected_episodes')
        row = self._f_stats[self._stage]
        s = dict(zip(names, row.tolist()))
        epochs = self.config.num_learning_epochs
        if (s['teacher_steps'] > s['window_valid'] or s['selected_episodes'] > s['low_episodes']
                or s['teacher_presentations'] != s['teacher_steps'] * epochs
                or s['student_presentations'] != (s['steps'] - s['teacher_steps']) * epochs):
            raise RuntimeError(f'Invalid adaptive rollout partition: {s}')
        if clear:
            row.zero_()
        return dict(treatment='adaptive', assist_prob=float(self.assist_prob), **s)

    def _compute_returns_and_advantages(self, last_values, values, dones, rewards):
        if not self.is_multi_gpu:
            return super()._compute_returns_and_advantages(last_values, values, dones, rewards)
        # Every rank participates in global normalization, even with no demos.
        driven = self.storage['teacher_driven']
        trace = torch.zeros_like(last_values)
        returns = torch.empty_like(values)
        successor = last_values
        for t in reversed(range(len(values))):
            discount = self.config.gamma * (1.0 - dones[t].float())
            delta = rewards[t] + discount * successor - values[t]
            trace = torch.where(driven[t], 0., delta + discount * self.config.lam * trace)
            returns[t] = values[t] + trace
            successor = values[t]
        adv = torch.zeros_like(values)
        eligible = ~driven
        raw = (returns - values)[eligible]
        adv[eligible] = self._normalize_advantages_multi_gpu(raw)
        return returns, adv

    @torch.inference_mode()
    def _rollout_step(self, obs_dict):
        if not 0 <= self.assist_prob <= 1:
            raise RuntimeError('Invalid assistance probability')
        if self._warmup_active or self.storage.step:
            raise RuntimeError('Unexpected global teacher control or nonempty rollout')
        stage = self._stage
        cmd = self.unified_teacher.cmd.command
        for _ in range(self.config.num_steps_per_env):
            actor, privileged, critic, depth = self._extract_groups(obs_dict)
            actions = self.policy.act({'actor_obs': actor, 'depth_obs': depth})
            values = self.policy.evaluate({'critic_obs': critic})
            labels = self.policy.teacher_act(privileged)
            log_prob = self.policy.get_actions_log_prob(actions).unsqueeze(1)
            mean, std = self.policy.action_mean, self.policy.action_std
            gate = self._get_ppo_gate()
            driven = self._takeover_mask(cmd, labels, stage)
            # Phase diagnostics include both operators. As in PhpDistillationPPO,
            # only valid labels on student-driven rows inform the residual EMA.
            self.windows.add(cmd, mean, labels)
            residual = (mean - labels).square().mean(-1)
            cmd.observe_dagger_residual(residual, ~driven & labels.ne(0).any(-1))
            executed = torch.where(driven[:, None], labels, actions)
            next_obs, rewards, dones, infos = self.env.step({'actions': executed})
            for k, v in next_obs.items():
                if isinstance(v, torch.Tensor):
                    next_obs[k] = v.to(self.device)
                elif isinstance(v, dict):
                    next_obs[k] = {kk: vv.to(self.device) for kk, vv in v.items()}
            rewards, dones = rewards.to(self.device), dones.to(self.device)
            self._after_control(dones, stage)
            # Keep the normal PHP timeout adjustment. A handover is not a done.
            extra = torch.zeros_like(rewards)
            timeout = infos.get('time_outs')
            if timeout is not None and timeout.any():
                final = infos['final_observations'].get('critic_obs')
                if final is not None:
                    final_values = self.policy.evaluate({'critic_obs': final})
                    extra += self.config.gamma * (final_values * timeout[:, None].to(self.device)).squeeze(1)
            # The sampled student actions and old log probabilities remain paired.
            # Their unused entries on teacher rows are discarded before PPO.
            self.storage.add(actor_obs=actor, teacher_obs=privileged, critic_obs=critic, depth_obs=depth,
                             actions=actions, teacher_actions=labels, values=values, actions_log_prob=log_prob,
                             action_mean=mean, action_sigma=std, ppo_gate=gate.view(-1, 1),
                             rewards=(rewards + extra).view(-1, 1), dones=dones.view(-1, 1),
                             teacher_driven=driven[:, None])
            self.policy.reset(dones)
            if self.log_dir is not None:
                self.logging_helper.update_episode_stats(rewards, dones, infos)
            obs_dict = next_obs

        final_critic = self._extract_groups(obs_dict)[2]
        last = self.policy.evaluate({'critic_obs': final_critic})
        returns, advantages = self._compute_returns_and_advantages(
            last, self.storage['values'], self.storage['dones'], self.storage['rewards'])
        self.storage['returns'] = returns
        self.storage['advantages'] = advantages
        return obs_dict

    def _update_step(self, mini_batch):
        # A single dense actor/critic pass keeps every rank on the same path
        # through KL, LR and gradients, even when all/no rows are teacher-led.
        if self._warmup_active:
            raise RuntimeError('Unexpected global teacher warmup')
        b = mini_batch
        teacher = b['teacher_driven'].flatten()
        k = teacher.sum()
        self._f_stats[self._stage, 10:12].add_(torch.stack((teacher.numel()-k, k)))
        self.policy.act({'actor_obs': b['actor_obs'], 'depth_obs': b['depth_obs']})
        log_prob = self.policy.get_actions_log_prob(b['actions'])
        mu, sigma, entropy = self.policy.action_mean, self.policy.action_std, self.policy.entropy
        value = self.policy.evaluate({'critic_obs': b['critic_obs']})
        gate = b['ppo_gate'].flatten().masked_fill(teacher, 0.)
        cfg = self.config
        if cfg.desired_kl is not None and cfg.schedule == 'adaptive' and self.ppo_coef > .1:
            kl = self._compute_kl_div(b['action_mean'], b['action_sigma'], mu, sigma, weights=gate)
            self._update_learning_rate(kl)
        else:
            kl = value.new_zeros(())
        ratio = (log_prob - b['actions_log_prob'].flatten()).masked_fill(teacher, 0.).exp()
        adv = b['advantages'].flatten().masked_fill(teacher, 0.)
        clip = cfg.clip_param
        surrogate = torch.maximum(-adv * ratio, -adv * ratio.clamp(1.-clip, 1.+clip))
        clipped = b['values'] + (value - b['values']).clamp(-clip, clip)
        err = torch.maximum((value-b['returns']).square(), (clipped-b['returns']).square())
        value_loss = err.flatten().masked_fill(teacher, 0.).mean()
        coef = gate * self.ppo_coef
        behavior = ((1.-coef) * self._dagger_loss_per_sample(mu, b['teacher_actions'])).mean()
        loss = (cfg.value_loss_coef * value_loss + (coef * (surrogate - cfg.entropy_coef * entropy)).mean()
                + cfg.dagger_loss_coef * behavior)
        self._optimizer_step(loss)
        return dict(total_loss=loss.detach(), surrogate_loss=surrogate.mean().detach(),
                    value_loss=value_loss.detach(), behavior=behavior.detach(),
                    entropy_mean=entropy.masked_fill(teacher, 0.).mean().detach(),
                    mean_kl=kl.detach(), ppo_gate_mean=gate.mean().detach())
