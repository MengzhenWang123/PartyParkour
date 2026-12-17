'''Online low-climb takeover experiment. Mix in before PhaseStudent.

Call setup_takeover after restore and takeover_stats after each reporting
interval. The clock is reference palm proximity, not measured hand contact.
'''

import torch

from phase_reset_ab import LOW, RAW, SLOTS


STOP_FRAMES = (65, 30, 15, None)
FIRST, PER_STAGE = 5501, 125


def stage_for(iteration):
    stage = (iteration - FIRST) // PER_STAGE
    if not 0 <= stage < len(STOP_FRAMES):
        raise ValueError('F is defined for student updates 5501 through 6000')
    return stage


class FTakeoverMixin:
    def setup_takeover(self):
        if (self.arm != 'F' or self.storage.step or hasattr(self, '_f_stats')
                or self.current_learning_iteration != FIRST or self.is_multi_gpu
                or self.config.distillation_warmup_steps or self.config.distill_loss_type != 'mse'
                or self.config.empirical_normalization or abs(self.env.dt - .02) > 1e-6):
            raise RuntimeError('F requires a fresh single-rank 50 Hz PHP student after restore')
        for network in (self.policy.student, self.policy.depth_backbone):
            if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in network.modules()):
                raise RuntimeError('Splitting teacher rows would change BatchNorm statistics')
        ends = self.windows.ends
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        if not torch.equal((self.windows.anchor - starts)[list(SLOTS)], ends.new_tensor(RAW)):
            raise RuntimeError('F requires the same reference clock as A')
        self.storage.register('teacher_driven', (1,), dtype=torch.bool)
        self._f_active = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        self._f_blocked = torch.zeros_like(self._f_active)
        self._f_stats = torch.zeros((4, 12), dtype=torch.long, device=self.device)
        self._f_demo = None
        return dict(treatment='F', start_iteration=FIRST, updates_per_stage=PER_STAGE,
                    first_frame=-15, end_frames_exclusive=list(STOP_FRAMES), anchors='raw',
                    takeover_loss='valid_teacher_bc_only', dagger_loss_coef=self.config.dagger_loss_coef)

    def _takeover_mask(self, cmd, labels, stage):
        ts = cmd.time_steps.flatten()
        slots = torch.searchsorted(self.windows.ends, ts, right=True)
        low = cmd.motion.motion_idxs.flatten()[ts] == LOW
        phase = ts - self.windows.anchor[slots]
        valid = labels.ne(0).any(-1)
        end = STOP_FRAMES[stage]
        window = low & (phase >= -15) & (phase < (end if end is not None else -15))
        # No re-entry if a tracking threshold flickers within this window.
        self._f_blocked = window & (self._f_blocked | ~valid)
        driven = window & ~self._f_blocked
        enter = driven & ~self._f_active
        release = self._f_active & ~driven
        self._f_active = driven
        self._f_stats[stage, :9].add_(torch.stack((
            ts.new_full((), ts.numel()), low.sum(), (low & valid).sum(), window.sum(),
            (window & valid).sum(), driven.sum(), enter.sum(), release.sum(),
            (release & window & ~valid).sum())))
        return driven

    def _after_control(self, dones, stage):
        ended = dones.flatten().bool()
        self._f_stats[stage, 9].add_((self._f_active & ended).sum())
        self._f_active = self._f_active & ~ended
        self._f_blocked = self._f_blocked & ~ended

    def takeover_stats(self, clear=True):
        names = ('steps', 'low_steps', 'low_valid', 'window_steps', 'window_valid',
                 'teacher_steps', 'entries', 'handovers', 'lost_handovers', 'ended_on_teacher',
                 'student_presentations', 'teacher_presentations')
        rows = self._f_stats.tolist()
        stages = []
        for i, row in enumerate(rows):
            if not row[0]:
                continue
            s = dict(zip(names, row))
            student = s['steps'] - s['teacher_steps']
            epochs = self.config.num_learning_epochs
            if (s['teacher_steps'] > s['window_valid'] or (i == 3 and s['teacher_steps'])
                    or s['teacher_presentations'] != s['teacher_steps'] * epochs
                    or s['student_presentations'] != student * epochs):
                raise RuntimeError(f'Inconsistent teacher/student partition: {s}')
            stages.append(dict(stage=i+1, end_frame=STOP_FRAMES[i], **s))
        totals = dict(zip(names, map(sum, zip(*rows))))
        if clear:
            self._f_stats.zero_()
        return dict(treatment='F', stages=stages, **totals)

    def _compute_returns_and_advantages(self, last_values, values, dones, rewards):
        driven = self.storage['teacher_driven']
        if not driven.any():
            return super()._compute_returns_and_advantages(last_values, values, dones, rewards)
        # Teacher steps stop the trace, not the episode. The last student step
        # before intervention still bootstraps from its actual successor state.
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
        if raw.numel() > 1:
            adv[eligible] = (raw - raw.mean()) / (raw.std() + 1e-8)
        return returns, adv

    @torch.inference_mode()
    def _rollout_step(self, obs_dict):
        if self._warmup_active or self.storage.step:
            raise RuntimeError('Unexpected global teacher control or nonempty rollout')
        stage = stage_for(self.current_learning_iteration)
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
        if self._warmup_active or self._f_demo is not None:
            raise RuntimeError('Unexpected warmup or nested minibatch')
        stage = stage_for(self.current_learning_iteration)
        teacher = mini_batch['teacher_driven'].flatten()
        n = teacher.numel()
        # Select rows once. Supplying ONLY autonomous rows to the base class
        # also excludes teacher samples from value loss, entropy, KL and LR.
        take = teacher.nonzero().flatten()
        k = take.numel()
        self._f_stats[stage, 10] += n - k
        self._f_stats[stage, 11] += k
        if not k:
            return super()._update_step(mini_batch)
        demo = tuple(mini_batch[key].index_select(0, take)
                     for key in ('actor_obs', 'depth_obs', 'teacher_actions'))
        if k == n:
            result = self._dagger_only_update(*demo)
            result['ppo_gate_mean'] = result['total_loss'].new_zeros(())
            return result
        keep = (~teacher).nonzero().flatten()
        student = {name: x.index_select(0, keep) for name, x in mini_batch.items()}
        self._f_demo = demo
        self._f_fraction = k / n
        try:
            losses = super()._update_step(student)
            losses['total_loss'] = self._f_total
            losses['behavior'] = (1 - self._f_fraction) * losses['behavior'] + self._f_bc
            return losses
        finally:
            self._f_demo = None

    def _optimizer_step(self, loss):
        if self._f_demo is not None:
            actor, depth, targets = self._f_demo
            pred = self.policy.student(self.policy._student_input(actor, depth))
            bc = self._f_fraction * (pred - targets).square().mean()
            # Preserve the original batch denominator, with one Adam step.
            loss = (1 - self._f_fraction) * loss + self.config.dagger_loss_coef * bc
            self._f_bc = bc.detach()
            self._f_total = loss.detach()
        super()._optimizer_step(loss)
