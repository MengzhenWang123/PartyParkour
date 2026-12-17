"""C and D treatments for CDStudent(PhaseLossMixin, PhaseStudent).

Call setup_treatment(arm, demo_path=None) after restore. D expects an NPZ
with actor_obs, depth_obs and teacher_actions from train-layout takeovers.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from phase_reset_ab import COLLISION, LOW, RAW, SLOTS


DEMO_BATCH = 64


class PhaseLossMixin:
    def setup_treatment(self, arm, demo_path=None):
        if arm not in ('C', 'D') or hasattr(self, '_cd_arm'):
            raise RuntimeError('Expected one treatment per fresh experiment')
        if self.storage.step or self.config.distillation_warmup_steps or self.config.distill_loss_type != 'mse':
            raise RuntimeError('Expected a fresh buffer with PHP MSE and no teacher warm-up')
        self._cd_arm = arm
        self._cd_active = False
        # Reuse the exact raw hand clock and slot order audited in A and B.
        starts = torch.cat((self.windows.ends.new_zeros(1), self.windows.ends[:-1]))
        if not torch.equal((self.windows.anchor - starts)[list(SLOTS)], starts.new_tensor(RAW)):
            raise RuntimeError('Unexpected phase anchors')
        self.storage.register('climb_phase', (1,), dtype=torch.int32)
        self._cd_stats = torch.zeros(13, device=self.device, dtype=torch.float64)
        if arm == 'D':
            self._load_demos(Path(demo_path))
        settings = dict(treatment=arm, reference_frames=[-15, 65], multiplier=2 if arm == 'C' else 1,
                        demo_frames=self._demo[0].shape[0] if arm == 'D' else 0,
                        demo_per_batch=DEMO_BATCH if arm == 'D' else 0,
                        demo_sha=getattr(self, '_demo_sha', None))
        return settings

    def _load_demos(self, path):
        from phase_train import STUDENT_SHA, TEACHER_SHA
        if self.config.empirical_normalization:
            raise RuntimeError('Demonstrations require the unnormalized PHP actor input')
        for network in (self.policy.student, self.policy.depth_backbone):
            if any(isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) for layer in network.modules()):
                raise RuntimeError('BatchNorm would update running statistics on demonstrations')
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
            self._demo_sha = digest.hexdigest()
        with np.load(path, allow_pickle=False) as data:
            provenance = dict(split='train', seed=2026121201, mesh=COLLISION, fps=50,
                              student_sha=STUDENT_SHA, teacher_sha=TEACHER_SHA)
            if any(data[key].item() != value for key, value in provenance.items()):
                raise ValueError('Demonstration split, layout or checkpoint mismatch')
            slots, offset = data['slot'], data['offset']
            n = len(slots)
            if (not n or n % 80 or slots.shape != (n,) or not np.isin(slots, SLOTS).all()
                    or not np.array_equal(slots, np.repeat(np.unique(slots), 80))
                    or not np.array_equal(offset, np.tile(np.arange(-15, 65), n//80))):
                raise ValueError('Invalid low-climb demonstration frames')
            buffers = []
            for name in ('actor_obs', 'depth_obs', 'teacher_actions'):
                x = data[name]
                shape = tuple(self.storage[name].shape[2:])
                if name == 'depth_obs' and x.shape == (n, 58, 87) and shape == (1, 58, 87):
                    x = x[:, None]
                if x.shape != (n, *shape) or not np.isfinite(x).all():
                    raise ValueError(f'Invalid {name}: expected {(n, *shape)}, got {x.shape}')
                if name == 'teacher_actions' and (x == 0).all(axis=1).any():
                    raise ValueError('Demonstrations include masked teacher actions')
                buffers.append(torch.as_tensor(x, dtype=torch.float32, device=self.device))
        self._demo = tuple(buffers)
        self._demo_rng = torch.Generator(device=self.device).manual_seed(371213)

    def _update_ppo_gate_stats(self, student_mean, teacher_actions):
        # This hook runs before env.step. Save the pre-action phase alongside
        # the other buffers so Holosoma's permutations keep it with its action.
        cmd = self.unified_teacher.cmd.command
        ts = cmd.time_steps.flatten()
        slots = torch.searchsorted(self.windows.ends, ts, right=True)
        low = cmd.motion.motion_idxs.flatten()[ts] == LOW
        offset = torch.where(low, ts - self.windows.anchor[slots], -10000)
        self.storage['climb_phase'][self.storage.step, :, 0].copy_(offset)
        super()._update_ppo_gate_stats(student_mean, teacher_actions)

    def _update_step(self, mini_batch):
        if self._warmup_active or self._cd_active:
            raise RuntimeError('Expected a single autonomous PHP minibatch')
        phase = mini_batch['climb_phase'].flatten()
        target = (phase >= -15) & (phase < 65)
        valid = mini_batch['teacher_actions'].ne(0).any(-1)
        self._cd_mask = target & valid
        gate = mini_batch['ppo_gate'].flatten().detach()
        coef = gate * self.ppo_coef
        self._cd_weight = (1 - coef) * self.config.dagger_loss_coef * self._cd_mask
        lift = (phase >= 30) & (phase < 55) & valid
        self._cd_stats[:10].add_(torch.stack((
            gate.new_ones(()), gate.new_full((), gate.numel()), target.sum(), self._cd_mask.sum(),
            (gate * self._cd_mask).sum(), (coef * self._cd_mask).sum(), self._cd_weight.sum(),
            lift.sum(), (gate * lift).sum(), (coef * lift).sum())))
        self._cd_active = True
        try:
            losses = super()._update_step(mini_batch)
            if self._cd_arm == 'D':
                losses['total_loss'] = losses['total_loss'] + self._cd_extra
            return losses
        finally:
            self._cd_active = False

    def _dagger_loss_per_sample(self, student_mean, teacher_actions):
        mse = super()._dagger_loss_per_sample(student_mean, teacher_actions)
        if self._cd_active:
            if mse.shape != self._cd_mask.shape:
                raise ValueError('Per-row DAgger loss must be flat')
            baseline = (mse.detach() * self._cd_weight).mean()
            self._cd_stats[10].add_(baseline)
            if self._cd_arm == 'C':
                self._cd_stats[11].add_(baseline)
                return torch.where(self._cd_mask, 2 * mse, mse)
        return mse

    def _optimizer_step(self, loss):
        if self._cd_active and self._cd_arm == 'D':
            # Equal additional coefficient mass to doubling this minibatch's
            # valid target rows. Demo samples never enter the rollout or gate.
            actor, depth, actions = self._demo
            idx = torch.randint(len(actor), (DEMO_BATCH,), device=self.device, generator=self._demo_rng)
            pred = self.policy.student(self.policy._student_input(actor[idx], depth[idx]))
            demo_mse = (pred - actions[idx]).square().mean()
            extra = self._cd_weight.mean() * demo_mse
            self._cd_extra = extra.detach()
            self._cd_stats[11].add_(self._cd_extra)
            self._cd_stats[12].add_(demo_mse.detach())
            loss = loss + extra
        super()._optimizer_step(loss)

    def treatment_stats(self, clear=True):
        steps, rows, target, valid, gate, ppo, weight, lifts, lift_gate, lift_ppo, base, extra, mse = self._cd_stats.tolist()
        if not (steps and rows and valid and lifts and base > 0 and extra > 0 and math.isfinite(base + extra + mse)):
            raise RuntimeError('Missing or invalid treatment measurements')
        if self._cd_arm == 'C' and extra != base:
            raise RuntimeError('Unexpected local imitation multiplier')
        if clear:
            self._cd_stats.zero_()
        return dict(treatment=self._cd_arm, optimizer_steps=int(steps), presentations=int(rows),
                    key_presentations=int(target), key_valid=int(valid), gate_valid=gate/valid,
                    ppo_weight_valid=ppo/valid, imitation_weight_valid=weight/valid,
                    lift_valid=int(lifts), lift_gate=lift_gate/lifts, lift_ppo_weight=lift_ppo/lifts,
                    base_key_loss=base/steps, added_loss=extra/steps, added_weight_mass=weight/rows,
                    key_multiplier=2 if self._cd_arm == 'C' else 1,
                    demo_mse=mse/steps if self._cd_arm == 'D' else None,
                    demo_draws=int(steps)*DEMO_BATCH if self._cd_arm == 'D' else 0)
