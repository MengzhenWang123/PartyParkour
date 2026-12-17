"""Recover the 11,500 dynamic branch after SIGHUP. Reuse the original 11,500 decision once."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

from skill_recover_paths import RUN, SAVE_EVERY

import torch
import torch.distributed as dist

from adaptive_schedule import Schedule
from adaptive_student import AdaptiveStudent
from low25_student import SOURCE_SHA as PARENT, limits
from phase_train import (BASE, SEED, STEPS, TEACHER, PhaseStats, check_inputs, install_phase,
                         require, validate_optimizer)
from vision_student import VisionStudent
import skill_dynamic as skills
from skill_dynamic_student import next_decision, share_decision, unpack

CONTROL = BASE / 'skill_dynamic_dual'
OUT = BASE / RUN
SAVE = OUT / 'train'
FIRST, LAST = 11501, 12000
SOURCE = CONTROL / 'train/model_11500.pt'
SOURCE_SHA = '300884667ba0152a0918e3e8277e612616169e1146738fe8701ce629eb4b6f95'


def restore_inputs(device):
    # The stored policy predates the midpoint decision. Match the decision the two
    # previous workers actually applied before allowing a single new environment step.
    _, manifest = check_inputs()
    require(SOURCE.resolve() == SOURCE and hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
            'Unexpected dynamic checkpoint')
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter'] == state['iteration'] == FIRST-1 and meta['parent_sha'] == PARENT
            and meta['branch'] == 'skill_dynamic' and meta['source_iteration'] == 11000
            and state['num_teachers'] == 1 and state['teacher_loaded'] == [True], 'Wrong lineage')
    require(meta['common_step_counter'] == FIRST*STEPS+1 and meta['gate_seen'] == 483797668
            and all(meta[k].shape == (10875,) and torch.isfinite(meta[k]).all()
                    for k in ('gate_bin_sum', 'gate_bin_cnt')), 'Wrong control clock or gates')
    opt = state['optimizer_state_dict']['state']
    require(len(opt) == 29 and {int(v['step']) for v in opt.values()} == {FIRST*192}, 'Wrong optimizer')
    old = Schedule(**meta['schedule'])
    previous = skills.restore(state['skill_sampling'])
    require(old.last == previous['last'] == 11000 and old.ppo == state['ppo_coef'] == .823
            and previous['probs'] == meta['skill_probs'], 'Wrong saved policy state')
    packet = None
    if dist.get_rank() == 0:
        packet = next_decision(old, previous, FIRST-1, CONTROL)
    payload = share_decision(packet, device)
    schedule, sampling = unpack(payload)
    for rank in (0, 1):
        with (CONTROL / f'train/rank{rank}.jsonl').open() as stream:
            decisions = [r for line in stream if line.endswith('\n') and
                         (r := json.loads(line))['tag'] == 'GUIDANCE' and r['iteration'] == FIRST]
        require(len(decisions) == 1 and decisions[0]['schedule'] == payload['schedule']
                 and decisions[0]['sampling'] == sampling,
                f'Old rank {rank} decision disagrees with replay')
    require((schedule.last, schedule.pace, schedule.tenths, schedule.ppo) == (11500, 2, 4, .823)
            and math.isclose(sampling['probs'][3], .24540988949322284), 'Wrong post-evaluation decision')
    return manifest, meta, schedule, sampling


class RecoverStudent(AdaptiveStudent):
    def record(self, tag, **fields):
        rank = dist.get_rank()
        event = dict(tag=tag, rank=rank, iteration=self.current_learning_iteration, **fields)
        if hasattr(self, 'skill_state'):
            event.update(skill_probs=self.skill_state['probs'], skill_last=self.skill_state['last'])
        line = json.dumps(event, allow_nan=False)
        with (SAVE / f'rank{rank}.jsonl').open('a') as stream:
            print(line, file=stream)
        print(tag, line, flush=True)

    def load_teacher(self, paths):
        require(self.is_multi_gpu and dist.get_world_size() == 2 and self.env.num_envs == 4096,
                'Expected two ranks and 4096 environments each')
        _, meta, self.schedule, self.skill_state = restore_inputs(self.device)
        self.load(str(SOURCE))
        require(self.current_learning_iteration == FIRST-1 and self.ppo_coef == self.schedule.ppo,
                'Student load failed')
        rates = validate_optimizer(self, FIRST*192)
        VisionStudent.load_teacher(self, [str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        self.set_probs = skills.install_sampler(cmd, self.skill_state['probs'])
        self.phase = install_phase(cmd, 'raw', 'A', SEED + dist.get_rank())
        for key in ('gate_bin_sum', 'gate_bin_cnt'):
            target = getattr(cmd, '_' + key)
            require(target.shape == meta[key].shape and target.dtype == meta[key].dtype, 'Gate mismatch')
            target.copy_(meta[key])
        cmd._gate_seen = meta['gate_seen']
        gate = cmd._adaptive_gate_table()
        require(gate is not None and torch.isfinite(gate).all(), 'PPO gate not active')
        self.windows = PhaseStats(cmd)
        self.current_learning_iteration = FIRST
        # DistillationPPO.learn -> reset_all advances the clock by one control step.
        self.env.common_step_counter = meta['common_step_counter'] - 1
        self.env.curriculum_manager.get_term('relax_termination').step()
        self.assist_prob = self.schedule.tenths / 10
        self.arm = 'skill_dynamic'
        self._saved = None
        self._schedule_ready = True
        SAVE.mkdir(parents=True, exist_ok=True)
        require(not list(SAVE.glob('model_*.pt')), 'Refusing to overwrite a run')
        self.record('RECOVER_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), sampling=self.skill_state)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('RECOVER_DONE', updates=LAST-FIRST+1, adjusted=self.skill_state['last'] == FIRST-1)

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self, '_schedule_ready', False):
            return super().adjust_ppo_dagger_coeff(iteration)
        require(FIRST <= iteration <= LAST and self.schedule.last == self.skill_state['last'] == FIRST-1,
                'Wrong decision interval')
        self.schedule.advance()
        self.assist_prob = self.schedule.tenths / 10
        self.ppo_coef = self.schedule.ppo
        require(self.assist_prob == .4 and math.isclose(self.ppo_coef, .823 + (iteration-11500)/10000),
                'Unexpected schedule')

    def _training_step(self):
        result = super()._training_step()
        i = self.current_learning_iteration
        if i == FIRST or i % 50 == 0:
            require(self.env.common_step_counter == (i+1)*STEPS+1, 'Control clock mismatch')
            limits(self.env)
        if i == FIRST:
            require(all(math.isfinite(x) for x in result.values()), 'Non-finite first update')
            validate_optimizer(self, (i+1)*192)
            weights = torch.cat([p.detach().flatten() for p in self.policy.student.parameters()])
            reference = weights.clone()
            dist.broadcast(reference, src=0)
            delta = (reference-weights).abs().max()
            dist.all_reduce(delta, op=dist.ReduceOp.MAX)
            require(delta.item() < 1e-5, 'Unsynchronized first student update')
            sample = self.phase(clear=False)
            require(sample['total'] > 0 and abs(sample['low'] / sample['total'] - self.skill_state['probs'][3]) < .05,
                    f'Unexpected first skill sample: {sample}')
            self.record('RECOVER_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, skill_probs=self.skill_state['probs'],
                                         source_iteration=FIRST-1, branch=RUN)
        metadata['skill_sampling'] = self.skill_state
        return metadata

    def save(self, path=None, name='last.ckpt'):
        i = self.current_learning_iteration
        if self._saved == i:
            return
        dest = SAVE / f'model_{i:05d}.pt'
        tmp = Path(self.log_dir) / f'model_{i:05d}.partial'
        require(FIRST <= i <= LAST and i % SAVE_EVERY == 0 and not dest.exists() and not tmp.exists(), 'Unexpected save')
        VisionStudent.save(self, path=str(tmp))
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('RECOVER_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
