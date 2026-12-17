"""Student branch: restart at 11000, change only skill selection, stop after 500 updates."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from adaptive_schedule import Schedule
from adaptive_student import AdaptiveStudent
from low25_sampler import PROBS, install_sampler
from phase_train import (BASE, SEED, STEPS, STUDENT_SHA, TEACHER, PhaseStats,
                         check_inputs, install_phase, require, validate_optimizer)
from vision_student import VisionStudent

CONTROL = BASE / 'adaptive_dual'
OUT = BASE / 'low25_dual'
SAVE = OUT / 'train'
SOURCE = CONTROL / 'train/model_11000.pt'
SOURCE_SHA = '0fe57ad3bf3ca091c8e8e74680b6d9e164af6e4b61c77ec32a747fb36c07c0b4'
REPORT = CONTROL / 'eval/11000/result.json'
REPORT_SHA = '6c8b1401877e4f08c0b2256f35641722265fd5e1eb18548cb74c4fc392f146f5'
FIRST, LAST = 11001, 11500


def restore_inputs():
    # Rank zero's checkpoint contains the state BEFORE the 11000 validation decision.
    # Reapply that real decision once, checking both main training logs.
    _, manifest = check_inputs()
    require(hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA, 'Unexpected 11000 model')
    require(hashlib.sha256(REPORT.read_bytes()).hexdigest() == REPORT_SHA, 'Unexpected 11000 validation')
    row = json.loads(REPORT.read_text())
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter'] == state['iteration'] == row['iteration'] == FIRST-1 and row['sha'] == SOURCE_SHA
            and meta['parent_sha'] == STUDENT_SHA and state['num_teachers'] == 1
            and state['teacher_loaded'] == [True], 'Unexpected parent or teacher')
    require(meta['common_step_counter'] == FIRST*STEPS + 1, 'Unexpected environment clock')
    require({int(s['step']) for s in state['optimizer_state_dict']['state'].values()} == {FIRST*192},
            'Not the expected Adam state')
    require(row['split'] == 'validation' and row['seed'] == 2026121202 and row['yaw_limit_deg'] == 45
            and row['successes'] == [284, 168, 176, 35, 84], 'Wrong validation split or scores')
    require(meta['gate_seen'] == 444482399 and all(meta[name].shape == (10875,) and
            torch.isfinite(meta[name]).all() for name in ('gate_bin_sum', 'gate_bin_cnt')), 'Invalid PPO gate')
    schedule = Schedule(**meta['schedule'])
    require(schedule.last == 10500 and schedule.ppo == state['ppo_coef'] == .773, 'Wrong parent schedule')
    schedule.update(row)
    require((schedule.last, schedule.tenths, schedule.pace) == (11000, 4, 2), 'Wrong initial decision')
    for rank in (0, 1):
        log = CONTROL / f'train/rank{rank}.jsonl'
        with log.open() as stream:
            decision = next((x for line in stream if line.endswith('\n') and (x := json.loads(line))['tag']
                             == 'GUIDANCE' and x['iteration'] == FIRST), None)
        require(decision and decision['schedule'] == json.loads(json.dumps(asdict(schedule))),
                f'Schedule mismatch for control rank {rank}')
    return manifest, meta, schedule


def limits(env):
    term = env.termination_manager._term_instances['bad_tracking']
    actual = [float(term.bad_ref_pos_threshold), float(term.bad_ref_ori_threshold),
              float(term.bad_motion_body_pos_threshold)]
    require(all(math.isclose(v, expected, abs_tol=1.e-5) for v, expected in zip(actual, (1., 1.6, 1.))),
            f'Termination thresholds did not saturate: {actual}')
    return actual


class Low25Student(AdaptiveStudent):
    def record(self, tag, **fields):
        rank = dist.get_rank()
        line = json.dumps(dict(tag=tag, rank=rank, iteration=self.current_learning_iteration, **fields),
                          allow_nan=False)
        with (SAVE / f'rank{rank}.jsonl').open('a') as stream:
            print(line, file=stream)
        print(tag, line, flush=True)

    def load_teacher(self, paths):
        require(self.is_multi_gpu and dist.get_world_size() == 2 and self.env.num_envs == 4096,
                'Expected two ranks and 4096 environments each')
        _, meta, self.schedule = restore_inputs()
        self.load(str(SOURCE))
        require(self.current_learning_iteration == FIRST-1 and self.ppo_coef == self.schedule.ppo,
                'Student load failed')
        rates = validate_optimizer(self, FIRST*192)
        VisionStudent.load_teacher(self, [str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        install_sampler(cmd)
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
        self.arm = 'low25'
        self._saved = None
        self._schedule_ready = True
        SAVE.mkdir(parents=True, exist_ok=True)
        require(not list(SAVE.glob('model_*.pt')), 'Refusing to overwrite a run')
        self.record('LOW25_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), skill_probs=PROBS)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('LOW25_DONE', updates=LAST-FIRST+1)

    def adjust_ppo_dagger_coeff(self, iteration):
        if getattr(self, '_schedule_ready', False):
            require(FIRST <= iteration <= LAST and self.schedule.last == FIRST-1,
                    'Out of the matched 500-update interval')
        super().adjust_ppo_dagger_coeff(iteration)
        if getattr(self, '_schedule_ready', False):
            require(self.assist_prob == .4 and math.isclose(self.ppo_coef, .773 + (iteration-11000)/10000),
                    'PPO or teacher-assist schedule diverged')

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
            require(sample['total'] > 0 and abs(sample['low'] / sample['total'] - .25) < .05,
                    f'Unexpected first skill sample: {sample}')
            self.record('LOW25_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, skill_probs=PROBS,
                                         source_iteration=FIRST-1, branch='low25')
        return metadata

    def save(self, path=None, name='last.ckpt'):
        i = self.current_learning_iteration
        if self._saved == i:
            return
        dest = SAVE / f'model_{i:05d}.pt'
        tmp = Path(self.log_dir) / f'model_{i:05d}.partial'
        require(i in (11250, LAST) and not dest.exists() and not tmp.exists(), 'Unexpected save')
        VisionStudent.save(self, path=str(tmp))
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('LOW25_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
