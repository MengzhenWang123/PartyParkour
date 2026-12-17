"""Resume the original balanced adaptive student at 12,001, with an independent output tree."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from adaptive_schedule import Schedule
from adaptive_student import AdaptiveStudent
from phase_train import (BASE, SEED, STEPS, STUDENT_SHA, TEACHER, PhaseStats, check_inputs,
                         install_phase, require, validate_optimizer)
from vision_student import VisionStudent

CONTROL = BASE / 'adaptive_dual'
OUT = BASE / 'main20_dual'
SAVE = OUT / 'train'
FIRST, LAST = 12001, 20000
SOURCE = CONTROL / 'train/model_12000.pt'
SOURCE_SHA = '9b8ad3fb247401a0860645d58a659a432b3ad95c55e8c3d1260fff922981c0b6'
REPORT = CONTROL / 'eval/12000/result.json'
REPORT_SHA = '610c73caa0aac7a3f5b8cbf0b5fea10bbb2439751a2f3a426fc785b7158b80ee'
CASES_SHA = 'e206241ce8e968119fd394fa7d8d771b95e02fd3daaf573c10cb43b41989d15b'


def sync_schedule(s, device):
    state = torch.tensor([s.last, s.tenths, s.ppo, s.previous, s.pace, *s.counts],
                         dtype=torch.float64, device=device)
    dist.broadcast(state, src=0)
    last, tenths, ppo, target, pace, *counts = state.tolist()
    return Schedule(int(last), int(tenths), ppo, int(target), int(pace), tuple(map(int, counts)))


def restore_inputs(device):
    """Replay the 12,000 validation once, before the first 12,001 PPO increment."""
    _, manifest = check_inputs()
    require(SOURCE.resolve() == SOURCE and hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
            'Unexpected 12000 main checkpoint')
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter'] == state['iteration'] == FIRST-1 and meta['parent_sha'] == STUDENT_SHA
            and 'skill_sampling' not in state and 'branch' not in meta and 'skill_probs' not in meta
            and state['num_teachers'] == 1 and state['teacher_loaded'] == [True], 'Wrong lineage')
    require(meta['common_step_counter'] == FIRST*STEPS+1 and meta['gate_seen'] == 522763893
            and all(meta[k].shape == (10875,) and torch.isfinite(meta[k]).all()
                    for k in ('gate_bin_sum', 'gate_bin_cnt')), 'Wrong control clock or gates')
    opt = state['optimizer_state_dict']['state']
    require(len(opt) == 29 and {int(v['step']) for v in opt.values()} == {FIRST*192}, 'Wrong optimizer')
    schedule = Schedule(**meta['schedule'])
    require((schedule.last, schedule.tenths, schedule.previous, schedule.pace) == (11500, 4, 4, 2)
            and schedule.ppo == state['ppo_coef'] == .873 and tuple(schedule.counts) == (287, 166, 174, 51, 85),
            'Wrong saved schedule')
    if dist.get_rank() == 0:
        raw = REPORT.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == REPORT_SHA and
                hashlib.sha256(REPORT.with_name('cases.json').read_bytes()).hexdigest() == CASES_SHA,
                'Unexpected 12000 validation')
        row = json.loads(raw)
        require(row['iteration'] == FIRST-1 and row['sha'] == SOURCE_SHA and row['split'] == 'validation'
                and row['seed'] == 2026121202 and row['yaw_limit_deg'] == 45, 'Unexpected validation split')
        schedule.update(row)
    schedule = sync_schedule(schedule, device)
    require((schedule.last, schedule.pace, schedule.tenths, schedule.ppo, schedule.previous)
            == (12000, 2, 4, .873, 2) and schedule.counts == (278, 167, 173, 57, 86),
            'Wrong 12000 schedule decision')
    return manifest, meta, schedule


def limits(env):
    term = env.termination_manager._term_instances['bad_tracking']
    actual = [float(term.bad_ref_pos_threshold), float(term.bad_ref_ori_threshold),
              float(term.bad_motion_body_pos_threshold)]
    require(all(math.isclose(v, expected, abs_tol=1.e-5) for v, expected in zip(actual, (1., 1.6, 1.))),
            f'Termination thresholds did not saturate: {actual}')
    return actual


class Main20Student(AdaptiveStudent):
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
        _, meta, self.schedule = restore_inputs(self.device)
        self.load(str(SOURCE))
        require(self.current_learning_iteration == FIRST-1 and self.ppo_coef == self.schedule.ppo,
                'Student load failed')
        rates = validate_optimizer(self, FIRST*192)
        VisionStudent.load_teacher(self, [str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        # Use the original five-way draw. Variant A only counts resets.
        require(getattr(cmd._sample_expert_balanced, '__self__', None) is cmd,
                'Expected the native bound PHP skill sampler')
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
        self.arm = 'adaptive'
        self._saved = None
        self._schedule_ready = True
        SAVE.mkdir(parents=True, exist_ok=True)
        require(not list(SAVE.glob('model_*.pt')), 'Refusing to overwrite a run')
        self.record('MAIN20_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), skill_probs=[.2]*5)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('MAIN20_DONE', updates=LAST-FIRST+1, schedule=asdict(self.schedule))

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self, '_schedule_ready', False):
            return super().adjust_ppo_dagger_coeff(iteration)
        require(FIRST <= iteration <= LAST, 'Unexpected continuation iteration')
        due = ((iteration - 1) // 500) * 500
        if self.schedule.last < due and (iteration - 1) % 10 == 0:
            previous = self.schedule.last
            if self.is_main_process:
                k = due
                report = OUT / f'eval/{k}/result.json'
                # Use the new result from the first step of the next block where possible.
                # On a delayed replay continue training without increasing PPO until it arrives.
                if iteration == k + 1:
                    self.record('AWAIT_VALIDATION', checkpoint=k)
                    deadline = time.monotonic() + 180
                    while not report.is_file() and time.monotonic() < deadline:
                        time.sleep(2)
                if report.is_file():
                    try:
                        row = json.loads(report.read_text())
                        actual = hashlib.sha256((SAVE / f'model_{k:05d}.pt').read_bytes()).hexdigest()
                        require(k == row['iteration'] and actual == row['sha'], 'Validation mismatch')
                        require(row['split'] == 'validation' and row['seed'] == 2026121202
                                and row['yaw_limit_deg'] == 45, 'Unexpected evaluation split')
                        decision = self.schedule.update(row)
                        self.record('PACE_DECISION', checkpoint=k, pace=self.schedule.pace,
                                    reason=decision, successes=row['successes'], low=row['low'])
                    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
                        self.record('VALIDATION_REJECTED', reason=str(exc))
            self.schedule = sync_schedule(self.schedule, self.device)
            if previous != self.schedule.last:
                self.record('GUIDANCE', schedule=asdict(self.schedule))
        if self.schedule.last == due:
            self.schedule.advance()
        self.assist_prob = self.schedule.tenths / 10
        self.ppo_coef = self.schedule.ppo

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
            require(sample['total'] > 0 and sample['selected'] == 0
                    and sample['actual_window'] == sample['original_window']
                    and all(abs(n / sample['total'] - .2) < .05 for n in sample['resets'].values()),
                    f'Unexpected first skill sample: {sample}')
            require(self.assist_prob == .4 and self.ppo_coef == .8731, 'Wrong 12001 PPO or assistance')
            if self.is_main_process:
                self.save()
            dist.barrier()
            require((SAVE / f'model_{FIRST}.pt').is_file(), 'Missing first checkpoint')
            self.record('MAIN20_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, source_iteration=FIRST-1,
                                         branch='main20_dual', skill_probs=(.2,)*5)
        return metadata

    def save(self, path=None, name='last.ckpt'):
        i = self.current_learning_iteration
        if self._saved == i:
            return
        dest = SAVE / f'model_{i:05d}.pt'
        tmp = Path(self.log_dir) / f'model_{i:05d}.partial'
        require(self.is_main_process and FIRST <= i <= LAST and (i == FIRST or i % 250 == 0)
                and not dest.exists() and not tmp.exists(), 'Unexpected save')
        VisionStudent.save(self, path=str(tmp))
        # Read back the special first save on CPU only. Do not load it into the live policy.
        if i == FIRST:
            check = torch.load(tmp, map_location='cpu', weights_only=False)
            meta = check['adaptive_dual']
            opt = check['optimizer_state_dict']['state']
            require(check['iter'] == check['iteration'] == FIRST and check['ppo_coef'] == self.ppo_coef
                    and meta['schedule'] == asdict(self.schedule) and meta['parent_sha'] == SOURCE_SHA
                    and meta['common_step_counter'] == self.env.common_step_counter
                    and len(opt) == 29 and {int(v['step']) for v in opt.values()} == {(i+1)*192},
                    'First save did not round-trip')
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('MAIN20_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
