"""Continue the vision student. Only rank zero consumes completed independent evaluations."""
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from adaptive_loss import AdaptiveMixin
from adaptive_schedule import Schedule
from phase_train import (BASE, START, STEPS, STUDENT_SHA, TEACHER, SEED, PhaseStats,
                         check_inputs, require, install_phase, validate_optimizer, thresholds)
from vision_student import VisionStudent

ROOT = BASE / 'adaptive_dual'
SAVE = ROOT / 'train'
END = 12000


class AdaptiveStudent(AdaptiveMixin, VisionStudent):
    def record(self, tag, **fields):
        event = dict(tag=tag, rank=dist.get_rank(), iteration=self.current_learning_iteration, **fields)
        line = json.dumps(event, allow_nan=False)
        with (SAVE / f'rank{dist.get_rank()}.jsonl').open('a') as log:
            print(line, file=log)
        print(tag, line, flush=True)

    def load_teacher(self, paths):
        ckpt, _ = check_inputs()
        require(self.is_multi_gpu and dist.get_world_size() == 2 and self.env.num_envs == 4096,
                'Expected two ranks, 4096 environments per rank')
        self.load(str(ckpt))
        require(self.current_learning_iteration == START-1 and math.isclose(self.ppo_coef, .55),
                'Not the original student 5500')
        rates = validate_optimizer(self, START * 192)
        super().load_teacher([str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        self.phase = install_phase(cmd, 'raw', 'A', SEED + dist.get_rank())
        self.windows = PhaseStats(cmd)
        self.current_learning_iteration = START
        self.env.common_step_counter = START * STEPS
        self.env.curriculum_manager.get_term('relax_termination').step()
        self.schedule = Schedule()
        self.assist_prob = .8
        self.arm = 'adaptive'
        self._saved = None
        self._schedule_ready = True
        SAVE.mkdir(parents=True, exist_ok=True)
        require(not list(SAVE.glob('model_*.pt')), 'Refusing to overwrite a continuation')
        self.record('ADAPTIVE_READY', teacher=str(TEACHER), parent=STUDENT_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=thresholds(self.env),
                    takeover=self.setup_takeover(), schedule=asdict(self.schedule))

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == START, 'Resume incomplete')
        super().learn(END - START + 1)
        dist.barrier()
        require((SAVE / 'model_12000.pt').is_file(), 'Missing last checkpoint')
        self.record('ADAPTIVE_DONE')

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self, '_schedule_ready', False):
            return super().adjust_ppo_dagger_coeff(iteration)
        due = ((iteration - 1) // 500) * 500
        if self.schedule.last < due and (iteration - 1) % 10 == 0:
            previous = self.schedule.last
            if self.is_main_process:
                k = due
                report = ROOT / f'eval/{k}/result.json'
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
            s = self.schedule
            state = torch.tensor([s.last, s.tenths, s.ppo, s.previous, s.pace, *s.counts],
                                 dtype=torch.float64, device=self.device)
            dist.broadcast(state, src=0)
            last, tenths, ppo, target, pace, *counts = state.tolist()
            self.schedule = Schedule(int(last), int(tenths), ppo, int(target), int(pace), tuple(map(int, counts)))
            if previous != self.schedule.last:
                self.record('GUIDANCE', schedule=asdict(self.schedule))
        if self.schedule.last == due:
            self.schedule.advance()
        self.assist_prob = self.schedule.tenths / 10
        self.ppo_coef = self.schedule.ppo

    def _training_step(self):
        result = super()._training_step()
        i = self.current_learning_iteration
        if i == START or i % 50 == 0:
            require(all(math.isfinite(x) for x in result.values()), 'Nonfinite update')
            validate_optimizer(self, (i + 1) * 192)
            # Check that training, not just checkpoint loading, produced the same student.
            vector = torch.cat([v.detach().flatten() for v in self.policy.student.parameters()])
            master = vector.clone()
            dist.broadcast(master, src=0)
            delta = (master - vector).abs().max()
            dist.all_reduce(delta, op=dist.ReduceOp.MAX)
            require(delta.item() < 1e-5, f'Student weights diverged at step {i}')
            self.record('ADAPTIVE_STEP', schedule=asdict(self.schedule), losses=result,
                        max_student_delta=delta.item(), takeover=self.takeover_stats(),
                        low=self.windows.report(), resets=self.phase(clear=True),
                        peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
        return result

    def _checkpoint_metadata(self, iteration=None):
        data = super()._checkpoint_metadata(iteration=iteration)
        cmd = self.unified_teacher.cmd.command
        data['adaptive_dual'] = dict(schedule=asdict(self.schedule), parent_sha=STUDENT_SHA,
            gate_seen=cmd._gate_seen, gate_bin_sum=cmd._gate_bin_sum, gate_bin_cnt=cmd._gate_bin_cnt,
            common_step_counter=self.env.common_step_counter)
        return data

    def save(self, path=None, name='last.ckpt'):
        i = self.current_learning_iteration
        if self._saved == i:
            return
        dest = SAVE / f'model_{i:05d}.pt'
        # Holosoma requires saves inside its log directory. Publish only complete files.
        tmp = Path(self.log_dir) / f'model_{i:05d}.partial'
        require(i % 250 == 0 and not dest.exists() and not tmp.exists(), 'Unexpected save')
        super().save(str(tmp))
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('ADAPTIVE_SAVED', path=str(dest))
