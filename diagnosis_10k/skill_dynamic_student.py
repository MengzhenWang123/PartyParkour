"""Five-skill reset experiment with the same 11000 optimizer and curriculum as low25."""
from dataclasses import asdict, replace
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
from low25_student import FIRST, SOURCE, SOURCE_SHA, limits, restore_inputs
from phase_train import BASE, SEED, STEPS, TEACHER, PhaseStats, install_phase, require, validate_optimizer
from vision_student import VisionStudent
import skill_dynamic as skills

OUT = BASE / 'skill_dynamic_dual'
SAVE = OUT / 'train'
MID, LAST = 11500, 12000


def share_decision(payload, device):
    # One message carries the performance history, probabilities, PPO and assistance schedule.
    # Only JSON, never a remotely supplied pickle. Both Gloo and NCCL use the same path.
    raw = json.dumps(payload, allow_nan=False).encode() if dist.get_rank() == 0 else b''
    length = torch.tensor([len(raw)], device=device, dtype=torch.long)
    dist.broadcast(length, src=0)
    n = length.item()
    require(0 < n <= 65536, 'Unexpected decision payload')
    data = (torch.tensor(list(raw), dtype=torch.uint8, device=device) if raw else
            torch.empty(n, dtype=torch.uint8, device=device))
    dist.broadcast(data, src=0)
    return json.loads(bytes(data.tolist()))


def unpack(payload):
    state = skills.restore(payload['skills'])
    schedule = Schedule(**payload['schedule'])
    schedule.counts = tuple(schedule.counts)
    require(schedule.last == state['last'], 'Different skill and PPO clocks')
    return schedule, state


def initial_decision(schedule, device):
    obj = None
    if dist.get_rank() == 0:
        obj = dict(schedule=asdict(schedule), skills=skills.initialize())
    proposed, history = unpack(share_decision(obj, device))
    require(asdict(proposed) == asdict(schedule) and proposed.last == FIRST-1,
            'Inconsistent schedule after restoring 11000')
    return history


def next_decision(schedule, history, k, root=OUT):
    """Do all checks before committing either schedule. Do not consume the control's report."""
    from adaptive_eval import summarize
    require(schedule.last == history['last'] == k-500, 'Duplicate or missing event')
    folder = root / 'eval' / str(k)
    report = json.loads((folder / 'result.json').read_text())
    cases = json.loads((folder / 'cases.json').read_text())
    sha = hashlib.sha256((root / 'train' / f'model_{k:05d}.pt').read_bytes()).hexdigest()
    expected = summarize(cases, k, sha)
    require(json.dumps(expected, sort_keys=True, allow_nan=False) ==
            json.dumps(report, sort_keys=True, allow_nan=False), 'Bad checkpoint, scores, or support data')
    updated = skills.advance(history, k, root)
    candidate = replace(schedule)
    reason = candidate.update(report)
    return dict(schedule=asdict(candidate), skills=updated, reason=reason, low=report['low'])


class DynamicStudent(AdaptiveStudent):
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
        _, meta, self.schedule = restore_inputs()
        self.load(str(SOURCE))
        require(self.current_learning_iteration == FIRST-1 and self.ppo_coef == self.schedule.ppo,
                'Student load failed')
        rates = validate_optimizer(self, FIRST*192)
        VisionStudent.load_teacher(self, [str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        self.skill_state = initial_decision(self.schedule, self.device)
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
        self.record('DYNAMIC_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), sampling=self.skill_state)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('DYNAMIC_DONE', updates=LAST-FIRST+1, adjusted=self.skill_state['last'] == MID)

    def _read_decision(self, iteration, k):
        # Poll together. No rank sits in a long NCCL collective during Isaac replay.
        wait = iteration == k + 1
        if wait:
            self.record('AWAIT_VALIDATION', checkpoint=k)
        deadline = time.monotonic() + (180 if wait else 0)
        while True:
            reply = None
            if self.is_main_process:
                folder = OUT / 'eval' / str(k)
                if (folder / 'result.json').is_file():
                    try:
                        reply = next_decision(self.schedule, self.skill_state, k)
                    except (ValueError, TypeError, KeyError, RuntimeError, OSError, IndexError) as exc:
                        reply = dict(error=str(exc))
                else:
                    reply = dict(pending=time.monotonic() < deadline)
            reply = share_decision(reply, self.device)
            if 'error' in reply:
                self.record('VALIDATION_REJECTED', reason=reply['error'])
                return
            if 'pending' not in reply:
                schedule, state = unpack(reply)
                require(state['last'] == k, 'Wrong sampling checkpoint')
                self.set_probs(state['probs'])
                self.skill_state, self.schedule = state, schedule
                self.record('GUIDANCE', schedule=asdict(schedule), sampling=state,
                            reason=reply['reason'], low=reply['low'])
                return
            if not reply['pending']:
                self.record('VALIDATION_PENDING', checkpoint=k)
                return
            time.sleep(2)

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self, '_schedule_ready', False):
            return super().adjust_ppo_dagger_coeff(iteration)
        due = (iteration - 1) // 500 * 500
        require(FIRST <= iteration <= LAST and self.schedule.last == self.skill_state['last'] <= due,
                'Invalid schedule clock')
        if self.schedule.last < due and (iteration - 1) % 10 == 0:
            self._read_decision(iteration, due)
        if self.schedule.last == due:
            self.schedule.advance()
        self.assist_prob = self.schedule.tenths / 10
        self.ppo_coef = self.schedule.ppo
        if iteration <= MID:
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
            require(sample['total'] > 0 and abs(sample['low'] / sample['total'] - self.skill_state['probs'][3]) < .05,
                    f'Unexpected first skill sample: {sample}')
            self.record('DYNAMIC_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, skill_probs=self.skill_state['probs'],
                                         source_iteration=FIRST-1, branch='skill_dynamic')
        metadata['skill_sampling'] = self.skill_state
        return metadata

    def save(self, path=None, name='last.ckpt'):
        i = self.current_learning_iteration
        if self._saved == i:
            return
        dest = SAVE / f'model_{i:05d}.pt'
        tmp = Path(self.log_dir) / f'model_{i:05d}.partial'
        require(FIRST <= i <= LAST and i % 250 == 0 and not dest.exists() and not tmp.exists(), 'Unexpected save')
        VisionStudent.save(self, path=str(tmp))
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('DYNAMIC_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
