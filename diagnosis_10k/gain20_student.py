"""Five-skill dynamic resets from the 15,500 dynamic checkpoint."""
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
from phase_train import (BASE, SEED, STEPS, TEACHER, PhaseStats, check_inputs,
                         install_phase, require, validate_optimizer)
from vision_student import VisionStudent
import gain20_sampling as skills

CONTROL = skills.MAIN
OUT = skills.BRANCH
SAVE = OUT / 'train'
FIRST, LAST = 15501, 20000
SOURCE = CONTROL / 'train/model_15500.pt'
SOURCE_SHA = 'ea518a9ec70bceb610e1c7912019c22e2642becb0b9d82d923577f37ff84a348'
PARENT = 'f633e2a7923cbb8d8e89d03d4635e4e5191007dee1fe3c2438f687a7374cd1a8'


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


def limits(env):
    term = env.termination_manager._term_instances['bad_tracking']
    actual = [float(term.bad_ref_pos_threshold), float(term.bad_ref_ori_threshold),
              float(term.bad_motion_body_pos_threshold)]
    require(all(math.isclose(v, expected, abs_tol=1.e-5) for v, expected in zip(actual, (1., 1.6, 1.))),
            f'Termination thresholds did not saturate: {actual}')
    return actual


def restore_inputs(device):
    """Recover the 15.5k dynamic student before its own replay, then apply that decision once."""
    _, manifest = check_inputs()
    require(SOURCE.resolve() == SOURCE and hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
            'Unexpected 15500 dynamic checkpoint')
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter'] == state['iteration'] == FIRST-1 and meta['parent_sha'] == PARENT
            and meta['source_iteration'] == 14000 and meta['branch'] == CONTROL.name
            and state['skill_sampling']['checksum'] == 'd6ad5b4bd1582bd875e29876eac5910d91ceca06e8b74efb79357e27443c6d0c'
            and meta['skill_probs'] == state['skill_sampling']['probs']
            and state['num_teachers'] == 1 and state['teacher_loaded'] == [True], 'Wrong lineage')
    require(meta['common_step_counter'] == FIRST*STEPS+1 and meta['gate_seen'] == 799258949
            and all(meta[k].shape == (10875,) and torch.isfinite(meta[k]).all()
                    for k in ('gate_bin_sum', 'gate_bin_cnt')), 'Wrong control clock or gates')
    opt = state['optimizer_state_dict']['state']
    require(len(opt) == 29 and {int(v['step']) for v in opt.values()} == {FIRST*192}, 'Wrong optimizer')
    prior = Schedule(**meta['schedule'])
    require((prior.last, prior.tenths, prior.previous, prior.pace) == (15000, 2, 2, 2)
            and prior.ppo == state['ppo_coef'] == .9 and tuple(prior.counts) == (277,168,177,77,81),
            'Wrong parent schedule')
    obj = None
    if dist.get_rank() == 0:
        sampling = skills.initialize(state['skill_sampling'])
        report = json.loads((CONTROL / 'eval/15500/result.json').read_text())
        require(report['sha'] == SOURCE_SHA and sampling['history'][-1]['sha'] == SOURCE_SHA,
                'Parent evaluation mismatch')
        prior.update(report)
        obj = dict(schedule=asdict(prior), skills=sampling)
    schedule, sampling = unpack(share_decision(obj, device))
    require((schedule.last, schedule.pace, schedule.tenths, schedule.ppo, schedule.previous)
            == (15500, 2, 2, .9, 2) and schedule.counts == (274,167,176,80,96), 'Wrong starting schedule')
    require(sampling['previous'] == meta['skill_probs'] and sampling['last'] == FIRST-1
            and sampling['checksum'] == 'a525240a0a3157e3babfe34f76e68a3c33c0d66b3baeee087ebf3c18bbfd9cfe',
            'Initial paired history or reset distribution mismatch')
    return manifest, meta, schedule, sampling


class Gain20Student(AdaptiveStudent):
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
        self.record('GAIN20_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), sampling=self.skill_state)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('GAIN20_DONE', updates=LAST-FIRST+1, sampling_last=self.skill_state['last'])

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
            # Consume delayed decisions in order. Never skip an incomplete evidence window.
            while self.schedule.last < due:
                old = self.schedule.last
                self._read_decision(iteration, old + 500)
                if self.schedule.last == old:
                    break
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
                    and all(abs(sample['resets'][key] / sample['total'] - target) < .05
                            for key, target in zip(skills.SKILLS, self.skill_state['probs'])),
                    f'Unexpected first skill sample: {sample}')
            require(self.assist_prob == .2 and self.ppo_coef == .9, 'Wrong 15501 PPO or assistance')
            if self.is_main_process:
                self.save()
            dist.barrier()
            require((SAVE / f'model_{FIRST}.pt').is_file(), 'Missing first checkpoint')
            self.record('GAIN20_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, source_iteration=FIRST-1,
                                         branch=OUT.name, skill_probs=self.skill_state['probs'])
        metadata['skill_sampling'] = self.skill_state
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
                    and skills.restore(check['skill_sampling']) == self.skill_state
                    and meta['skill_probs'] == self.skill_state['probs'] and meta['branch'] == OUT.name
                    and meta['schedule'] == asdict(self.schedule) and meta['parent_sha'] == SOURCE_SHA
                    and meta['common_step_counter'] == self.env.common_step_counter
                    and len(opt) == 29 and {int(v['step']) for v in opt.values()} == {(i+1)*192},
                    'First save did not round-trip')
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('GAIN20_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
