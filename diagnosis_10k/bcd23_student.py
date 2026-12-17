"""500 updates from the 22500 vision student, with the actual control's delayed guidance."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import os

import torch
import torch.distributed as dist

from adaptive_schedule import Schedule
from adaptive_student import AdaptiveStudent
from phase_train import (SEED, STEPS, TEACHER, PhaseStats, check_inputs,
                         install_phase, require, validate_optimizer)
from vision_student import VisionStudent
import extend23_sampling as skills
from extend23_student import limits, next_decision, share_decision, unpack
from bcd23_sampler import install_bcd

ARM = os.environ['PHP_BCD23_ARM']
require(ARM in ('B', 'C', 'D'), 'Expected a treatment B, C or D')
CONTROL = skills.BRANCH
OUT = CONTROL.parent / f'bcd23_{ARM}'
SAVE = OUT / 'train'
FIRST, SWITCH, LAST = 22501, 22681, 23000
SOURCE = CONTROL / 'train/model_22500.pt'
SOURCE_SHA = '50df050746e1bb8ad9aeb936c6b5c8b739e1576e37426ba4b4ebb7c3edb0d992'
PARENT = '6dee17132e71a12137886eb7632daea5b1159a594a24f6d6f960998a452d6e9b'


def check_guidance(reply):
    """Only the information the control received at 22681 is used for these branches."""
    for rank in (0, 1):
        path = CONTROL / f'train/rank{rank}.jsonl'
        with path.open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['tag'] == 'GUIDANCE' and row['skill_last'] == FIRST-1:
                    break
            else:
                raise RuntimeError(f'Missing control guidance for rank {rank}')
        require(row['rank'] == rank and row['iteration'] == SWITCH
                and row['sampling'] == reply['skills'] and row['schedule'] == reply['schedule']
                and row['low'] == reply['low'], 'Control guidance has changed')


def restore_inputs(device):
    """Load the actual pending state, validate the 22500 report, defer applying it."""
    _, manifest = check_inputs()
    require(SOURCE.resolve() == SOURCE and hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
            'Unexpected 22500 checkpoint')
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter'] == state['iteration'] == FIRST-1 and meta['parent_sha'] == PARENT
            and meta['source_iteration'] == 20500 and meta['branch'] == CONTROL.name
            and meta['skill_probs'] == state['skill_sampling']['probs']
            and state['num_teachers'] == 1 and state['teacher_loaded'] == [True], 'Wrong lineage')
    require(meta['common_step_counter'] == FIRST*STEPS+1 and meta['gate_seen'] == 1358458434
            and all(meta[k].shape == (10875,) and torch.isfinite(meta[k]).all()
                    for k in ('gate_bin_sum', 'gate_bin_cnt')), 'Wrong control clock or gates')
    opt = state['optimizer_state_dict']['state']
    require(len(opt) == 29 and {int(v['step']) for v in opt.values()} == {FIRST*192}, 'Wrong optimizer')
    prior = Schedule(**meta['schedule'])
    history = skills.restore(state['skill_sampling'])
    require(prior.last == history['last'] == 22000 and prior.ppo == state['ppo_coef'] == .9
            and prior.tenths == 0 and tuple(prior.counts) == (281,166,178,94,97), 'Bad initial decision')
    obj = None
    if dist.get_rank() == 0:
        obj = next_decision(prior, history, FIRST-1, root=CONTROL)
    reply = share_decision(obj, device)
    check_guidance(reply)
    schedule, sampling = unpack(reply)
    require(schedule.last == sampling['last'] == FIRST-1 and sampling['history'][-1]['sha'] == SOURCE_SHA
            and schedule.counts == (282,167,177,100,100) and schedule.ppo == .9 and schedule.tenths == 0
            and sampling['previous'] == meta['skill_probs'], 'Unexpected pending decision')
    return manifest, meta, prior, history, reply


class BCD23Student(AdaptiveStudent):
    def record(self, tag, **fields):
        rank = dist.get_rank()
        event = dict(tag=tag, arm=ARM, rank=rank, iteration=self.current_learning_iteration, **fields)
        if hasattr(self, 'skill_state'):
            event.update(skill_probs=self.skill_state['probs'], skill_last=self.skill_state['last'])
        if tag == 'ADAPTIVE_STEP':
            event['sampler'] = self.bcd_stats(clear=True)
        line = json.dumps(event, allow_nan=False)
        with (SAVE / f'rank{rank}.jsonl').open('a') as stream:
            print(line, file=stream)
        print(tag, line, flush=True)

    def load_teacher(self, paths):
        require(self.is_multi_gpu and dist.get_world_size() == 2 and self.env.num_envs == 4096,
                'Expected two ranks and 4096 environments each')
        _, meta, self.schedule, self.skill_state, self.pending = restore_inputs(self.device)
        self.load(str(SOURCE))
        require(self.current_learning_iteration == FIRST-1 and self.ppo_coef == self.schedule.ppo,
                'Student load failed')
        rates = validate_optimizer(self, FIRST*192)
        VisionStudent.load_teacher(self, [str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        self.set_probs = skills.install_sampler(cmd, self.skill_state['probs'])
        self.bcd_stats = install_bcd(cmd, ARM, SEED + dist.get_rank())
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
        self.record('BCD23_READY', teacher=str(TEACHER), parent_sha=SOURCE_SHA, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), sampling=self.skill_state)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        require(self.pending is None and self.skill_state['last'] == FIRST-1, 'Missing 22500 decision')
        self.record('BCD23_DONE', updates=LAST-FIRST+1, sampling_last=self.skill_state['last'])

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self, '_schedule_ready', False):
            return super().adjust_ppo_dagger_coeff(iteration)
        require(FIRST <= iteration <= LAST, 'Iteration outside B/C/D trial')
        if iteration == SWITCH and self.pending is not None:
            require(self.skill_state['last'] == self.schedule.last == 22000, 'Premature guidance')
            reply, self.pending = self.pending, None
            self.schedule, self.skill_state = unpack(reply)
            self.set_probs(self.skill_state['probs'])
            self.record('GUIDANCE', schedule=asdict(self.schedule), sampling=self.skill_state,
                        reason=reply['reason'], low=reply['low'])
        due = FIRST-1 if iteration >= SWITCH else 22000
        require(self.skill_state['last'] == self.schedule.last == due, 'Wrong guidance clock')
        if iteration >= SWITCH:
            self.schedule.advance()
        self.assist_prob = self.schedule.tenths / 10
        self.ppo_coef = self.schedule.ppo
        require(self.assist_prob == 0 and self.ppo_coef == .9, 'Control coefficients changed')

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
            require(self.assist_prob == 0 and self.ppo_coef == .9, 'Wrong 22501 PPO or assistance')
            if self.is_main_process:
                self.save()
            dist.barrier()
            require((SAVE / f'model_{FIRST}.pt').is_file(), 'Missing first checkpoint')
            self.record('BCD23_FIRST_STEP', resets=sample, sampler=self.bcd_stats(clear=False), ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=SOURCE_SHA, source_iteration=FIRST-1,
                                         branch=OUT.name, skill_probs=self.skill_state['probs'],
                                         bcd_arm=ARM, guidance_iteration=SWITCH)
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
        self.record('BCD23_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
