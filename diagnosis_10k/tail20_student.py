"""Bounded extension: apply the final parent evaluation, then exactly one interval."""
from dataclasses import asdict
from pathlib import Path
import json
import hashlib
import math
import os
import torch
import torch.distributed as dist
from adaptive_schedule import Schedule
from adaptive_student import AdaptiveStudent
from phase_train import (SEED, STEPS, TEACHER, PhaseStats, check_inputs,
                         install_phase, require, validate_optimizer)
from vision_student import VisionStudent
import gain20_sampling as skills
from gain20_student import (limits, share_decision, unpack, next_decision,
                            SOURCE_SHA as EXPECTED_15500)
from tail20_gate import OUT, SOURCE as CONTROL, verified_sha, inspect_source

FIRST, LAST = 20001, 20500
SOURCE = CONTROL / 'train/model_20000.pt'
SAVE = OUT / 'train'


def restore_inputs(device, k=20000):
    """17000 is available for a CPU-only comparison with the parent training log."""
    require(k==20000 or (k==17000 and device=='cpu'), 'Wrong start')
    _, manifest = check_inputs()
    sha = verified_sha(k)
    if k == 20000:
        decision = json.loads((OUT / 'decision.json').read_text())
        require(decision.get('resume') is True and decision['parent_sha']==sha, 'No approval from gate')
        if dist.get_rank()==0:
            require(decision==json.loads(json.dumps(inspect_source())), 'Source changed after decision')
    file = CONTROL / f'train/model_{k}.pt'
    state = torch.load(file, map_location='cpu', weights_only=False)
    meta = state['adaptive_dual']
    require(state['iter']==state['iteration']==k and meta['parent_sha']==EXPECTED_15500
            and meta['source_iteration']==15500 and meta['branch']==CONTROL.name
            and meta['skill_probs']==state['skill_sampling']['probs']
            and state['num_teachers']==1 and state['teacher_loaded']==[True], 'Wrong source lineage')
    require(meta['common_step_counter']==(k+1)*STEPS+1 and meta['gate_seen']>0
            and all(meta[key].shape==(10875,) and torch.isfinite(meta[key]).all()
                    for key in ('gate_bin_sum','gate_bin_cnt')), 'Clock or gate state')
    opt = state['optimizer_state_dict']['state']
    require(len(opt)==29 and {int(v['step']) for v in opt.values()}=={(k+1)*192}, 'Adam step mismatch')
    prior = Schedule(**meta['schedule'])
    history = skills.restore(state['skill_sampling'])
    require(prior.ppo==state['ppo_coef']==.9 and history['last']==prior.last<k
            and tuple(prior.counts)==tuple(history['history'][-1]['successes']), 'Schedule mismatch')
    obj = None
    if dist.get_rank()==0:
        for idx in range(prior.last+500,k+1,500):
            obj = next_decision(prior,history,idx,root=CONTROL)
            prior,history = unpack(obj)
    schedule, sampling = unpack(share_decision(obj,device))
    require(schedule.last==sampling['last']==k and sampling['history'][-1]['sha']==sha
            and schedule.ppo==.9 and (k==17000 or schedule.tenths==0), 'Unexpected schedule')
    return manifest,meta,schedule,sampling,sha


class Tail20Student(AdaptiveStudent):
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
        _, meta, self.schedule, self.skill_state, self.parent_sha = restore_inputs(self.device)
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
        self.record('TAIL20_READY', teacher=str(TEACHER), parent_sha=self.parent_sha, rates=rates,
                    gate_seen=cmd._gate_seen, thresholds=limits(self.env), takeover=self.setup_takeover(),
                    schedule=asdict(self.schedule), sampling=self.skill_state)

    def learn(self, num_learning_iterations=None):
        require(self._schedule_ready and self.current_learning_iteration == FIRST, 'Resume incomplete')
        VisionStudent.learn(self, LAST-FIRST+1)
        dist.barrier()
        require(self.current_learning_iteration == LAST and (SAVE / f'model_{LAST}.pt').is_file(),
                'Wrong final checkpoint')
        self.record('TAIL20_DONE', updates=LAST-FIRST+1, sampling_last=self.skill_state['last'])

    def adjust_ppo_dagger_coeff(self, iteration):
        if not getattr(self,'_schedule_ready',False):
            return super().adjust_ppo_dagger_coeff(iteration)
        # The next validation is at LAST and cannot affect this interval.
        require(FIRST<=iteration<=LAST and self.schedule.last==self.skill_state['last']==FIRST-1,
                'Unexpected decision interval')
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
            require(self.assist_prob == 0 and self.ppo_coef == .9, 'Wrong 20001 PPO or assistance')
            if self.is_main_process:
                self.save()
            dist.barrier()
            require((SAVE / f'model_{FIRST}.pt').is_file(), 'Missing first checkpoint')
            self.record('TAIL20_FIRST_STEP', resets=sample, ppo=self.ppo_coef, assist=self.assist_prob,
                        clock=self.env.common_step_counter, losses=result, max_student_delta=delta.item(),
                        adam_steps=(i+1)*192, takeover=self.takeover_stats(clear=False))
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata['adaptive_dual'].update(parent_sha=self.parent_sha, source_iteration=FIRST-1,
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
                    and meta['schedule'] == asdict(self.schedule) and meta['parent_sha'] == self.parent_sha
                    and meta['common_step_counter'] == self.env.common_step_counter
                    and len(opt) == 29 and {int(v['step']) for v in opt.values()} == {(i+1)*192},
                    'First save did not round-trip')
        os.link(tmp, dest)
        tmp.unlink()
        self._saved = i
        self.record('TAIL20_SAVED', path=str(dest), sha=hashlib.sha256(dest.read_bytes()).hexdigest())
