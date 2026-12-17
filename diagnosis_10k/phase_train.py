"""Run one independent student ablation from the 5500 checkpoint (A through G)."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import traceback

# Use the device allocation set by the caller.

import torch

from phase_reset_ab import COLLISION, LOW, RAW, SLOTS, install_phase
from vision_student import VisionStudent, configuration


HERE = Path(__file__).resolve().parent
BASE = HERE / 'vision45'
TEACHER = HERE.parent / 'training/teacher_019000.ts'
TEACHER_SHA = 'bda9ac3bf135ab9aede0c817fb86541545c75492c04e3fd2e201da3f282b71ec'
STUDENT_SHA = '63d87e7512f185efd295cecff8d3a643184e0f3f0f52a693ac38a10871357549'
SEED, START, STOP, ENVS, STEPS, BATCHES = 37, 5501, 6000, 1024, 24, 12
PERIOD = 50
E_END = 15_000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_inputs():
    ckpt, = (BASE / 'train/outputs/student19_dual').rglob('model_05500.pt')
    cache = BASE / 'train/cache'
    manifest = cache / 'preprocessed.json'
    assets = json.loads(manifest.read_text())
    for path, sha in ((ckpt, STUDENT_SHA), (TEACHER, TEACHER_SHA), (cache / 'collision.obj', COLLISION)):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f'Wrong input: {path}')
    for key, path in [('collision', cache/'collision.obj'), ('depth', cache/'depth.npz'), ('motion', BASE/'motions.npz')]:
        require((cache / assets[key]).samefile(path), f'Wrong training {key}')
    return ckpt, manifest


def thresholds(env):
    term = env.termination_manager._term_instances['bad_tracking']
    factor = 1. + (env.common_step_counter - 24_000) / 216_000
    values = [float(term.bad_ref_pos_threshold), float(term.bad_ref_ori_threshold),
              float(term.bad_motion_body_pos_threshold)]
    for value, base in zip(values, (.5, .8, .5)):
        require(math.isclose(value, base * factor, abs_tol=1e-5), f'Wrong live thresholds: {values}')
    return values


def validate_optimizer(algo, expected_steps):
    opt = algo.optimizer
    rates = [float(g['lr']) for g in opt.param_groups]
    require([len(g['params']) for g in opt.param_groups] == [12, 8, 8, 1] and len(opt.state) == 29,
            'Optimizer state did not restore')
    require(all(math.isclose(lr, algo.learning_rate, rel_tol=1e-5) for lr in rates), f'LR mismatch: {rates}')
    require({int(s['step']) for s in opt.state.values()} == {expected_steps}, 'Wrong Adam step count')
    return rates


class PhaseStats:
    """Queries at the reference clock, before env.step. No simulated contact assumption."""
    names = ('approach', 'support', 'push', 'lift', 'follow')

    def __init__(self, cmd):
        ends = cmd.motion.motion_ends.flatten().nonzero().flatten() + 1
        self.ends = ends
        self.anchor = torch.cat((ends.new_zeros(1), ends[:-1]))
        self.anchor[list(SLOTS)] += ends.new_tensor(RAW)
        self.cuts = ends.new_tensor([-25, 0, 15, 30, 55, 75])
        self.sums = torch.zeros((3, len(self.names) + 2), device=ends.device, dtype=torch.float64)

    def add(self, cmd, mean, labels):
        ts = cmd.time_steps
        slots = torch.searchsorted(self.ends, ts, right=True)
        offset = ts - self.anchor[slots]
        low = cmd.motion.motion_idxs.flatten()[ts] == LOW
        idx = torch.bucketize(offset, self.cuts, right=True)
        valid = low & labels.ne(0.).any(-1)
        abs_error = (mean - labels).abs().mean(-1)
        stats = torch.stack((low, valid, abs_error * valid))
        self.sums.scatter_add_(1, idx.expand(3, -1), stats.double())

    def report(self):
        data = self.sums[:, 1:-1].T.tolist()
        self.sums.zero_()
        cuts = self.cuts.tolist()
        return {name: dict(frames=[a,b], queries=int(n), valid=int(k),
                           valid_rate=k/n if n else None, action_mae=error/k if k else None)
                for name, a, b, (n, k, error) in zip(self.names, cuts, cuts[1:], data)}


class PhaseStudent(VisionStudent):
    def record(self, tag, **values):
        entry = dict(tag=tag, arm=self.arm, iteration=self.current_learning_iteration, **values)
        line = json.dumps(entry, allow_nan=False)
        with (Path(self.log_dir) / 'phase.jsonl').open('a') as stream:
            print(line, file=stream)
        print(tag, line, flush=True)

    def restore(self, checkpoint, arm):
        self.arm = arm
        self.load(str(checkpoint))
        require(self.current_learning_iteration == START-1 and math.isclose(self.ppo_coef, .55)
                and math.isclose(self.learning_rate, 1e-5, rel_tol=1e-5), 'Unexpected source checkpoint')
        rates = validate_optimizer(self, START * 96 * 2)
        self.load_teacher([str(TEACHER)])
        cmd = self.unified_teacher.cmd.command
        self.phase = install_phase(cmd, 'raw', 'B' if arm == 'B' else 'A', SEED)
        self.windows = PhaseStats(cmd)
        # Source has neither env state nor a PPO residual table. Resume both
        # absolute clocks and rebuild the residual table identically in A and B.
        require(cmd._gate_seen == 0 and cmd._gate_warmup == 500000 and cmd._gate_adaptive > 0
                and cmd._adaptive_gate_table() is None and (cmd.ppo_gate == 1).all().item(),
                'Expected an enabled, cold PHP gate')
        self.current_learning_iteration = START
        self.env.common_step_counter = START * STEPS
        self.env.curriculum_manager.get_term('relax_termination').step()
        self.adjust_ppo_dagger_coeff(START)
        self._set_std_lr_from_ppo_coef()
        self.ramp_end = E_END if arm == 'E' else 10_000
        require(math.isclose(self.ppo_coef, START / self.ramp_end), 'PPO schedule reset')
        if arm == 'E':
            self.mix = torch.zeros(6, device=self.device, dtype=torch.float64)
        self.record('PHASE_READY', checkpoint=str(checkpoint), student_sha=STUDENT_SHA,
                    teacher_sha=TEACHER_SHA, mesh=self.train_mesh, seed=SEED, envs=ENVS, steps=STEPS,
                    yaw_limit_deg=20 if arm == 'G' else 45,
                    minibatches=BATCHES, samples_per_batch=ENVS*STEPS//BATCHES, epochs=2,
                    end=STOP, dagger_end_epoch=self.ramp_end, gate='cold_both_arms', warmup=cmd._gate_warmup, lr_groups=rates,
                    ppo_coef=self.ppo_coef, clock=self.env.common_step_counter,
                    thresholds=thresholds(self.env), anchors='raw', window='[start,end) at 50Hz')

    def _update_ppo_gate_stats(self, student_mean, teacher_actions):
        self.windows.add(self.unified_teacher.cmd.command, student_mean, teacher_actions)
        super()._update_ppo_gate_stats(student_mean, teacher_actions)

    def _update_step(self, mini_batch):
        if self.arm == 'E':
            gate = mini_batch['ppo_gate'].detach().flatten()
            valid = mini_batch['teacher_actions'].detach().ne(0).any(-1)
            coef = gate * self.ppo_coef
            self.mix.add_(torch.stack((gate.new_ones(()), gate.new_full((), gate.numel()),
                                       valid.sum(), coef.sum(), (coef*valid).sum(),
                                       ((1-coef)*self.config.dagger_loss_coef*valid).sum())))
        return super()._update_step(mini_batch)

    def _training_step(self):
        i = self.current_learning_iteration
        if i == START or i % PERIOD == 0:
            require(self.env.common_step_counter == (i+1)*STEPS + 1, 'Control clock mismatch')
            require(math.isclose(self.ppo_coef, i/self.ramp_end), 'PPO clock mismatch')
            limits = thresholds(self.env)
        result = super()._training_step()
        if self.arm == 'E' and (i == START or i % PERIOD == 0):
            batches, n, valid, ppo, ppo_valid, imitation = self.mix.tolist()
            count = 1 if i == START else PERIOD
            require(batches == count*BATCHES*2 and n == count*ENVS*STEPS*2 and 0 < valid <= n
                    and 0 < ppo/n <= self.ppo_coef + 1e-5 and imitation > 0, 'Bad E mix')
            self.record('E_STATS', optimizer_steps=int(batches), presentations=int(n), valid=int(valid),
                        ppo_base=self.ppo_coef, ppo_mean=ppo/n, ppo_valid=ppo_valid/valid,
                        imitation_valid=imitation/valid)
            if i != START:
                self.mix.zero_()
        if self.arm in ('C','D') and (i == START or i % PERIOD == 0):
            self.record('CD_STATS', **self.treatment_stats(clear=i != START))
        if self.arm == 'F' and (i == START or i % PERIOD == 0):
            self.record('F_STATS', **self.takeover_stats(clear=i != START))
        if i % PERIOD == 0:
            cmd = self.unified_teacher.cmd.command
            reset = self.phase(clear=True)
            n = reset['low']
            require(n > 0 and ((self.arm in ('A','C','D','E','F','G') and reset['selected'] == 0
                                and reset['actual_window'] == reset['original_window'])
                               or (self.arm == 'B' and .4 < reset['selected']/n < .6
                                   and reset['actual_window'] >= reset['selected'])), 'Wrong reset treatment')
            table = cmd._adaptive_gate_table()
            require(table is not None and torch.isfinite(table).all().item(), 'Gate did not warm up')
            rates = validate_optimizer(self, START*96*2 + (i-START+1)*BATCHES*2)
            self.record('PHASE_STATS', begin=i-PERIOD+1, resets=reset, low_phase=self.windows.report(),
                        clock=self.env.common_step_counter, thresholds=limits, lr_groups=rates,
                        ppo_coef=self.ppo_coef, gate_seen=cmd._gate_seen, gate_table_mean=table.mean().item())
        return result

    def _checkpoint_metadata(self, iteration=None):
        metadata = super()._checkpoint_metadata(iteration=iteration)
        cmd = self.unified_teacher.cmd.command
        metadata['phase_ab'] = dict(arm=self.arm, seed=SEED, common_step_counter=self.env.common_step_counter,
                                    train_mesh=self.train_mesh, gate_seen=cmd._gate_seen, gate_bin_sum=cmd._gate_bin_sum,
                                    gate_bin_cnt=cmd._gate_bin_cnt, parent_sha=STUDENT_SHA)
        return metadata

    def save(self, path=None, name='last.ckpt'):
        # Holosoma also calls save at loop exit when STOP is a save boundary.
        i = self.current_learning_iteration
        dest = Path(self.log_dir) / f'model_{i:05d}.pt'
        require(i in (5750, STOP) and Path(path) == dest, 'Unexpected save destination')
        if getattr(self, '_saved', None) == i:
            return
        partial = dest.with_suffix('.partial')
        require(not dest.exists() and not partial.exists(), 'Refusing to replace an existing checkpoint')
        super().save(str(partial))
        partial.rename(dest)
        self._saved = i
        self.record('PHASE_SAVED', path=str(dest), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('A', 'B', 'C', 'D', 'E', 'F', 'G'))
    arm = parser.parse_args().arm
    sys.argv = sys.argv[:1]
    require(int(os.environ.get('WORLD_SIZE', 1)) == 1 and torch.cuda.device_count() == 1,
            'Expose exactly one assigned GPU')
    torch.set_num_threads(3)
    ckpt, manifest = check_inputs()
    train_mesh = COLLISION
    if arm == 'G':
        from phase_yaw import check_yaw_cache
        manifest, train_mesh = check_yaw_cache()
        require(train_mesh == '1dd6544e07f072b32ac26f5d1c9f4be76ec9ef9db9c94addf97052f841b02675',
                'G terrain changed after validation')
    root = BASE / 'phase_ab' / arm
    out = root / 'train'
    out.mkdir(parents=True, exist_ok=False)
    kit = shlex.split(os.environ['PHP_KIT_ARGS'])
    cache = out / 'kit'
    cache.mkdir()
    kit[kit.index('--portable-root')+1] = str(cache)
    os.environ['PHP_KIT_ARGS'] = shlex.join([*kit, f'--/log/file={cache}/isaac.log'])
    args = argparse.Namespace(manifest=manifest, root=root, iterations=STOP+1, save_interval=250,
                              num_mini_batches=BATCHES, seed=SEED, num_envs=ENVS,
                              label=f'phase_{arm}', teacher=TEACHER)
    cfg = configuration(args)
    if arm == 'E':
        base = cfg.algo.config
        require((base.ppo_start_epoch, base.dagger_end_epoch, base.dagger_loss_coef) == (0, 10000, 10.),
                'Unexpected PHP mix')
        cfg = replace(cfg, algo=replace(cfg.algo, config=replace(base, dagger_end_epoch=E_END)))
    opt = cfg.algo.config
    require((opt.num_learning_epochs, opt.num_steps_per_env, opt.num_mini_batches,
             opt.distillation_warmup_steps) == (2, STEPS, BATCHES, 0), 'Unexpected PHP schedule')
    from holosoma.utils.sim_utils import setup_simulation_environment, close_simulation_app
    env, device, app = setup_simulation_environment(cfg)
    try:
        require(env.num_envs == ENVS, 'Wrong environment count')
        cls = PhaseStudent
        if arm in ('C','D'):
            from phase_cd_loss import PhaseLossMixin
            class CDStudent(PhaseLossMixin, PhaseStudent):
                pass
            cls = CDStudent
        elif arm == 'F':
            from phase_f_loss import FTakeoverMixin
            class FStudent(FTakeoverMixin, PhaseStudent):
                pass
            cls = FStudent
        algo = cls(device=device, env=env, config=opt, log_dir=str(out), multi_gpu_cfg=None)
        algo.num_teachers = 1
        algo.setup()
        algo.attach_checkpoint_metadata(cfg)
        algo.train_mesh = train_mesh
        algo.restore(ckpt, arm)
        if arm == 'F':
            algo.record('F_READY', **algo.setup_takeover())
        if arm in ('C','D'):
            info = algo.setup_treatment(arm, root/'demo.npz' if arm == 'D' else None)
            algo.record('CD_READY', **info)
        algo.learn(STOP-START+1)
        require(algo._saved == STOP and (out/'model_05750.pt').is_file(), 'Missing output checkpoint')
        algo.record('PHASE_DONE', updates=STOP-START+1, transitions=(STOP-START+1)*STEPS*ENVS)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)


if __name__ == '__main__':
    main()
