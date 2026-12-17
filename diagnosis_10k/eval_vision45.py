"""Evaluate frozen PHP depth students in parallel at fixed tracking thresholds."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment, setup_simulator_imports
from rented_student import ClipView, initial_observation
from vision_student import SKILLS, VisionStudent, configuration

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'diagnosis_10k/vision45'


def setup(steps, *, yaw_limit_deg=45):
    if yaw_limit_deg not in (20, 45):
        raise ValueError(yaw_limit_deg)
    cache = BASE / ('eval20' if yaw_limit_deg == 20 else 'eval') / 'cache'
    assets = json.loads((cache / 'layouts.json').read_text())
    assert assets['split'] == 'eval' and assets['seed'] == 2026121202
    assert assets['yaw_limit_deg'] == yaw_limit_deg
    if yaw_limit_deg == 20:
        from phase_eval_yaw import check_eval_yaw_cache
        selected, digest = check_eval_yaw_cache()
        if selected != cache / 'preprocessed.json' or digest != assets['collision_sha256']:
            raise ValueError('Wrong paired evaluation mesh')
    assert hashlib.sha256((cache / 'collision.obj').read_bytes()).hexdigest() == assets['collision_sha256']
    assert len(assets['layouts']) == 888 and tuple(assets['groups']) == SKILLS
    args = argparse.Namespace(manifest=cache / 'preprocessed.json', root=cache.parent,
          iterations=30000, save_interval=500, num_mini_batches=96, seed=37,
          num_envs=len(steps)*len(assets['layouts']), label='paired_eval',
          teacher=ROOT / 'training/teacher_019000.ts')
    cfg = configuration(args)
    term = cfg.command.setup_terms['motion_command']
    motion = term.params['motion_config']
    term.params['motion_config'] = replace(motion, noise_to_initial_pose=replace(
        motion.noise_to_initial_pose, overall_noise_scale=0.))
    cfg = replace(cfg, curriculum=replace(cfg.curriculum, step_terms={}, reset_terms={}),
        randomization=replace(cfg.randomization, setup_terms={}, step_terms={}, reset_terms={}),
        observation=replace(cfg.observation, groups={k:replace(g, enable_noise=False)
                            for k,g in cfg.observation.groups.items()}),
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config,
            sim=replace(cfg.simulator.config.sim, max_episode_length_s=120.))))
    setup_simulator_imports(cfg)
    return cfg, assets


def load_models(env, cfg, steps, out):
    # Build the PHP actor once; each copy gets its own observation normalizers.
    import copy
    algo = VisionStudent(device=env.device, env=env, config=cfg.algo.config,
                         log_dir=str(out), multi_gpu_cfg=None)
    algo.num_teachers = 1
    algo.setup()
    policies, hashes = [], {}
    for step in steps:
        path, = (BASE / 'train/outputs/student19_dual').rglob(f'model_{step:05d}.pt')
        state = torch.load(path, map_location=env.device, weights_only=False)
        assert state['iter'] == step
        algo.policy.load_training_state_dict(state['model_state_dict'])
        algo._eval_mode()
        policies.append(copy.deepcopy(algo.policy).eval())
        hashes[step] = hashlib.sha256(path.read_bytes()).hexdigest()
        print('LOADED', step, hashes[step], flush=True)
    return policies, hashes


@torch.no_grad()
def run(env, cfg, assets, steps, out):
    models, hashes = load_models(env, cfg, steps, out)
    env.set_is_evaluating()
    cmd = env.command_manager.get_state('motion_command')
    cmd.motion = ClipView(cmd.motion)
    rows = assets['layouts']
    n = len(rows)
    assert cmd.motion.num_motions == n and env.num_envs == n * len(steps)
    assert cmd.motion.motion_start_idx.tolist() == [row['start'] for row in rows]
    assert cmd.motion.motion_end_idx.tolist() == [row['end_exclusive'] for row in rows]
    assert abs(env.dt-.02) < 1e-6 and cmd.motion_cfg.resample_on_motion_end
    slots = torch.arange(n, device=env.device).repeat(len(steps))
    starts = cmd.motion.motion_start_idx[slots]
    duration = cmd.motion.motion_end_idx[slots] - starts
    status = torch.full_like(slots, -1)
    ticks = torch.zeros_like(slots)
    errors = torch.zeros_like(slots, dtype=torch.float32)
    obs = initial_observation(env, cmd, slots)
    assert torch.equal(cmd.time_steps, starts+1), 'Initial reset changed clip'
    roots = env.simulator.robot_root_states[:, :13].view(len(steps), n, 13)
    init_diff = (roots-roots[:1]).abs().max().item()
    assert init_diff < 0.005, init_diff
    check, advance = env._check_termination, cmd.step
    def check_end():
        check()
        active = status < 0
        ticks.add_(active)
        errors.add_((cmd.ref_pos_w - cmd.robot_ref_pos_w).norm(dim=-1)*active)
        status[active & env.termination_manager.terminated.bool()] = 0
        status[(status<0) & env.termination_manager.time_outs.bool()] = 2
    def check_motion():
        advance()
        status[(status<0) & cmd.motion_end_reset.bool()] = 1
    env._check_termination, cmd.step = check_end, check_motion
    try:
        for t in range(int(duration.max())+3):
            actor = obs['actor_obs']
            depth = obs['depth_camera']['depth_cam']
            if t == 0:
                print('OBS', actor.shape, depth.shape, 'initial diff', init_diff, flush=True)
                assert depth.flatten(1).std(1).mean() > .001
            actions = torch.cat([model.act_inference({'actor_obs':a, 'depth_obs':d})
                                 for model,a,d in zip(models, actor.split(n),depth.split(n))])
            assert actions.shape == (env.num_envs, 29) and actions.isfinite().all()
            obs, _, _, _ = env.step({'actions':actions})
            if t % 200 == 0:
                print('FRAME', t, 'running', (status<0).view(-1,n).sum(1).tolist(), flush=True)
            if (status>=0).all():
                break
    finally:
        env._check_termination, cmd.step = check, advance
    assert ((status==0)|(status==1)).all(), 'Unexpected timeout or incomplete slot'
    assert (ticks[status==1] == duration[status==1]-2).all(), 'Early completion / cross-clip reset'
    cases = []
    for i,(s,k,f,err) in enumerate(zip(status.tolist(),ticks.tolist(),duration.tolist(),errors.tolist())):
        row = rows[i%n]
        cases.append(dict(iteration=steps[i//n], slot=row['slot'], clip=row['clip'], group=row['group'],
              variant=row['variant'], outcome=s, steps=k, max_steps=f-2, mean_torso_error_m=err/max(k,1)))
    result = dict(steps=steps, hashes=hashes, seed=assets['seed'], mesh=assets['collision_sha256'],
                  dt=env.dt, initial_max_diff=init_diff, thresholds=cfg.termination.terms['bad_tracking'].params,
                  protocol='Isaac; deterministic student; heldout layout; no added push; strict termination', cases=cases)
    name = out / ('eval_'+'_'.join(map(str,steps))+'.json')
    name.with_suffix('.partial').write_text(json.dumps(result,allow_nan=False))
    name.with_suffix('.partial').replace(name)
    for step in steps:
        counts = [sum(c['outcome'] for c in cases if c['iteration']==step and c['group']==g) for g in SKILLS]
        print('STUDENT_SCORE', step, counts, sum(counts), flush=True)


if __name__ == '__main__':
    steps = list(map(int,sys.argv[1:])) or [2000,4000]
    sys.argv = sys.argv[:1]
    torch.set_num_threads(3)
    out = BASE / 'eval'
    cfg, assets = setup(steps)
    try:
        env, device, app = setup_simulation_environment(cfg)
        run(env, cfg, assets, steps, out)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)
