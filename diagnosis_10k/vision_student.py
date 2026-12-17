"""Isaac PHP depth student. Use the same prepared meshes for all ranks and modes.

Put upstream_teacher, the pinned PHP and Holosoma packages and PartyMimic on
PYTHONPATH. The data manifest contains motion (merged NPZ with vel_cmd,
motion_ends, motion_idxs), collision (OBJ), and depth (Warp NPZ) paths.
"""
import argparse
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import traceback

import torch

from student_query import UnifiedTeacherDistillation


SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Teacher-driven rollout, no optimizer steps')
    mode.add_argument('--train', action='store_true', help='Official PHP DAgger + PPO')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--manifest', type=Path, help='Default: ROOT/cache/preprocessed.json')
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--label', default='vision_student')
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--num-envs', type=int, help='Total across all processes')
    parser.add_argument('--steps', type=int, default=100, help='Control steps in --check')
    parser.add_argument('--iterations', type=int, default=30000)
    parser.add_argument('--save-interval', type=int, default=500)
    parser.add_argument('--num-mini-batches', type=int, default=96)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.teacher = args.teacher.resolve(strict=True)
    args.manifest = (args.manifest or args.root / 'cache/preprocessed.json').resolve(strict=True)
    if args.num_envs is None:
        args.num_envs = 64 if args.check else 2048
    world = int(os.environ.get('WORLD_SIZE', 1))
    if args.check and world != 1:
        parser.error('--check uses one process; use torchrun only for --train')
    if min(args.steps, args.num_envs, args.iterations, args.num_mini_batches, args.save_interval, world) < 1:
        parser.error('Steps, counts, intervals and world size must be positive')
    if args.num_envs % world or (args.train and (args.num_envs // world * 24) % args.num_mini_batches):
        parser.error('Split environments equally, and tile each local 24-step rollout into full minibatches')
    if not args.label or args.label in ('.', '..') or Path(args.label).name != args.label:
        parser.error('--label must be a directory name')
    return args


def configuration(args):
    from holosoma.config_types.terrain import MeshType
    from holosoma.config_values.logger import disabled
    from wbt_training.config_values.experiment import g1_wbt_terrain_warp_distill_finetune
    from wbt_training.utils.isaacsim_clock import use_php_isaacsim

    assets = json.loads(args.manifest.read_text())
    files = {k: str((args.manifest.parent / assets[k]).resolve(strict=True))
             for k in ('motion', 'collision', 'depth')}
    cfg = use_php_isaacsim(copy.deepcopy(g1_wbt_terrain_warp_distill_finetune))
    command = cfg.command.setup_terms['motion_command']
    command.params['motion_config'] = replace(command.params['motion_config'], motion_file=files['motion'])
    depth = cfg.observation.groups['depth_camera'].terms['depth_cam']
    depth.params.update(terrain_mesh_vertices=files['depth'], terrain_mesh_faces=files['depth'])
    terrain = replace(cfg.terrain.terrain_term, mesh_type=MeshType.LOAD_OBJ,
                      obj_file_path=files['collision'], num_rows=1, num_cols=1)
    options = replace(cfg.algo.config, num_learning_iterations=args.iterations,
                      save_interval=args.save_interval, num_mini_batches=args.num_mini_batches,
                      distillation_warmup_steps=0)
    return replace(cfg, terrain=replace(cfg.terrain, terrain_term=terrain),
                   scene=replace(cfg.scene, env_spacing=0.),
                   training=replace(cfg.training, project='PHP-PartyMimic-vision', name=args.label,
                                    seed=args.seed, num_envs=args.num_envs, headless=True,
                                    teacher_checkpoint=str(args.teacher), preprocess_hook=None,
                                    export_onnx=False),
                   algo=replace(cfg.algo, _target_='vision_student.VisionStudent', config=options),
                   logger=replace(disabled, base_dir=str(args.root / 'outputs' / args.label)))


class TeacherCommand:
    """The PHP sampler stores a skill in motion_ids, not the source clip ID.

    Keep PHP's single-file loader intact. Only the teacher sees clip boundaries,
    so its ten future frames never spill into the next reference or layout.
    """
    def __init__(self, cmd):
        from types import SimpleNamespace

        self.command = cmd
        m = cmd.motion
        ends = m.motion_ends.flatten().nonzero().flatten() + 1
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        if not ends.numel() or ends[-1].item() != m.time_step_total or (ends - starts < 2).any():
            raise ValueError('Incomplete reference clip boundaries')
        skills = m.motion_idxs.flatten()
        if not cmd._expert_balancing_active() or cmd.motion_cfg.use_adaptive_timesteps_sampler:
            raise ValueError('Expected PHP balanced reset sampling, without adaptive teacher timesteps')
        if not torch.equal(skills.unique(), torch.arange(5, device=skills.device)):
            raise ValueError('Expected motion_idxs with the five skill IDs 0..4')
        if ((skills[1:] != skills[:-1]) & ~m.motion_ends.flatten()[:-1]).any():
            raise ValueError('Skill ID changed inside a reference clip')
        # Source clips are contiguous within the merged, already translated NPZ.
        self.motion = SimpleNamespace(motion_end_idx=ends, _body_pos_w=m._body_pos_w,
                                      _body_quat_w=m._body_quat_w, _body_lin_vel_w=m._body_lin_vel_w,
                                      _body_ang_vel_w=m._body_ang_vel_w, get_joint_pos=m.get_joint_pos,
                                      get_joint_vel=m.get_joint_vel)
        self.clip_ids = torch.searchsorted(ends, torch.arange(m.time_step_total, device=ends.device), right=True)
        self.clip_counts = torch.bincount(skills[starts], minlength=5).tolist()

    @property
    def motion_ids(self):
        return self.clip_ids[self.command.time_steps]

    def __getattr__(self, name):
        return getattr(self.command, name)


class VisionStudent(UnifiedTeacherDistillation):
    def load_teacher(self, paths):
        super().load_teacher(paths)
        teacher = self.unified_teacher
        teacher.cmd = TeacherCommand(teacher.cmd)
        teacher.actor.eval()
        for parameter in teacher.actor.parameters():
            parameter.requires_grad_(False)
        env = self.env
        device = env.simulator.dof_pos.device
        if device.type != 'cuda' or any(p.device != device for p in teacher.actor.parameters()):
            raise RuntimeError('Teacher and Isaac must use the same GPU')
        if abs(env.dt - .02) > 1e-6 or not torch.allclose(env.action_scales, torch.ones_like(env.action_scales)):
            raise ValueError('Expected 50 Hz, unit joint action scales')
        if teacher.actor.scan_points_xy.shape != (289, 2) or self.actor_obs_dim != 108:
            raise ValueError('Expected 289 teacher rays and 93 proprio + 15 command values')
        # The per-environment defaults include simulated joint calibration noise.
        nominal = env.default_dof_pos_base[0, teacher.to_party]
        if not torch.allclose(teacher.actor.ref_q0.flatten(), nominal, atol=1e-5):
            raise ValueError('Teacher and PHP joint defaults disagree')
        # PHP uses motion_idxs to sample five groups even though the one frozen
        # teacher supplies all valid labels. Avoid end-frame starts, which PHP
        # otherwise advances into the next clip and potentially another skill.
        cmd = teacher.cmd.command
        cmd._build_expert_pools()
        cmd._expert_frame_pools = [p[~cmd.motion.motion_ends[p]] for p in cmd._expert_frame_pools]
        cmd._expert_pool_lengths = torch.tensor([p.numel() for p in cmd._expert_frame_pools], device=device)
        if cmd._expert_pool_lengths.numel() != 5 or (cmd._expert_pool_lengths == 0).any():
            raise ValueError('Missing skill frame pool')
        self.counts = torch.zeros(3, 5, dtype=torch.long, device=device)
        self.bad_label = torch.zeros((), dtype=torch.bool, device=device)
        query = self.policy.teacher_act
        column = self.policy.routing_column

        @torch.no_grad()
        def labels(obs, teacher_idx=None):
            action = query(obs, teacher_idx)
            route = obs[:, column]
            valid = route >= 0
            skill = cmd.motion.motion_idxs[cmd.time_steps].flatten()
            reset = (env.episode_length_buf <= 1) | cmd.motion_end_reset.bool()
            increments = torch.stack((torch.ones_like(skill), valid.long(), reset.long()))
            self.counts.scatter_add_(1, skill.expand(3, -1), increments)
            self.bad_label.logical_or_(~torch.isfinite(action).all() | ((route != skill) & valid).any()
                                       | ((action != 0.).any(dim=-1) != valid).any())
            return action

        self.policy.teacher_act = labels
        print('VISION_TEACHER_READY', json.dumps({'rank': os.environ.get('RANK', '0'), 'device': str(device),
              'environments': env.num_envs, 'groups': SKILLS, 'clips': teacher.cmd.clip_counts,
              'pool_frames': cmd._expert_pool_lengths.tolist()}), flush=True)

    def statistics(self):
        if self.bad_label.item():
            raise RuntimeError('Invalid label, route mismatch, or incorrect lost-expert mask')
        seen, valid, starts = self.counts.tolist()
        return {name: {'queries': n, 'valid': k, 'valid_fraction': k / n if n else None,
                       'near_reset': count} for name, n, k, count in zip(SKILLS, seen, valid, starts)}

    def _training_step(self):
        result = super()._training_step()
        i = self.current_learning_iteration
        if i < 5 or i % 50 == 0:
            if not all(math.isfinite(v) for v in result.values()):
                raise RuntimeError(f'Non-finite losses: {result}')
            print('VISION_UPDATE', json.dumps({'rank': os.environ.get('RANK', '0'), 'iteration': i,
                  'labels': self.statistics(), 'losses': result,
                  'peak_reserved_mib': round(torch.cuda.max_memory_reserved() / 2**20)}), flush=True)
            self.counts.zero_()
        return result

    def save(self, path=None, name='last.ckpt'):
        # As in rented_student: defer optional ONNX export until model selection.
        from holosoma.agents.distillation_ppo.distillation_ppo import DistillationPPO
        DistillationPPO.save(self, path=path, name=name)


def check(cfg, args):
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
    out = args.root / 'outputs' / args.label
    out.mkdir(parents=True, exist_ok=True)
    env, device, app = setup_simulation_environment(cfg)
    try:
        algo = VisionStudent(device=device, env=env, config=cfg.algo.config,
                             log_dir=str(out), multi_gpu_cfg=None)
        algo.num_teachers = 1
        algo.setup()
        algo.load_teacher([str(args.teacher)])
        algo._eval_mode()
        cmd = algo.unified_teacher.cmd.command
        # Exercise PHP's actual sampler independently of the different episode
        # lengths. The following reset_all discards the diagnostic assignments.
        ids = torch.arange(env.num_envs, device=device)
        draws = torch.zeros(5, dtype=torch.long, device=device)
        for _ in range(math.ceil(4096 / env.num_envs)):
            cmd._sample_expert_balanced(ids, env.num_envs)
            groups = cmd.motion.motion_idxs[cmd.time_steps].flatten()
            draws.scatter_add_(0, groups, torch.ones_like(groups))
        if ((draws.float() / draws.sum() - .2).abs() > .05).any():
            raise RuntimeError(f'Unexpected five-skill reset frequencies: {draws.tolist()}')
        with torch.inference_mode():
            obs = env.reset_all()
            depth_std = torch.zeros((), device=device)
            nonfinite = torch.zeros((), device=device, dtype=torch.bool)
            for _ in range(args.steps):
                actor, privileged, critic, depth = algo._extract_groups(obs)
                if depth.shape != (env.num_envs, 58, 87) or not depth.is_cuda:
                    raise ValueError(f'Unexpected depth: {depth.shape}, {depth.device}')
                depth_std.add_(depth.float().flatten(1).std(dim=1).mean())
                student = algo.policy.act({'actor_obs': actor, 'depth_obs': depth})
                action = algo.policy.teacher_act(privileged)
                if action.shape != (env.num_envs, 29) or student.shape != action.shape:
                    raise ValueError('Wrong joint action shape')
                for term in (actor, privileged, critic, depth, student, action):
                    nonfinite.logical_or_(~torch.isfinite(term).all())
                obs, _, _, _ = env.step({'actions': action})
        stats = algo.statistics()
        result = dict(teacher=str(args.teacher), manifest=str(args.manifest), steps=args.steps,
                      envs=env.num_envs, reset_probe=dict(zip(SKILLS, draws.tolist())),
                      labels=stats, depth_mean_spatial_std=depth_std.item() / args.steps,
                      nonfinite=nonfinite.item(), peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
        result['passed'] = (not result['nonfinite'] and result['depth_mean_spatial_std'] > 1e-5
                            and all(s['valid'] > 0 for s in stats.values())
                            and sum(s['valid'] for s in stats.values()) >= .8 * args.steps * env.num_envs)
        (out / 'vision_check.json').write_text(json.dumps(result, indent=2))
        print('VISION_CHECK', json.dumps(result), flush=True)
        if not result['passed']:
            raise RuntimeError('Depth or label check failed, inspect vision_check.json')
    except Exception:
        # This Kit version can swallow an active exception during app.close().
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)


def main():
    args = arguments()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required for Isaac and teacher inference')
    from holosoma.train_agent import train
    from holosoma.utils.sim_utils import setup_simulator_imports
    cfg = configuration(args)
    setup_simulator_imports(cfg)
    if args.check:
        check(cfg, args)
    else:
        train(cfg)


if __name__ == '__main__':
    main()
