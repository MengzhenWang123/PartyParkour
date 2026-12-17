"""Adapt a frozen PartyMimic policy to PHP's IsaacSim environment."""
from __future__ import annotations

import json
import math
import os

import torch

from holosoma.agents.distillation_ppo.distillation_ppo import DistillationPPO
from partymimic.rotations import mat_to_6d, mv3, quat_to_mat, so3_log, yaw_mat
from wbt_training.utils.student_teacher import PhpDistillationPPO


def load_teacher(path, device):
    extra = {"teacher.json": ""}
    model = torch.jit.load(str(path), map_location=device, _extra_files=extra)
    metadata = json.loads(extra["teacher.json"])
    points = getattr(model, "scan_points_xy", None)
    if points is not None:
        if points.shape != (55, 2) or metadata.get("scan") != "yaw_top_minus_root_z":
            raise ValueError("Unknown PartyMimic height-scan format")
    if metadata.get("obs_dim", 99) != 99 + (0 if points is None else len(points)):
        raise ValueError("Teacher metadata disagrees with exported observation width")
    model.teacher_iteration = int(metadata["iteration"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, metadata["dof_names"]


def scan_live_terrain(position, rotation, points_xy, mesh):
    from isaaclab.utils.warp import raycast_mesh

    heading = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])[:, None]
    c, s = heading.cos(), heading.sin()
    dx, dy = points_xy.unbind(-1)
    x = position[:, 0:1] + c * dx - s * dy
    y = position[:, 1:2] + s * dx + c * dy
    starts = torch.stack((x, y, (position[:, 2:3] + 10).expand_as(x)), dim=-1)
    down = torch.zeros_like(starts)
    down[..., 2] = -1
    hits, _, _, _ = raycast_mesh(starts, down, mesh)
    # PHP's obstacle meshes are on the global z=0 ground plane.
    z = hits[..., 2]
    top = torch.where(torch.isposinf(z), 0.0, z.clamp_min(0))
    return top - position[:, 2:3]


def reference_state(loader, root_index, party_order):
    """Use the teacher's finite-difference convention within each reference clip."""
    pos = loader._body_pos_w[:, root_index]
    rot = quat_to_mat(loader._body_quat_w[:, root_index][:, [3, 0, 1, 2]])
    joints = loader.joint_pos[:, party_order]
    end_indices = loader.motion_ends.nonzero().flatten()
    frame = torch.arange(len(pos), device=pos.device)
    clip = torch.searchsorted(end_indices, frame)
    begins = torch.cat((end_indices.new_zeros(1), end_indices[:-1] + 1))[clip]
    ends = end_indices[clip]
    lo, hi = torch.maximum(frame - 1, begins), torch.minimum(frame + 1, ends)
    interval = ((hi - lo).clamp_min(1) * 0.02).unsqueeze(-1)
    local_rotation = rot.transpose(-1, -2)
    velocities = mv3(local_rotation, (pos[hi] - pos[lo]) / interval)
    angular = mv3(local_rotation, so3_log(rot[hi] @ rot[lo].transpose(-1, -2)) / interval)
    joint_velocity = (joints[hi] - joints[lo]) / interval
    goal_state = torch.cat((velocities, angular, joints, joint_velocity * 0.1), dim=-1)
    return pos, rot, goal_state, ends


class PartyTeacher:
    def __init__(self, env, actor, dof_names, routing_column):
        self.env, self.actor, self.routing_column = env, actor, routing_column
        self.command = env.command_manager.get_state("motion_command")
        self.scan_points = getattr(actor, "scan_points_xy", None)
        obs_dim = 99
        if self.scan_points is not None:
            scanner = env.simulator.scene.sensors["height_scanner"]
            self.mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
            obs_dim += len(self.scan_points)
        self.history = torch.zeros(env.num_envs, 10, obs_dim, device=env.device)
        self.previous_frame = torch.full((env.num_envs,), -2, device=env.device, dtype=torch.long)
        self.future_offsets = torch.arange(1, 11, device=env.device)
        php_names = list(env.robot_config.dof_names)
        if len(dof_names) != 29 or len(set(php_names)) != 29 or set(dof_names) != set(php_names):
            raise ValueError(f"Incompatible joint orders: {dof_names} / {php_names}")
        self.party_order = [php_names.index(name) for name in dof_names]
        self.php_order = [dof_names.index(name) for name in php_names]
        motion = self.command.motion
        assert float(motion.fps) == 50 and abs(env.dt - 0.02) < 1e-8
        self.position, self.rotation, self.goal_state, self.ends = reference_state(
            motion, self.command._root_body_index_in_motion, self.party_order,
        )
        self.calls = 0
        self.valid_count = torch.zeros((), device=env.device)
        self.nonfinite = torch.zeros((), device=env.device, dtype=torch.bool)

    @torch.no_grad()
    def act(self, teacher_obs, teacher_idx=None):
        env, command, actor = self.env, self.command, self.actor
        f = command.time_steps
        reset = (f != self.previous_frame + 1) | (env.episode_length_buf == 0) | command.motion_end_reset
        root = env.simulator.robot_root_states
        rot = quat_to_mat(root[:, [6, 3, 4, 5]])
        rot_inverse = rot.transpose(-1, -2)
        q = env.simulator.dof_pos[:, self.party_order]
        qd = env.simulator.dof_vel[:, self.party_order]
        last = env.action_manager.action[:, self.party_order]
        scale = env.action_scales[self.party_order]
        default = env.default_dof_pos[:, self.party_order]
        last = (default + last * scale - actor.ref_q0) / actor.ref_alpha
        last = torch.where(reset[:, None], 0.0, last)
        obs = torch.cat(
            (q - actor.ref_q0, qd, mv3(rot_inverse, root[:, 10:13]), -rot[:, 2],
             last, mat_to_6d(rot_inverse @ self.rotation[f])),
            dim=-1,
        )
        if self.scan_points is not None:
            heights = scan_live_terrain(root[:, :3], rot, self.scan_points, self.mesh)
            obs = torch.cat((obs, heights), dim=-1)
        updated = torch.cat((self.history[:, 1:], obs[:, None]), dim=1)
        self.history.copy_(torch.where(reset[:, None, None], obs[:, None], updated))
        self.previous_frame.copy_(f)

        future = torch.minimum(f[:, None] + self.future_offsets, self.ends[f, None])
        heading_inverse = yaw_mat(self.rotation[f]).transpose(-1, -2)[:, None]
        goal = torch.cat(
            (mv3(heading_inverse, self.position[future] - self.position[f, None]),
             mat_to_6d(heading_inverse @ self.rotation[future]), self.goal_state[future]),
            dim=-1,
        ).flatten(1)
        party_action = actor(self.history, goal)
        target = actor.ref_q0 + actor.ref_alpha * party_action
        php_action = ((target - default) / scale)[:, self.php_order]
        self.nonfinite.logical_or_(~torch.isfinite(php_action).all())
        keep = teacher_obs[:, self.routing_column] >= 0
        self.valid_count.add_(keep.sum())
        self.calls += 1
        return torch.where(keep[:, None], php_action, 0.0)


class PartyDistillationPPO(PhpDistillationPPO):
    def load_teacher(self, paths):
        if isinstance(paths, str):
            paths = [paths]
        if len(paths) != 1:
            raise ValueError("The PartyMimic adapter expects one frozen teacher.")
        model, dof_names = load_teacher(paths[0], self.device)
        self.party_teacher = PartyTeacher(self.env, model, dof_names, self.policy.routing_column)
        self.policy.teacher_act = self.party_teacher.act
        self.policy.set_loaded_teachers([True])
        print(f"PARTY_TEACHER_READY rank={os.environ.get('RANK', '0')} environments={self.env.num_envs}", flush=True)

    def _training_step(self):
        result = super()._training_step()
        step = self.current_learning_iteration
        if step < 8 or step % 50 == 0:
            bridge = self.party_teacher
            if bridge.nonfinite.item():
                raise RuntimeError("PartyMimic returned a non-finite action label")
            fraction = bridge.valid_count.item() / (bridge.calls * self.env.num_envs)
            if not all(math.isfinite(v) for v in result.values()):
                raise RuntimeError(f"Non-finite student losses at iteration {step}: {result}")
            rank = os.environ.get("RANK", "0")
            mem = torch.cuda.max_memory_reserved() / 2**20
            print(f"PARTY_STUDENT_UPDATE rank={rank} iteration={step} labels={fraction:.4f} torch_reserved_mib={mem:.0f}", flush=True)
            if step == 7:
                print(f"PARTY_CAPACITY_CHECK_PASSED rank={rank} environments={self.env.num_envs}", flush=True)
        return result

    def save(self, path=None, name="last.ckpt"):
        # Keep training checkpoints here. Export ONNX after selecting a model.
        DistillationPPO.save(self, path=path, name=name)
