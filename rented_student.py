"""Evaluate checkpoint 1000 and measure larger PHP student rollouts."""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from holosoma.train_agent import train
from holosoma.utils.rotations import quat_apply, quat_inverse, quat_mul, yaw_quat
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment, setup_simulator_imports
from party_bridge import PartyDistillationPPO
from run_student import make_config, use_cached_terrain


SKILLS = ("行走", "低速迈越", "高速迈越", "低速攀爬", "高速攀爬")


def assets(root):
    source = root / root.name
    checkpoints = list((source / "outputs/train").rglob("model_01000.pt"))
    if len(checkpoints) != 1:
        raise ValueError(f"Expected one checkpoint 1000, found {checkpoints}")
    original = source / "cache/tmp"
    files = {
        "motion": original / "holosoma_motions_i1345oq4/215fead7702f1846_motions_20261209.npz",
        "collision": original / "tmppiowfr6d.obj",
        "depth": original / "tmp9jf31sxw_depth_mesh.npz",
    }
    if not all(path.is_file() for path in files.values()):
        raise FileNotFoundError(f"Missing evaluation assets: {files}")
    teacher = Path(os.environ.get("PHP_PARTY_TEACHER", source / "party_teacher_270k.ts"))
    return checkpoints[0], teacher, files


def configuration(args, checkpoint, teacher, files):
    manifest = args.root / "cache/preprocessed.json"
    if not manifest.is_file():
        temp = manifest.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps({name: str(path) for name, path in files.items()}))
        temp.replace(manifest)
    if args.phase == "train":
        candidates = list((args.root / "outputs" / "bench4x4096").rglob("model_01016.pt"))
        if len(candidates) != 1:
            raise FileNotFoundError("The four-GPU trial must publish iteration 1016 before continuing.")
        checkpoint = candidates[0]
    first_iteration = int(checkpoint.stem.rsplit("_", 1)[1]) + 1
    length = 16 if args.phase == "bench" else args.total_iterations - first_iteration
    if args.phase == "train" and length <= 0:
        raise ValueError(f"Training target {args.total_iterations} leaves no updates after {first_iteration - 1}")
    config = make_config(Namespace(
        root=args.root, teacher=teacher, phase=args.label, num_envs=args.num_envs, iterations=length,
    ))
    config = use_cached_terrain(config, args.root)
    ranks = int(os.environ.get("WORLD_SIZE", "1"))
    environments_per_rank = args.num_envs // ranks
    batches = 108 if environments_per_rank == 2043 else environments_per_rank * 24 // 512
    if args.phase != "eval":
        if environments_per_rank * 24 % batches:
            raise ValueError("Minibatches must tile one PPO rollout")
        config = replace(
            config, training=replace(config.training, checkpoint=str(checkpoint)),
            algo=replace(
                config.algo, _target_="rented_student.RentedPartyStudent",
                config=replace(config.algo.config, num_mini_batches=batches, load_optimizer=True),
            ),
        )
    return config


class RentedPartyStudent(PartyDistillationPPO):
    def load(self, path):
        info = super().load(path)
        self.current_learning_iteration += 1
        return info

    def learn(self, num_learning_iterations=None):
        length = self.config.num_learning_iterations if num_learning_iterations is None else num_learning_iterations
        self.logging_helper.num_learning_iterations = self.current_learning_iteration + length
        return super().learn(length)

    def _training_step(self):
        result = super()._training_step()
        i = self.current_learning_iteration
        if i < 1017:
            teacher = self.party_teacher
            if teacher.nonfinite.item() or not all(math.isfinite(value) for value in result.values()):
                raise RuntimeError(f"Invalid labels or losses at iteration {i}")
            print(f"RENTED_UPDATE rank={os.environ.get('RANK', '0')} iteration={i} envs={self.env.num_envs} "
                  f"torch_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.0f} stats={json.dumps(result)}", flush=True)
        return result


class ClipView:
    def __init__(self, loader):
        self.loader = loader
        self.motion_end_idx = loader.motion_ends.nonzero().flatten() + 1
        self.motion_start_idx = torch.cat((self.motion_end_idx.new_zeros(1), self.motion_end_idx[:-1]))
        self.num_motions = int(len(self.motion_end_idx))

    def __getattr__(self, name):
        return getattr(self.loader, name)


def choose_clips(clips, trials_per_skill):
    skill_ids = clips.motion_idxs[clips.motion_start_idx]
    chosen = []
    for skill in range(len(SKILLS)):
        options = (skill_ids == skill).nonzero().flatten()
        if len(options) < trials_per_skill:
            raise ValueError(f"Skill {skill} has only {len(options)} cases")
        indices = torch.linspace(0, len(options) - 1, trials_per_skill, device=options.device).long()
        chosen.append(options[indices])
    return torch.cat(chosen), skill_ids


def initial_observation(env, cmd, slots):
    originals = cmd.reset, env._check_termination
    starts = cmd.motion.motion_start_idx[slots]
    assigned = False

    def reset(env_ids):
        nonlocal assigned
        ids = cmd._ensure_index_tensor(env_ids)
        if assigned or len(ids) != env.num_envs:
            return originals[0](env_ids)
        randint = torch.randint

        def select(*args, **kwargs):
            value = randint(*args, **kwargs)
            if len(args) >= 3 and args[0] == 0 and args[1] == cmd.motion.num_motions and args[2] == (len(ids),):
                return slots[ids].to(value)
            return value

        torch.randint = select
        try:
            originals[0](env_ids)
        finally:
            torch.randint = randint
        if not torch.equal(cmd.time_steps, starts):
            raise RuntimeError("Evaluation reset did not use the requested first frames")
        assigned = True

    def check():
        env._check_termination = originals[1]
        body_count = len(cmd.motion_cfg.body_names_to_track)
        ref_p = cmd.ref_pos_w[:, None].expand(-1, body_count, -1)
        ref_q = cmd.ref_quat_w[:, None].expand(-1, body_count, -1)
        rob_p = cmd.robot_ref_pos_w[:, None].expand(-1, body_count, -1)
        rob_q = cmd.robot_ref_quat_w[:, None].expand(-1, body_count, -1)
        yaw = yaw_quat(quat_mul(rob_q, quat_inverse(ref_q, w_last=True), w_last=True), w_last=True)
        height = ref_p - rob_p
        height[..., :2] = 0
        cmd.body_pos_relative_w = rob_p + height + quat_apply(yaw, cmd.body_pos_w - ref_p, w_last=True)
        cmd.body_quat_relative_w = quat_mul(yaw, cmd.body_quat_w, w_last=True)
        return originals[1]()

    cmd.reset, env._check_termination = reset, check
    try:
        obs = env.reset_all()
    finally:
        cmd.reset, env._check_termination = originals
    if not assigned:
        raise RuntimeError("Could not assign evaluation clips")
    return obs


def evaluate(config, args, checkpoint):
    out = args.root / "outputs" / args.label
    config = replace(
        config, curriculum=replace(config.curriculum, step_terms={}, reset_terms={}),
        simulator=replace(config.simulator, config=replace(
            config.simulator.config, sim=replace(config.simulator.config.sim, max_episode_length_s=120.0))),
    )
    env, device, app = setup_simulation_environment(config)
    try:
        cmd = env.command_manager.get_state("motion_command")
        cmd.motion = ClipView(cmd.motion)
        slots, skill_ids = choose_clips(cmd.motion, args.num_envs // len(SKILLS))
        outcomes = torch.full_like(slots, -1)
        durations = cmd.motion.motion_end_idx[slots] - cmd.motion.motion_start_idx[slots]
        survival = torch.zeros_like(slots)
        anchor_error = torch.zeros_like(slots, dtype=torch.float32)
        algo = PartyDistillationPPO(device=device, env=env, config=config.algo.config, log_dir=str(out), multi_gpu_cfg=None)
        algo.num_teachers = 1
        algo.setup()
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        assert payload["iter"] == 1000
        algo.policy.load_training_state_dict(payload["model_state_dict"])
        algo.policy.set_loaded_teachers(payload["teacher_loaded"])
        del payload
        algo._eval_mode()
        env.set_is_evaluating()
        original_check, original_step = env._check_termination, cmd.step
        def count_check():
            original_check()
            active = outcomes < 0
            survival.add_(active.long())
            anchor_error.add_(torch.linalg.vector_norm(cmd.ref_pos_w - cmd.robot_ref_pos_w, dim=-1) * active)
            outcomes[env.termination_manager.terminated.bool() & active] = 0
            outcomes[env.termination_manager.time_outs.bool() & (outcomes < 0)] = 2

        def count_step():
            original_step()
            outcomes[cmd.motion_end_reset & (outcomes < 0)] = 1

        env._check_termination = count_check
        cmd.step = count_step
        policy = algo.get_inference_policy()
        with torch.no_grad():
            obs = initial_observation(env, cmd, slots)
            for i in range(int(durations.max().item()) + 5):
                actions = policy({"actor_obs": obs["actor_obs"], "depth_obs": obs["depth_camera"]["depth_cam"]})
                if i % 50 == 0 and not torch.isfinite(actions).all():
                    raise RuntimeError("Nonfinite student action")
                obs, _, _, _ = env.step({"actions": actions})
                if i % 50 == 0:
                    print(f"EVAL step={i} completed={(outcomes == 1).sum().item()} pending={(outcomes < 0).sum().item()}", flush=True)
                if (outcomes >= 0).all():
                    break
        groups = defaultdict(list)
        for clip, skill, outcome, steps, nominal, err in zip(
            slots.tolist(), skill_ids[slots].tolist(), outcomes.tolist(), survival.tolist(),
            durations.tolist(), anchor_error.tolist(),
        ):
            groups[SKILLS[skill]].append({
                "clip_index": clip, "outcome": outcome, "steps": steps, "nominal_steps": nominal,
                "mean_anchor_error_m": err / max(steps, 1),
            })
        summary = {
            skill: {
                "trials": len(cases),
                "completed": sum(case["outcome"] == 1 for case in cases),
                "early_stop": sum(case["outcome"] == 0 for case in cases),
                "other": sum(case["outcome"] not in (0, 1) for case in cases),
                "mean_progress": sum(min(1., case["steps"] / case["nominal_steps"]) for case in cases) / len(cases),
                "mean_anchor_error_m": sum(case["mean_anchor_error_m"] for case in cases) / len(cases),
            }
            for skill, cases in groups.items()
        }
        result = {"checkpoint": str(checkpoint), "protocol": "Training library, strict original thresholds, mean student actions, first reference frame",
                  "steps_per_second": 50, "summary": summary, "cases": groups}
        (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("EVAL_COMPLETE", json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)


def main():
    parser = ArgumentParser()
    parser.add_argument("phase", choices=("check", "eval", "bench", "train"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--total-iterations", type=int, default=10000)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(4)
    checkpoint, teacher, files = assets(args.root)
    config = configuration(args, checkpoint, teacher, files)
    if args.phase == "check":
        print("RENTER_RUNTIME_READY", torch.__version__, config.training.num_envs)
        return
    setup_simulator_imports(config)
    if args.phase == "eval":
        evaluate(config, args, checkpoint)
    else:
        train(config)


if __name__ == "__main__":
    main()
