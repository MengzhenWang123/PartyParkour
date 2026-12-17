"""Run the frozen teacher check or the two-GPU PHP student experiment."""
import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import traceback
import torch

from holosoma.config_values.logger import disabled
from holosoma.config_types.terrain import MeshType
from holosoma.train_agent import train
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment, setup_simulator_imports
from wbt_training.config_values.experiment import g1_wbt_terrain_warp_distill_finetune
from wbt_training.config_values.terrain import apply_terrain_preprocess
from wbt_training.utils.isaacsim_clock import use_php_isaacsim

from party_bridge import PartyTeacher, load_teacher


def make_config(args):
    config = use_php_isaacsim(copy.deepcopy(g1_wbt_terrain_warp_distill_finetune))
    registries = args.root / "registries"
    skills = ["locomotion", "low-step", "high-step", "low-climb-76", "high-climb-76"]
    registry_uri = ",".join((registries / skill).as_uri() for skill in skills)
    phase = args.phase
    # 2,043 environments × 24 steps per rank divides exactly into 108 batches.
    opts = replace(config.algo.config, num_learning_iterations=args.iterations, save_interval=1000, num_mini_batches=108)
    cfg = replace(
        config,
        training=replace(
            config.training, project=("PHP-PartyMimic-270K" if args.teacher.name == "party_teacher_270k.ts"
                                      else "PHP-PartyMimic"), name=phase, num_envs=args.num_envs,
            headless=True, seed=20261209, export_onnx=False, registry_name=registry_uri,
            teacher_checkpoint=str(args.teacher),
            preprocess_hook_kwargs=json.dumps({"add_onpath_obstacle": True, "num_variants": 3, "obstacle_seed": 20261209}),
        ),
        algo=replace(config.algo, _target_="party_bridge.PartyDistillationPPO", config=opts),
        logger=replace(disabled, base_dir=str(args.root / "outputs" / phase)),
    )
    return cfg


def use_cached_terrain(config, root):
    """Share the exact motion, collision mesh and depth mesh across both ranks."""
    assets = json.loads((root / "cache" / "preprocessed.json").read_text())
    terms = dict(config.command.setup_terms)
    command = terms["motion_command"]
    params = dict(command.params)
    params["motion_config"] = replace(params["motion_config"], motion_file=assets["motion"])
    terms["motion_command"] = replace(command, params=params)
    for term in config.observation.groups["depth_camera"].terms.values():
        if "terrain_mesh_vertices" in term.params:
            term.params["terrain_mesh_vertices"] = assets["depth"]
            term.params["terrain_mesh_faces"] = assets["depth"]
    terrain = replace(config.terrain.terrain_term, mesh_type=MeshType.LOAD_OBJ,
                      obj_file_path=assets["collision"], num_rows=1, num_cols=1)
    return replace(
        config,
        training=replace(config.training, preprocess_hook=None),
        command=replace(config.command, setup_terms=terms),
        terrain=replace(config.terrain, terrain_term=terrain),
        scene=replace(config.scene, env_spacing=0.0),
    )


def teacher_check(config, args):
    from wbt_training.utils.student_teacher import routing_column_index

    if config.training.preprocess_hook:
        config = apply_terrain_preprocess(config, **json.loads(config.training.preprocess_hook_kwargs))
    env, device, app = setup_simulation_environment(config)
    try:
        print("ISAAC_ENV_READY", flush=True)
        actor, dof_names = load_teacher(args.teacher, device)
        print("FROZEN_TEACHER_LOADED", flush=True)
        teacher = PartyTeacher(env, actor, dof_names, routing_column_index(env))
        print("TEACHER_BRIDGE_READY", flush=True)
        with torch.inference_mode():
            obs = env.reset_all()
            unexpected_done = torch.zeros((), device=device)
            total_rewards = torch.zeros((), device=device)
            tracking = torch.zeros((), device=device)
            for i in range(150):
                action = teacher.act(obs["teacher_obs"])
                tracking += torch.linalg.vector_norm(teacher.command.ref_pos_w - teacher.command.robot_ref_pos_w, dim=-1).mean()
                obs, rewards, dones, infos = env.step({"actions": action})
                total_rewards += rewards.mean()
                time_outs = infos.get("time_outs")
                unexpected_done += (dones.bool() & ~time_outs.bool()).sum() if time_outs is not None else dones.sum()
                if (i + 1) % 30 == 0:
                    print(f"TEACHER_CONTROL_STEP {i + 1}", flush=True)
        result = {
            "teacher_iteration": actor.teacher_iteration, "observation_width": teacher.history.shape[-1],
            "environments": env.num_envs, "control_steps": 150,
            "query_count": env.num_envs * 150,
            "valid_action_fraction": teacher.valid_count.item() / (env.num_envs * 150),
            "mean_anchor_error_m": tracking.item() / 150,
            "non_timeout_resets": int(unexpected_done.item()),
            "average_step_reward": total_rewards.item() / 150,
            "nonfinite_action": teacher.nonfinite.item(),
        }
        print(json.dumps(result, indent=2), flush=True)
        (args.root / "teacher_check.json").write_text(json.dumps(result, indent=2))
        if result["nonfinite_action"] or result["valid_action_fraction"] < 0.8:
            raise RuntimeError("Teacher failed the IsaacSim closed-loop check")
    except Exception:
        # This IsaacSim build can exit the process during close(), hiding failures.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    else:
        close_simulation_app(app)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--phase", choices=["teacher", "capacity", "train"], required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(4)
    config = make_config(args)
    if (args.root / "cache" / "preprocessed.json").exists():
        config = use_cached_terrain(config, args.root)
    print(f"Starting {args.phase} with {args.num_envs} total environments", flush=True)
    setup_simulator_imports(config)
    if args.phase == "teacher":
        teacher_check(config, args)
    else:
        train(config)


if __name__ == "__main__":
    main()
