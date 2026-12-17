"""Create the real PHP teacher environment for collection, validation and distillation queries."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import os
import re
import numpy as np
import torch
from shared_motion import LayoutMotions

ROOT=Path(__file__).resolve().parent

def build(num_envs, split, layout_dir, seed=37, clean=False):
    from holosoma.config_types.terrain import MeshType
    from holosoma.config_values.logger import disabled
    from holosoma.utils.sim_utils import setup_simulation_environment,setup_simulator_imports
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    from wbt_training.utils.isaacsim_clock import use_php_isaacsim
    manifest=json.loads((layout_dir/"manifest.json").read_text())
    if hashlib.sha256(Path(manifest["collision"]).read_bytes()).hexdigest()!=manifest["sha256"]:
        raise ValueError("Collision mesh does not match manifest")
    rows=[r for r in manifest["layouts"] if r["split"]==split]
    if not rows: raise ValueError(split)
    cfg=use_php_isaacsim(g1_wbt_terrain_ref_noscale)
    command=cfg.command
    term=command.setup_terms["motion_command"]
    motion=replace(term.params["motion_config"],motion_file=manifest["motion"])
    if clean:
        motion=replace(motion,noise_to_initial_pose=replace(motion.noise_to_initial_pose,overall_noise_scale=0.))
    command=replace(command,setup_terms={"motion_command":replace(term,params={**term.params,"motion_config":motion})})
    cfg=replace(cfg,command=command,training=replace(cfg.training,headless=True,num_envs=num_envs,preprocess_hook=None,seed=seed),
        logger=disabled,scene=replace(cfg.scene,env_spacing=0.),terrain=replace(cfg.terrain,terrain_term=replace(
        cfg.terrain.terrain_term,mesh_type=MeshType.LOAD_OBJ,obj_file_path=manifest["collision"],num_rows=1,num_cols=1)))
    if split!="train":
        limit=max(c["frames"] for c in manifest["clips"])/50+2.
        cfg=replace(cfg,simulator=replace(cfg.simulator,config=replace(cfg.simulator.config,
                    sim=replace(cfg.simulator.config.sim,max_episode_length_s=max(120.,limit)))))
    if clean:
        cfg=replace(cfg,randomization=replace(cfg.randomization,setup_terms={},step_terms={},reset_terms={}),
                    observation=replace(cfg.observation,groups={k:replace(v,enable_noise=False) for k,v in cfg.observation.groups.items()}))
    setup_simulator_imports(cfg)
    env,device,app=setup_simulation_environment(cfg)
    sensor=env.simulator.scene.sensors["height_scanner"]
    grid=sensor.cfg.pattern_cfg
    if sensor.num_rays!=289 or sensor.cfg.ray_alignment!="yaw":
        raise ValueError("Unexpected native height scanner")
    if tuple(grid.size)!=(1.6,1.6) or grid.resolution!=.1 or grid.ordering!="xy":
        raise ValueError("Unexpected native scan grid")
    cmd=env.command_manager.get_state("motion_command")
    cmd.motion=LayoutMotions(cmd.motion,rows)
    if cmd.motion_cfg.use_adaptive_timesteps_sampler:
        a=cmd.adaptive_timesteps_sampler
        cmd.adaptive_timesteps_sampler=type(a)(cmd.motion.time_step_total,device,round(1/env.dt),
            adaptive_kernel_size=a.adaptive_kernel_size,adaptive_lambda=a.adaptive_lambda,
            adaptive_uniform_ratio=a.adaptive_uniform_ratio,adaptive_alpha=a.adaptive_alpha)
    assert list(cmd.motion_cfg.body_name_ref)==["torso_link"]
    assert abs(env.dt-.02)<1e-6 and torch.allclose(env.action_scales,torch.ones_like(env.action_scales))
    return env,cmd,app,cfg,manifest,rows

def contacts(env,cfg):
    spec=cfg.reward.terms["undesired_contacts"].params
    body_names=list(env.simulator.body_names)
    mask=[i for i,name in enumerate(body_names) if re.match(spec["undesired_contacts_body_names"],name)]
    return (env.simulator.contact_forces_history[:,:,mask].norm(dim=-1).amax(dim=1)>spec["threshold"]),[body_names[i] for i in mask]

def physical_scan(env):
    from wbt_training.config_values.terrain import height_scan
    return height_scan(env)
