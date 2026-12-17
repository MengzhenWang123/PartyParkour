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
    from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_command_pelvis
    from wbt_training.utils.isaacsim_clock import use_php_isaacsim
    manifest=json.loads((layout_dir/"manifest.json").read_text())
    if hashlib.sha256(Path(manifest["collision"]).read_bytes()).hexdigest()!=manifest["sha256"]:
        raise ValueError("Collision mesh does not match manifest")
    rows=[r for r in manifest["layouts"] if r["split"]==split]
    if not rows: raise ValueError(split)
    cfg=use_php_isaacsim(g1_wbt_terrain_ref_noscale)
    command=g1_29dof_wbt_terrain_command_pelvis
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
    # PHP's additive ankle override would otherwise stack two draws. Sample ankle offsets from ±0.03 directly.
    if clean:
        cfg=replace(cfg,randomization=replace(cfg.randomization,setup_terms={},step_terms={},reset_terms={}),
                    observation=replace(cfg.observation,groups={k:replace(v,enable_noise=False) for k,v in cfg.observation.groups.items()}))
    else:
        terms=dict(cfg.randomization.setup_terms)
        bias=terms["setup_dof_pos_bias"]
        terms["setup_dof_pos_bias"]=replace(bias,func="isaac_env:joint_bias",params={})
        cfg=replace(cfg,randomization=replace(cfg.randomization,setup_terms=terms))
    setup_simulator_imports(cfg)
    env,device,app=setup_simulation_environment(cfg)
    sensor=env.simulator.scene.sensors["height_scanner"]
    grid=sensor.cfg.pattern_cfg
    if sensor.num_rays!=289 or sensor.cfg.ray_alignment!="yaw":
        raise ValueError("Unexpected native height scanner")
    grid.size=[.7,.7]
    grid.resolution=.7/16
    line=torch.linspace(-.35,.35,17,device=device)
    sensor.ray_starts[...,:2]=torch.stack(torch.meshgrid(line,line,indexing="ij"),dim=-1).reshape(1,289,2)
    cmd=env.command_manager.get_state("motion_command")
    cmd.motion=LayoutMotions(cmd.motion,rows)
    if cmd.motion_cfg.use_adaptive_timesteps_sampler:
        a=cmd.adaptive_timesteps_sampler
        cmd.adaptive_timesteps_sampler=type(a)(cmd.motion.time_step_total,device,round(1/env.dt),
            adaptive_kernel_size=a.adaptive_kernel_size,adaptive_lambda=a.adaptive_lambda,
            adaptive_uniform_ratio=a.adaptive_uniform_ratio,adaptive_alpha=a.adaptive_alpha)
    assert list(cmd.motion_cfg.body_name_ref)==["pelvis"]
    assert abs(env.dt-.02)<1e-6 and torch.allclose(env.action_scales,torch.ones_like(env.action_scales))
    return env,cmd,app,cfg,manifest,rows

def joint_bias(env, sampler, **kwargs):
    from holosoma.managers.randomization.terms.locomotion import setup_dof_pos_bias
    setup_dof_pos_bias(env,sampler,dof_pos_bias_range=[-.01,.01],dof_pos_bias_additive_overrides={},enabled=True)
    # PHP stores the bias in default_dof_pos; use the same storage and original nominal pose.
    ankles=[i for i,n in enumerate(env.robot_config.dof_names) if "ankle" in n]
    nominal=env.default_dof_pos_base if hasattr(env,"default_dof_pos_base") else None
    if nominal is None:
        raise RuntimeError("Unable to identify nominal joint positions for ankle bias")
    noise=sampler.draw([-.03,.03],env_ids=torch.arange(env.num_envs),coords=(1,torch.arange(env.num_dof)[None,:]),device=env.device)[:,ankles]
    env.default_dof_pos[:,ankles]=nominal[...,ankles]+noise

def contacts(env,cfg):
    spec=cfg.reward.terms["undesired_contacts"].params
    body_names=list(env.simulator.body_names)
    mask=[i for i,name in enumerate(body_names) if re.match(spec["undesired_contacts_body_names"],name)]
    return (env.simulator.contact_forces_history[:,:,mask].norm(dim=-1).amax(dim=1)>spec["threshold"]),[body_names[i] for i in mask]

def physical_scan(env):
    from party_bridge import scan_live_terrain
    from partymimic.rotations import quat_to_mat
    root=env.simulator.robot_root_states
    line=torch.linspace(-.35,.35,17,device=env.device)
    points=torch.stack(torch.meshgrid(line,line,indexing="ij"),dim=-1).reshape(289,2)
    sensor=env.simulator.scene.sensors["height_scanner"]
    return -scan_live_terrain(root[:,:3],quat_to_mat(root[:,[6,3,4,5]]),points,
                              sensor.meshes[sensor.cfg.mesh_prim_paths[0]])-.5

