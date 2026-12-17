"""PHP Isaac simulator worker; transmits pre-reset transitions over an inherited local socket."""
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch

here=Path(__file__).resolve().parent
experiment=here.parent
assets_root=here
sys.path.insert(0,str(here))
from holosoma.utils.sim_utils import close_simulation_app
from rented_student import initial_observation,ClipView
from party_bridge import load_teacher,scan_live_terrain
from partymimic.rotations import quat_to_mat

def run(pipe):
    from isaac_env import build,physical_scan,contacts
    manifest_dir=Path(os.environ["PHP_LAYOUT_DIR"])
    count=int(os.environ["PM_ISAAC_ENVS"])
    env,cmd,app,cfg,manifest,train=build(count,"train",manifest_dir)
    device=env.device
    try:
        env.set_is_evaluating()
        starts,ends=cmd.motion.motion_start_idx,cmd.motion.motion_end_idx
        offsets=cmd.motion.origins
        names=json.loads(os.environ["PHP_JOINT_ORDER"])
        php=list(env.robot_config.dof_names)
        to_party=[php.index(n) for n in names]
        to_php=[names.index(n) for n in php]
        sim=env.simulator
        assert len(names)==len(set(names))==len(php)==29 and abs(env.dt-.02)<1e-7
        assert [to_php[j] for j in to_party]==list(range(29))
        assert not env._update_tasks_before_termination
        scan=sim.scene.sensors["height_scanner"]
        mesh=scan.meshes[scan.cfg.mesh_prim_paths[0]]
        count=env.num_envs
        if os.environ.get("PM_ISAAC_CHECK")=="1":
            # Include every skill in the small read-only check.
            picks=[next(r["slot"] for r in train if manifest["clips"][r["clip"]]["group"]==manifest["groups"][k]) for k in range(len(manifest["groups"]))]
            slots=torch.tensor([picks[i%len(picks)] for i in range(count)],device=device)
        else:
            from focus_sampler import SkillSampler
            focus = SkillSampler(cmd,manifest,train)
            slots = focus.initial_slots(count)
            cmd.adaptive_timesteps_sampler.sample_global_time_steps = focus.sample
            print("FOCUS_RESET_WEIGHTS", focus.weights, flush=True)
        initial_observation(env,cmd,slots)
        env.is_evaluating=False

        def state(ids):
            raw=sim.robot_root_states
            local=raw[:,:3]-offsets[ids]-sim.scene.env_origins
            return torch.cat((local,raw[:,[6,3,4,5]],raw[:,7:13],sim.dof_pos[:,to_party],sim.dof_vel[:,to_party]),1)
        def snapshot():
            ids=cmd.motion_ids.long()
            assert bool(((ids>=0)&(ids<len(train))).all())
            if os.environ.get("PM_ISAAC_CHECK")!="1" and not bool(focus.allowed[ids].all()):
                raise RuntimeError("A skill outside the five selected groups entered training")
            phase=cmd.time_steps-starts[ids]
            assert bool(((phase>=0)&(cmd.time_steps<ends[ids])).all())
            raw=sim.robot_root_states
            rot=quat_to_mat(raw[:,[6,3,4,5]])
            heights=physical_scan(env)
            return tuple(t.detach().cpu().numpy() for t in (state(ids),ids,phase,heights,env.default_dof_pos[:,to_party]))
        old_check=env._check_termination
        result={}
        old_ids=cmd.motion_ids.clone()
        def save_terminal():
            old_check()
            result["end_state"]=state(old_ids).clone()
            result["contacts"]=contacts(env,cfg)[0].clone()
            result["term"]=env.termination_manager.terminated.clone().bool()
            result["timeout"]=env.termination_manager.time_outs.clone().bool()
        env._check_termination=save_terminal
        terms=cfg.reward.terms
        track=("motion_global_ref_position_error_exp","motion_global_ref_orientation_error_exp","motion_relative_body_position_error_exp","motion_relative_body_orientation_error_exp","motion_global_body_lin_vel","motion_global_body_ang_vel")
        limits=cfg.termination.terms["bad_tracking"].params
        threshold=terms["limits_dof_pos"].params["soft_dof_pos_limit"]
        bounds=sim.hard_dof_pos_limits[to_party]
        middle=bounds.mean(-1)
        half=(bounds[:,1]-bounds[:,0])*threshold*.5
        info=dict(weights=[float(terms[k].weight) for k in track],sigmas=[float(terms[k].params["sigma"]) for k in track],
                  rate=terms["action_rate_l2"].weight,limit=terms["limits_dof_pos"].weight,
                  contact=terms["undesired_contacts"].weight,action_ratio=env.action_scales[to_party].cpu().tolist(),
                  lo=(middle-half).cpu().tolist(),hi=(middle+half).cpu().tolist(),limbs=limits["bad_motion_body_pos_body_names"],
                  limits=[limits[k] for k in ("bad_ref_pos_threshold","bad_ref_ori_threshold","bad_motion_body_pos_threshold")],
                  anchor=cmd.motion_cfg.body_name_ref,tracked=list(cmd.motion_cfg.body_names_to_track),
                  contact_names=contacts(env,cfg)[1],dt=env.dt,adaptive=cmd.motion_cfg.use_adaptive_timesteps_sampler)
        pipe.send(("ready",snapshot(),manifest["sha256"],info))
        index=0
        with torch.inference_mode():
            while True:
                request=pipe.recv()
                if request is None: break
                cmd_name,values=request
                if cmd_name=="native_fields":
                    from holosoma.managers.observation.terms import wbt
                    native_cmd=wbt.motion_command(env)
                    fields=(native_cmd[:,:29][:,to_party],native_cmd[:,29:][:,to_party],
                            wbt.motion_ref_pos_b(env),wbt.motion_ref_ori_b(env),
                            wbt.base_lin_vel(env),wbt.base_ang_vel(env),
                            wbt.dof_pos(env)[:,to_party],wbt.dof_vel(env)[:,to_party],
                            wbt.actions(env)[:,to_party],physical_scan(env))
                    pipe.send(("native_fields",torch.cat(fields,-1).cpu().numpy()))
                    continue
                if cmd_name in ("sampler_state","restore_sampler"):
                    sampler=getattr(cmd,"adaptive_timesteps_sampler",None)
                    fields=("current_bin_failed_count","bin_failed_count") if sampler is not None else ()
                    if cmd_name=="sampler_state":
                        pipe.send(("sampler_state",{k:getattr(sampler,k).cpu().numpy().tobytes() for k in fields}))
                    else:
                        if set(values)!=set(fields):
                            raise ValueError("Incompatible PHP failure sampler")
                        for k in fields:
                            target=getattr(sampler,k)
                            source=torch.as_tensor(np.frombuffer(values[k],dtype=np.float32).copy(),device=device)
                            if source.shape!=target.shape:
                                raise ValueError("Incompatible PHP failure bin count")
                            target.copy_(source)
                        pipe.send(("restored",))
                    continue
                if cmd_name!="step": raise ValueError(cmd_name)
                a=torch.as_tensor(np.frombuffer(values,dtype=np.float32).copy().reshape(count,29),device=device)
                if a.shape!=(count,29) or not torch.isfinite(a).all(): raise ValueError("invalid actions")
                old_ids=cmd.motion_ids.clone()
                before=cmd.time_steps.clone()
                php_action=a[:,to_php]
                index+=1
                if os.environ.get("PM_ISAAC_CHECK")=="1" and index==31:
                    env.episode_length_buf[0]=int(env.max_episode_length)
                _,php_reward,_,_=env.step({"actions":php_action})
                nxt=snapshot()
                change=(cmd.time_steps!=before+1)|(cmd.motion_ids!=old_ids)|cmd.motion_end_reset.bool()
                done=result["term"]|result["timeout"]|(cmd.motion_ids!=old_ids)|cmd.motion_end_reset.bool()
                packet=tuple(t.detach().cpu().numpy() for t in (result["end_state"],result["term"],done,done|change,php_reward.reshape(-1),result["contacts"]))
                pipe.send(("step",packet,nxt))
    except BaseException:
        details=traceback.format_exc()
        print(details,flush=True)
        pipe.send(('error',details))
        raise
    finally:
        close_simulation_app(app)

if __name__=="__main__":
    conn=Connection(int(os.environ.pop("PM_ISAAC_FD")))
    try:
        run(conn)
    except EOFError:
        pass
    except BaseException:
        try: conn.send(("error",traceback.format_exc()))
        finally: raise
    finally:
        conn.close()
