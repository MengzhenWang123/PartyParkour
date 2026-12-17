"""Paired, full first attempts. Disable early reset only in this evaluator."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch
from eval_vision45 import (ROOT, BASE, SKILLS, ClipView, initial_observation,
                           configuration, load_models, setup_simulator_imports,
                           setup_simulation_environment, close_simulation_app)
from record_pair import Recorder
from vision_student import TeacherCommand


TEACHER = ROOT/'training/teacher_019000.ts'
STUDENT = 5000


def setup(split,role):
    directory = BASE/'paired5'/split
    cache = directory/'cache'
    meta = json.loads((cache/'layouts.json').read_text())
    assert split in ('train','eval','original','official','raw') and meta['split']==split
    if split=='raw':
        assert 0<len(meta['layouts'])<=296
        assert len(set(r['clip'] for r in meta['layouts']))==len(meta['layouts'])
    else:
        assert tuple(meta['groups'])==SKILLS and len(meta['layouts'])==(296 if split=='original' else 888)
    assert hashlib.sha256((cache/'collision.obj').read_bytes()).hexdigest()==meta['collision_sha256']
    if role=='teacher_extra':
        meta['layouts']=[r for r in meta['layouts'] if 'climb' in r['group']]
    cfg = configuration(argparse.Namespace(manifest=cache/'preprocessed.json',root=directory,
        iterations=30000,save_interval=500,num_mini_batches=96,seed=37,
        num_envs=len(meta['layouts']),label='paired_eval',teacher=TEACHER))
    term=cfg.command.setup_terms['motion_command']
    m=term.params['motion_config']
    term.params['motion_config']=replace(m,noise_to_initial_pose=replace(m.noise_to_initial_pose,overall_noise_scale=0.))
    cfg=replace(cfg,curriculum=replace(cfg.curriculum,step_terms={},reset_terms={}),
        randomization=replace(cfg.randomization,setup_terms={},step_terms={},reset_terms={}),
        observation=replace(cfg.observation,groups={k:replace(g,enable_noise=False)
                                                for k,g in cfg.observation.groups.items()}),
        simulator=replace(cfg.simulator,config=replace(cfg.simulator.config,
             sim=replace(cfg.simulator.config.sim,max_episode_length_s=120.))))
    print('CAMERA',cfg.observation.groups['depth_camera'].terms['depth_cam'].params,flush=True)
    setup_simulator_imports(cfg)
    return cfg,meta,directory


@torch.no_grad()
def run(env,cfg,role,meta,out):
    cmd = env.command_manager.get_state('motion_command')
    if role in ('teacher','teacher_extra'):
        from policy_bridge import load_bridge
        sha=hashlib.sha256(TEACHER.read_bytes()).hexdigest()
        assert sha=='bda9ac3bf135ab9aede0c817fb86541545c75492c04e3fd2e201da3f282b71ec'
        model=load_bridge(env,TEACHER,False)
        # Build clip boundaries while the PHP loader is still in single-file mode.
        model.cmd=TeacherCommand(cmd)
        assert model.actor.scan_points_xy.shape==(289,2)
        assert torch.allclose(model.actor.ref_q0.flatten(),env.default_dof_pos_base[0,model.to_party],atol=1e-5)
    else:
        assert role=='student'
        (model,),hashes=load_models(env,cfg,[STUDENT],out)
        sha=hashes[STUDENT]
    print('POLICY',role,sha,flush=True)
    env.set_is_evaluating()
    cmd.motion=ClipView(cmd.motion)
    rows=meta['layouts']
    ids=torch.tensor([r['clip'] if meta['split']=='raw' else r['slot'] for r in rows],device=env.device)
    starts=cmd.motion.motion_start_idx[ids]
    stops=cmd.motion.motion_end_idx[ids]
    assert starts.tolist()==[r['start'] for r in rows] and stops.tolist()==[r['end_exclusive'] for r in rows]
    assert abs(env.dt-.02)<1e-6 and torch.allclose(env.action_scales,torch.ones_like(env.action_scales))
    assert not env._update_tasks_before_termination and cmd.motion_cfg.resample_on_motion_end
    sim=env.simulator
    assert sim.scene.env_origins.abs().max()<1e-5
    lengths=stops-starts-2
    obs=initial_observation(env,cmd,ids)
    assert torch.equal(cmd.time_steps,starts+1)
    if role.startswith('teacher'): assert torch.equal(model.cmd.motion_ids,ids)
    assert obs['depth_camera']['depth_cam'].shape==(len(rows),58,87)
    state=torch.cat([sim.robot_root_states[:,:13],sim.dof_pos,sim.dof_vel],dim=1).cpu().numpy().copy()
    rec=Recorder(env,cmd,cfg,[dict(origin=[0.,0.,0.])]*len(rows))
    names=list(sim.contact_sensor.body_names)
    print('CONTACT_SENSOR',names,flush=True)
    links=[i for i,n in enumerate(names) if any(x in n for x in ('wrist_yaw','hand_palm','sphere_hand','knee','ankle_roll','foot_contact','pelvis','torso'))]
    print('FIELDS',rec.keys,rec.limits,'FORCE',[names[i] for i in links],flush=True)
    assert len(rec.limbs)==4 and 'ankle' in rec.keys[2] and 'wrist' in rec.keys[4]
    check=env._check_termination
    ends=torch.full_like(ids,-1)
    snapshots=[]
    limits=torch.tensor(rec.limits,device=env.device)

    def capture(t):
        rec.add(lengths>=t)
        actual,ref,errors,_=rec.frames.pop()
        pos=cmd.robot_body_pos_w[:,rec.limbs]
        quat=cmd.robot_body_quat_w[:,rec.limbs[2:]][:,:,[3,0,1,2]]
        force=sim.contact_sensor.data.net_forces_w[:,links]
        snapshots.append(torch.cat((actual,ref,errors,pos.flatten(1),quat.flatten(1),force.flatten(1)),dim=1))
        return errors

    def observe():
        check()
        errors=capture(len(snapshots))
        assert torch.equal(env.termination_manager.terminated.bool(),(errors>limits).any(1))
        assert not env.time_out_buf.any()
        env.reset_buf.zero_()

    capture(0)
    env._check_termination=observe
    try:
        for t in range(1,int(lengths.max())+1):
            if role.startswith('teacher'):
                a=model.act()
            else:
                a=model.act_inference({'actor_obs':obs['actor_obs'],'depth_obs':obs['depth_camera']['depth_cam']})
            assert a.shape==(len(rows),29) and torch.isfinite(a).all()
            obs,_,done,_=env.step({'actions':a})
            assert not done.any()
            ends[(ends<0)&cmd.motion_end_reset.bool()]=t
            if t%200==0: print('FRAME',t,'pending',int((ends<0).sum()),flush=True)
    finally:
        env._check_termination=check
    assert torch.equal(ends,lengths) and len(snapshots)==1+int(lengths.max())
    x=torch.stack(snapshots).cpu().numpy()
    assert x.shape[-1]==98+3*len(links) and np.isfinite(x).all()
    save(x,rows,env,rec,role,sha,out,lengths.cpu().numpy(),state,[names[i] for i in links],meta)


def save(x,rows,env,rec,role,sha,out,duration,state,names,meta):
    x[np.arange(len(x))[:,None]>duration[None,:]]=0
    errors=x[:,:,72:78]
    masks={}
    for tag,scale in [('strict',1.),('at_ckpt',1+(STUDENT-1000)/9000),('loose',2.)]:
        bad=(errors>(np.asarray(rec.limits,np.float32)*scale)).any(-1)
        bad[0]=False
        masks[tag]=bad.argmax(0)
        print('TRACK',tag,[sum(masks[tag][j]==0 for j,r in enumerate(rows) if r['group']==group)
                           for group in SKILLS],flush=True)
    shape=(len(x),len(rows),2)
    climb=[j for j,r in enumerate(rows) if 'climb' in r['group']]
    dest=out/(role+'.npz')
    tmp=out/(role+'.part.npz')
    np.savez_compressed(tmp,root=x[:,:,:7],ref=x[:,:,36:39],duration=duration,dt=env.dt,
        ankles=x[:,:,78:84].reshape(*shape,3),wrist=x[:,:,84:90].reshape(*shape,3),
        wrist_quat=x[:,:,90:98].reshape(*shape,4),force=x[:,:,98:].reshape(*shape[:2],len(names),3),
        force_names=names,errors=errors,fields=rec.keys,limits=rec.limits,sha=sha,init=state,
        mesh=meta['collision_sha256'],dofs=env.robot_config.dof_names,slots=[r['slot'] for r in rows],**masks)
    np.savez_compressed(out/(role+'_climbs.npz'),state=x[:,climb,:36],reference=x[:,climb,36:72],
        slots=[rows[j]['slot'] for j in climb],names=np.asarray(env.robot_config.dof_names),sha=sha)
    tmp.replace(dest)
    print('PAIRED_DONE',role,meta['split'],dest.stat().st_size,flush=True)


if __name__=='__main__':
    role,split=sys.argv[1:]
    sys.argv=sys.argv[:1]
    torch.set_num_threads(3)
    try:
        cfg,meta,out=setup(split,role)
        env,device,app=setup_simulation_environment(cfg)
        run(env,cfg,role,meta,out)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)
