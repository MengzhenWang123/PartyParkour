"""Score tracking counterfactually and keep simulating each first clip to its end."""
import json
import os
import sys
import traceback
import numpy as np
import torch
from eval_vision45 import BASE, ClipView, initial_observation, setup, load_models
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from record_pair import Recorder


@torch.no_grad()
def run(env,cfg,assets,k,out):
    (model,), hashes = load_models(env,cfg,[k],out)
    env.set_is_evaluating()
    cmd = env.command_manager.get_state('motion_command')
    cmd.motion = ClipView(cmd.motion)
    rows = assets['layouts']
    assert cmd.motion.motion_start_idx.tolist() == [r['start'] for r in rows]
    assert cmd.motion.motion_end_idx.tolist() == [r['end_exclusive'] for r in rows]
    assert not env._update_tasks_before_termination and cmd.motion_cfg.resample_on_motion_end
    assert env.simulator.scene.env_origins.abs().max() < 1.e-5
    ids = torch.arange(env.num_envs,device=env.device)
    starts = cmd.motion.motion_start_idx
    lengths = cmd.motion.motion_end_idx - starts - 2
    obs = initial_observation(env,cmd,ids)
    assert torch.equal(cmd.time_steps,starts+1)
    rec = Recorder(env,cmd,cfg,[dict(origin=[0.,0.,0.])]*len(rows))
    check = env._check_termination
    ends = torch.full_like(ids,-1)
    snapshots = []
    def capture(t):
        rec.add(lengths>=t)
        actual,ref,errors,_ = rec.frames.pop()
        ankles = cmd.robot_body_pos_w[:,rec.limbs[:2],:]
        snapshots.append(torch.cat((actual,ref,errors,ankles.flatten(1)),dim=-1))
        return errors
    capture(0)
    limits = torch.tensor(rec.limits,device=env.device)
    def observe():
        check()
        t = len(snapshots)
        errors = capture(t)
        hard = env.termination_manager.terminated.bool()
        if not torch.equal(hard, (errors>limits).any(1)):
            raise RuntimeError('Tracking flags disagree with simulator')
        if env.time_out_buf.any(): raise RuntimeError('Timeout during replay')
        env.reset_buf.zero_()
    env._check_termination = observe
    try:
        for t in range(1,int(lengths.max())+1):
            a = model.act_inference({'actor_obs':obs['actor_obs'],'depth_obs':obs['depth_camera']['depth_cam']})
            assert torch.isfinite(a).all()
            obs,_,done,_ = env.step({'actions':a})
            assert not done.any()
            ends[(ends<0) & cmd.motion_end_reset.bool()] = t
            if t%200==0: print('FRAME',t,'pending',int((ends<0).sum()),flush=True)
    finally:
        env._check_termination=check
    assert torch.equal(ends,lengths) and len(snapshots)==1+int(lengths.max())
    x = torch.stack(snapshots).cpu().numpy()
    assert x.shape[-1]==84 and np.isfinite(x).all()
    write_files(x,rows,env,rec,k,hashes[k],out,lengths.cpu().numpy())


def write_files(x,rows,env,rec,k,sha,out,duration):
    live = np.arange(len(x))[:,None] <= duration[None,:]
    x[~live] = 0
    errors = x[:,:,72:78]
    masks = {}
    for label,multiplier in [('strict',1.),('at_ckpt',1+np.clip((k-1000)/9000,0,1)),('loose',2.)]:
        outside = (errors > (np.asarray(rec.limits,np.float32)*multiplier)).any(-1)
        outside[0] = False
        masks[label] = outside.argmax(0)
        print(label,'finished',int((masks[label]==0).sum()),flush=True)
    np.savez_compressed(out/f'traces_{k}.npz',root=x[:,:,:7],ref=x[:,:,36:39],
        ankles=x[:,:,78:].reshape(len(x),len(rows),2,3),duration=duration,dt=env.dt,
        errors=errors,fields=rec.keys,limits=rec.limits,sha=sha,**masks)
    print('TRACES_READY',flush=True)
    climb = np.asarray([r['slot'] for r in rows if 'climb' in r['group']])
    np.savez_compressed(out/f'climbs_{k}.npz',state=x[:,climb,:36],reference=x[:,climb,36:72],
        slots=climb,names=np.array(env.robot_config.dof_names),sha=sha)
    print('VIDEOS_READY',flush=True)


if __name__=='__main__':
    k = int(sys.argv[1])
    sys.argv=sys.argv[:1]
    torch.set_num_threads(3)
    out = BASE / 'eval'
    cfg,assets=setup([k])
    try:
        env,device,app=setup_simulation_environment(cfg)
        run(env,cfg,assets,k,out)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)
