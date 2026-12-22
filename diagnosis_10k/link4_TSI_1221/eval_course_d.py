"""Replay a TSI-trained student from standing on 24 full Isaac lanes per speed.

Run via isaac.sh with positional arguments STEP low|high [SEED].
Seed 123 reuses B's archived geometry. Other seeds get separate output folders.
"""
from pathlib import Path
import sys,os,shlex,time,traceback,copy,hashlib,json

d=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(d))
import numpy as np,torch

run=Path(os.environ['LINK_OUT'])
variant=os.environ['LINK_VARIANT']
if not __debug__ or variant != 'E' or not run.is_absolute() or (d/'vision45') not in run.resolve().parents:
    raise ValueError('Expected an absolute LINK_OUT under vision45 and LINK_VARIANT=E')
STEPS=range(26500,31001,500)
reference=d/'vision45/courseB_1219_21500'
parent_sha='f340d47088f7011751f5e4a30c4a698f6c7b63c2d8f7824af15a5d57fce8a390'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verified_checkpoint(step):
    assert step in STEPS
    ckpt=run/f'model_{step}.pt'
    with (run/'rank0.jsonl').open() as records:
        # The trainer may be appending later updates. Stop at the completed save.
        for line in records:
            record=json.loads(line)
            if record['iteration']==step and record['tag']=='SAVED' and record['rank']==0:
                break
        else:
            raise RuntimeError(f'Waiting for rank 0 SAVED record for {step}')
    sha=digest(ckpt)
    assert sha==record['sha']
    state=torch.load(ckpt, map_location='cpu', weights_only=False)
    assert state['iter']==step and state['link4']['parent_sha']==parent_sha
    assert state['link4']['layout_sha']==digest(run/'lanes.npy')
    assert state['link4']['variant']==variant and tuple(state['link4']['parts'])==(205,205,102,102)
    return ckpt,sha


def expected_lanes(author,speed,seed):
    if seed==123:
        assert digest(reference/'expected.json')=='e66f4ffc56d40b16ca6b5a489c1ecb995df6b5610e4881e7a2a2b92e2f73776c'
        return json.loads((reference/'expected.json').read_text())[speed]
    course=author.build_parkour_course('multi_course',24,speed_mode=speed,seed=seed,
                                       yaw_max_deg=20.,build_mesh=False)
    return [dict(lane_id=l.lane_id,goal_x=l.goal_x,
                 obstacles=[o.layout(l.origin_y) for o in l.obstacles]) for l in course.lanes]


def main():
 from cross_lane import author,g1_wbt_terrain_warp_distill_finetune
 if not __debug__ or len(sys.argv) not in (3,4):
  raise ValueError('Run with assertions enabled: eval_course_d.py STEP low|high [SEED]')
 step=int(sys.argv[1]);speed=sys.argv[2];seed=int(sys.argv[3]) if len(sys.argv)==4 else 123
 assert step in STEPS and speed in ('low','high') and 0<=seed<2**31
 ckpt,sha=verified_checkpoint(step)
 assert torch.cuda.device_count()==1 and digest(d/'cross_lane_parkour_course.py')=='946d43756b5a71687016a6be351b0e456606b843e67cb91e02edf4bb492c0084'
 template=reference/'cross_lane_template.npz'
 assert digest(template)=='12d526429c718a581779ab833406db018e89f7d1977ef86cb56dad895b4c4154'
 expected=expected_lanes(author,speed,seed)
 p=run/'course'/str(step)
 if seed!=123:p=p/f'seed_{seed}'
 kit_dir=p/f'kit_{speed}';kit_dir.mkdir(parents=True,exist_ok=True)
 kit=shlex.split(os.environ['PHP_KIT_ARGS']);kit[kit.index('--portable-root')+1]=str(kit_dir)
 os.environ['PHP_KIT_ARGS']=shlex.join([*kit,f'--/log/file={kit_dir}/isaac.log'])
 cfg0=copy.deepcopy(g1_wbt_terrain_warp_distill_finetune);author.load_saved_experiment_config=lambda _:(cfg0,None)
 setup,loader,reset,update=author.setup_simulation_environment,author._load_student_inference_policy,author._reset_robots_to_lanes,author._update_velocity_commands
 env=app=dev=None
 def boot(cfg):
  nonlocal env,app,dev
  if env is None:
   from holosoma.utils.sim_utils import setup_simulator_imports
   setup_simulator_imports(cfg);env,dev,app=setup(cfg)
   assert abs(env.dt-.02)<1e-6 and env.num_envs==24 and torch.allclose(env.action_scales,torch.ones_like(env.action_scales))
   sim=env.simulator
   for name in ('left_ankle_roll_link','right_ankle_roll_link','torso_link'):
    assert sim._robot.body_names[int(sim.body_ids[env.robot_config.body_names.index(name)])]==name
  return env,dev,None
 def start(e,course,device):
  for l,m in zip(course.lanes,expected,strict=True):
   assert l.lane_id==m['lane_id'] and abs(l.goal_x-m['goal_x'])<.00051 and l.origin_x==0
   assert [ob.height_z for ob in l.obstacles]==[.35,.76,.35,.76]
   for ob,a in zip(l.obstacles,m['obstacles'],strict=True):
    for key,value in ob.layout(l.origin_y).items():
     assert value==a[key] or (key!='name' and abs(value-a[key])<1e-8)
  reset(e,course,device)
  sim=e.simulator;ids=torch.arange(e.num_envs,device=device);cmd=e.command_manager.get_state('motion_command')
  origin.copy_(torch.as_tensor(course.env_origins(),device=device,dtype=origin.dtype)[:,1]);joints=list(e.robot_config.dof_names)
  assert len(joints)==29 and len(set(joints))==29
  target=e.default_dof_pos.clone();root=sim.robot_root_states[:,:13].clone();root[:,0]=0;root[:,1]=origin;root[:,2]=.78;root[:,3:6]=0;root[:,6]=1;root[:,7:13]=0
  sim.dof_pos[ids]=target;sim.dof_vel[ids]=0
  if getattr(sim,'dof_state',None) is not None:sim.dof_state[ids,:,0]=target;sim.dof_state[ids,:,1]=0
  sim.robot_root_states[ids]=root
  sim.set_actor_root_state_tensor_robots(ids,sim.robot_root_states);e._refresh_envs_after_reset(ids);e.observation_manager.reset(ids);cmd.time_steps[:]=ids*2
  event['q0']=(sim.dof_pos-target).abs().max().item();event['root0']=(sim.robot_root_states[:,:13]-root[:,:13]).abs().max().item();event['dq0']=sim.dof_vel.abs().max().item()
  event['joint_start']=sim.dof_pos[0].tolist();event['joints']=joints;event['root_start']=sim.robot_root_states[0,:13].tolist()
  print('INITIAL',mode,event['q0'],event['root0'],event['dq0'],flush=True)
 def commands(e,course,*,enable_lane_steer,device,elapsed_s=0.):
  update(e,course,enable_lane_steer=enable_lane_steer,device=device,elapsed_s=elapsed_s)
  if round(elapsed_s/.02)<wait:
   z=e.command_manager.get_state('motion_command').motion._vel_cmd;z.zero_();z[:,0]=1.
 def load(config,path,obs_dim,n_actions,device):
  policy,it=loader(config,path,obs_dim,n_actions,device);assert it==step and (obs_dim,n_actions)==(108,29)
  act=policy.act_inference;cmd=env.command_manager.get_state('motion_command')
  def observe(obs):
   if len(frames)%50==0 and torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('GPU headroom')
   x=obs['actor_obs'];depth=obs['depth_obs'];a=act(obs);r=env.simulator.robot_root_states
   if not frames:
    event.update(initial_action=x[0,:29].abs().max().item(),depth_std=depth.std().item(),initial_obs=x[0].tolist())
   frames.append(torch.stack([r[:,0],r[:,1]-origin,x[:,-15:].argmax(1).float(),(x[:,-15:]-cmd.vel_cmd.reshape(24,15)).abs().amax(1),a.abs().amax(1),r[:,2],r[:,7],r[:,8],r[:,10:12].norm(dim=1),1-2*(r[:,3].square()+r[:,4].square())],1))
   time.sleep(.004);return a
  policy.act_inference=observe;return policy,it
 author.setup_simulation_environment=boot;author._load_student_inference_policy=load;author._reset_robots_to_lanes=start;author._update_velocity_commands=commands
 try:
  for mode in ['C']:
   dst=p/f'isaac_{speed}_{mode}.json';tmp=p/f'isaac_{speed}_{mode}.raw.json'
   if dst.exists():
    existing=json.loads(dst.read_text())
    assert (existing['sha'],existing['variant'],existing['seed'],existing['speed_mode'],existing['checkpoint_iter'])==(sha,variant,seed,speed,step)
    assert existing['code']==digest(Path(__file__)) and len(existing['lanes'])==24
    print('REUSED',mode,existing['succeeded'],flush=True)
    continue
   frames=[];event={};wait=49 if mode in ('C','R') else 0
   origin=torch.zeros(24,device='cuda');sys.argv=['isaacpair','--checkpoint',str(ckpt),'--mode','multi_course','--speed-mode',speed,'--num-envs','24','--require-foot-contacts','--seed',str(seed),'--yaw-max-deg','20','--template-motion',str(template),'--output',str(tmp),'--max-episode-s','45']
   author.main();rec=json.loads(tmp.read_text());rec.pop('checkpoint',None);arr=torch.stack(frames).cpu().numpy();assert np.isfinite(arr).all() and arr[:,:,3].max()<1e-5 and rec['num_envs']==24
   assert np.all(arr[:wait,:,2]==0) and np.all(arr[wait,:,2]==(6 if speed=='high' else 1)) and rec['checkpoint_iter']==step
   for i,row in enumerate(rec['lanes']):
    n=round(row['time_s']*50) if row['time_s'] else len(arr);z=arr[:n,i];row.update(x=z[:,0].tolist(),y=z[:,1].tolist(),cmd=z[:,2].astype(int).tolist(),z=z[:,5].tolist(),vx=z[:,6].tolist(),vy=z[:,7].tolist(),rp_speed=z[:,8].tolist(),up=z[:,9].tolist())
   assert max(event[k] for k in ['q0','root0','dq0'])<.0001 and event['depth_std']>0 and len(rec['lanes'])==24
   assert digest(ckpt)==sha and rec['seed']==seed and rec['enable_lane_steer'] and rec['max_episode_s']==45
   assert rec['speed_mode']==speed and rec['yaw_max_deg']==20 and rec['mode']=='multi_course'
   assert sum(rec[k] for k in ('succeeded','failed','timed_out'))==24
   rec.update(start_mode='standing',variant=variant,parent_sha=parent_sha,require_foot_contacts=True,start=event,stand=wait,sha=sha,mode_tag=mode,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
   partial=dst.with_suffix('.part');partial.write_text(json.dumps(rec,allow_nan=False));os.link(partial,dst);partial.unlink();print('SAVED',mode,rec['succeeded'],flush=True)
 except BaseException:
  traceback.print_exc();sys.stderr.flush();os._exit(1)
 finally:
  if app is not None:author.close_simulation_app(app)
if __name__=='__main__':
 try:torch.set_num_threads(3);main()
 except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
