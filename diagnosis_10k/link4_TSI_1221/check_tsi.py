"""Exercise a real LinkTask plus a delayed camera overwritten on reset."""
from types import SimpleNamespace as NS
import torch
from link_task import LinkTask
from transition import ThirdLanding


def check_transition(path):
    N=4096; K=614; z=torch.zeros
    sim=NS(robot_root_states=z(N,13),dof_pos=z(N,29),dof_vel=z(N,29),dof_state=z(N,29,2),
           _rigid_body_pos=z(N,2,3),contact_forces=z(N,2,3))
    sim.contact_forces[:,:,2]=50.
    cam=NS(depth_buffer=z(K,6,58,87),_cached_output=z(K,58,87),latency_frame_range=(3,4),
           reset_episodes=torch.zeros(K,dtype=torch.bool),_prev_time_step=z(K,dtype=torch.long))
    a=NS(action=z(N,29),prev_action=z(N,29))
    obs={'actor_obs':z(K,107),'critic_obs':z(K,125),'depth_camera':{'depth_cam':z(K,58,87)}}
    cmd=NS(device='cpu',motion_end_reset=z(N,dtype=torch.bool),time_steps=torch.ones(N,dtype=torch.long))
    e=NS(num_envs=N,simulator=sim,robot_config=NS(body_names=['left_ankle_roll_link','right_ankle_roll_link']),
         default_dof_pos=z(N,29),reset_buf=torch.ones(N,dtype=torch.long),time_out_buf=z(N,dtype=torch.bool),
         episode_length_buf=z(N,dtype=torch.long),action_manager=a,obs_buf_dict=obs,
         observation_manager=NS(_term_instances={'depth_camera':{'depth_cam':cam}}))
    t=LinkTask(e,cmd,path)
    t.tsi=b=ThirdLanding(t)
    t.reset(torch.arange(N));e.episode_length_buf[:K]=470;t.last_move[:]=465
    fast=513;slow=512;bad=514
    chosen=torch.tensor([fast,slow,bad]); r=sim.robot_root_states; feet=sim._rigid_body_pos
    assert t.fast[fast] and not t.fast[slow] and t.fast[bad]
    t.top[chosen,:3]=True;t.cleared[chosen,:2]=True;t.land[chosen,:2]=True
    r[chosen,0]=t.lane[chosen,19]+.31;r[fast,8]=.79;r[bad,1]+=1.95
    feet[chosen,:,0]=r[chosen,None,0];feet[chosen,:,1]=t.lane[chosen,1,None];feet[chosen,:,2]=.035
    t.step();assert b.capture.nonzero().flatten().tolist()==[fast] and e.reset_buf[bad]
    sim.dof_vel[fast]=.25;sim.dof_pos[fast]=.4;a.action[fast]=.56;a.prev_action[fast]=-.75
    cam.depth_buffer[fast]=torch.arange(6)[:,None,None];cam._cached_output[fast]=2.
    obs['actor_obs'][fast]=.13;obs['critic_obs'][fast]=.17
    b.after_observations();assert b.stats()['saved']==1
    origin=r[fast].clone();lane=t.lane[fast].clone()
    # End an original episode and simulate ordinary action and image resets.
    e.episode_length_buf[chosen]=0;e.reset_buf[chosen]=1;a.action.zero_();a.prev_action.zero_()
    t.reset(chosen);cam.depth_buffer[chosen]=8;cam._cached_output[chosen]=8;cam.reset_episodes[chosen]=True
    obs['actor_obs'].zero_();obs['critic_obs'].zero_();b.after_observations()
    assert b.stats()['verified']==1 and b.replay.nonzero().flatten().tolist()==[fast]
    assert torch.equal(t.lane[fast],lane) and torch.equal(r[fast],origin)
    assert t.code()[fast]==6 and t.code()[slow]==0 and t.offset[fast]==470 and e.episode_length_buf[fast]==0
    assert (a.action[fast]==.56).all() and (a.prev_action[fast]==-.75).all() and (sim.dof_vel[fast]==.25).all()
    assert not cam.reset_episodes[fast] and (cam.depth_buffer[fast,:,0,0]==torch.arange(6)).all()
    assert (obs['depth_camera']['depth_cam'][fast]==2).all() and (cam.depth_buffer[slow]==8).all()
    assert (obs['actor_obs'][fast]==.13).all() and (obs['critic_obs'][fast]==.17).all()
    assert t.recovery_age[fast,2]==1 and not t.top[fast,3] and t.max_x[fast]==origin[0]
    old=t.sums.clone();e.episode_length_buf[fast]+=1;t.step()
    assert t.reward[fast]==0 and not e.reset_buf[fast] and not b.capture.any()
    assert (t.sums[7,10:]==old[7,10:]).all()
    # Click through a bypass without touching the final box. Only TSI records it.
    r[fast,0]=t.lane[fast,25]+.8;t.step();assert e.reset_buf[fast] and b.replay_counts[7]==1
    assert t.sums[7,0]==old[7,0]
    e.episode_length_buf[fast]=0;t.reset(torch.tensor([fast]));b.after_observations()
    assert not b.replay.any() and not t.offset.any() and t.code()[fast]==0 and not t.cleared[fast].any()
    assert b.stats()['restored']==1 and not t.fault
    print('HIGH_ONLY_ONE_RETRY_HISTORY_RESET_COUNTS_OK',flush=True)
