from types import SimpleNamespace as NS
import torch
from link_task import LinkTask

def check(path):
    torch.set_num_threads(1);N=100;zeros=torch.zeros
    sim=NS(robot_root_states=zeros(N,13),dof_pos=zeros(N,29),dof_vel=zeros(N,29),dof_state=zeros(N,29,2),_rigid_body_pos=zeros(N,2,3),contact_forces=zeros(N,2,3))
    env=NS(num_envs=N,simulator=sim,robot_config=NS(body_names=['left_ankle_roll_link','right_ankle_roll_link']),default_dof_pos=zeros(N,29),reset_buf=torch.ones(N,dtype=torch.long),time_out_buf=torch.ones(N,dtype=torch.bool),episode_length_buf=torch.full((N,),60,dtype=torch.long))
    t=LinkTask(env,NS(device='cpu',motion_end_reset=zeros(N,dtype=torch.bool)),path);t.reset(torch.arange(N));n=t.n
    assert t.code().unique().tolist()==[1,6]
    r=sim.robot_root_states[:n];foot=sim._rigid_body_pos[:n];sim.contact_forces[:n,:,2]=50
    foot[:,:,1]=r[:,None,1]
    for j in (0,1):
        x,_,z,_,_,far=t.lane[:,2+6*j:8+6*j].unbind(1)
        r[:,0]=x;foot[:,:,0]=x[:,None];foot[:,:,2]=z[:,None]+.035;t.step()
        assert t.top[:,j].all() and not t.cleared[:,j].any()
        r[:,0]=far+.28;foot[:,:,0]=far[:,None]+.2;foot[:,0,2]=.035;t.step();assert not t.cleared[:,j].any()
        foot[:,1,2]=.035;t.step();assert t.cleared[:,j].all() and not env.reset_buf[:n].any()
    r[:,0]=far+1.6
    for _ in range(24):t.step()
    assert not env.reset_buf[:n].any();t.step();assert env.reset_buf.all() and env.time_out_buf[n:].all() and not t.fault
    t.reset(torch.arange(N));r[:,0]=t.lane[:,7]+.65;sim.contact_forces.zero_();t.step()
    assert env.reset_buf.all() and not t.top.any() and (t.reward<0).all()
    print('CONTACT_AND_BYPASS_OK',n,flush=True)
