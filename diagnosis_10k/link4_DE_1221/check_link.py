from types import SimpleNamespace as NS
import torch
from link_task import LinkTask

def check(path):
    torch.set_num_threads(1);N=4096;zeros=torch.zeros
    sim=NS(robot_root_states=zeros(N,13),dof_pos=zeros(N,29),dof_vel=zeros(N,29),dof_state=zeros(N,29,2),_rigid_body_pos=zeros(N,2,3),contact_forces=zeros(N,2,3))
    env=NS(num_envs=N,simulator=sim,robot_config=NS(body_names=['left_ankle_roll_link','right_ankle_roll_link']),default_dof_pos=zeros(N,29),reset_buf=torch.ones(N,dtype=torch.long),time_out_buf=torch.ones(N,dtype=torch.bool),episode_length_buf=torch.full((N,),60,dtype=torch.long))
    t=LinkTask(env,NS(device='cpu',motion_end_reset=zeros(N,dtype=torch.bool)),path);t.reset(torch.arange(N));n=t.n
    assert n==614 and t.parts==(205,205,102,102)
    assert torch.bincount(t.group).tolist()==[69,136,69,136,34,68,34,68]
    assert t.code().unique().tolist()==[1,6]
    assert not sim.robot_root_states[n:].any() and env.reset_buf[n:].all()
    ids=torch.arange(N);pair=~t.has_third;tri=t.triple;quad=t.quad
    r=sim.robot_root_states[:n];foot=sim._rigid_body_pos[:n];sim.contact_forces[:n,:,2]=50
    def reset():
        t.reset(ids)
        foot[:,:,1]=r[:,None,1];foot[:,:,2]=.035
        foot[:,:,0]=r[:,None,0]
        env.episode_length_buf[:n]=60
    reset()
    obs=torch.zeros(n,58);t.critic_features(obs)
    assert not obs[pair,29:].any() and (obs[tri,31]>.2).all()
    assert not obs[~quad,39:].any() and (obs[quad,41]>.2).all()
    assert torch.allclose(obs[quad,31],torch.full_like(obs[quad,31], .35/3))
    # Starting on obstacle 2 must not bypass obstacle 1 or earn a top.
    r[:,0]=t.lane[:,8];foot[:,:,0]=r[:,None,0];foot[:,:,2]=t.lane[:,10:11]+.035
    t.step();assert env.reset_buf[:n].all() and not t.top.any()
    reset();t.sums.zero_()
    def clear(j,rows):
        x,_,z,_,_,far=t.lane[:,2+6*j:8+6*j].unbind(1)
        r[rows,0]=x[rows];foot[rows,:,0]=x[rows,None];foot[rows,:,2]=z[rows,None]+.035;t.step()
        assert t.top[rows,j].all() and not t.cleared[rows,j].any()
        r[rows,0]=far[rows]+.28;foot[rows,:,0]=far[rows,None]+.2;foot[rows,0,2]=.035;t.step()
        assert not t.cleared[rows,j].any() and not env.reset_buf[:n].any()
        foot[rows,1,2]=.035;t.step()
        assert t.cleared[rows,j].all() and not env.reset_buf[:n].any()
    clear(0,slice(None));clear(1,slice(None))
    # Passing each shorter route's finish cannot end a longer route early.
    r[t.has_third,0]=t.lane[t.has_third,13]+1.6
    for _ in range(25):t.step()
    assert not env.reset_buf[:n].any() and not t.hold.any()
    assert not t.top[:,2:].any() and not t.cleared[:,2:].any()
    clear(2,t.has_third)
    # The last step of clear has no motion and zero velocity, hence only the pass bonus.
    assert (t.reward[tri]==1.4).all() and (t.reward[quad]==1.).all()
    assert not t.top[pair,2].any() and not t.recovery_age[pair,2].any()
    r[quad,0]=t.lane[quad,19]+1.6
    for _ in range(25):t.step()
    assert not env.reset_buf[:n].any() and not t.hold.any()
    assert not t.top[:,3].any() and not t.cleared[:,3].any()
    clear(3,quad)
    assert (t.reward[quad]==1.4).all() and not t.recovery_age[~quad,3].any()
    t.critic_features(obs)
    assert (obs[quad,45:49]==1).all() and not obs[~quad,39:].any()
    for mask,col in [(pair,13),(tri,19),(quad,25)]:
        r[mask,0]=t.lane[mask,col]+1.6
    for _ in range(24):t.step()
    assert not env.reset_buf[:n].any();t.step()
    assert env.reset_buf.all() and env.time_out_buf[n:].all() and not t.fault
    counts=torch.bincount(t.group)
    assert (t.sums[:,:6]==counts[:,None]).all() and not t.sums[:4,10:].any()
    assert (t.sums[4:,10:12]==counts[4:,None]).all()
    assert (t.sums[6:,12:14]==counts[6:,None]).all() and not t.sums[:6,12:].any()
    # Jump directly past the final obstacle without foot contact.
    reset();clear(0,slice(None));clear(1,slice(None));clear(2,t.has_third)
    r[quad,0]=t.lane[quad,25]+.65;t.step()
    assert torch.equal(env.reset_buf[:n].bool(),quad) and not t.top[:,3].any()
    reset();clear(0,slice(None));clear(1,slice(None))
    r[t.has_third,0]=t.lane[t.has_third,19]+.65;t.step()
    assert torch.equal(env.reset_buf[:n].bool(),t.has_third) and not t.top[:,2].any()
    # Exercise 20 s, 32 s and 45 s limits independently of the stall timer.
    reset()
    for elapsed,expected in [(1000,pair),(1600,~quad),(2249,~quad),(2250,torch.ones_like(pair))]:
        t.last_move.fill_(elapsed);env.episode_length_buf[:n]=elapsed;t.step()
        assert torch.equal(env.reset_buf[:n].bool(),expected)
    reset();r[:,0]=t.lane[:,7]+.65;sim.contact_forces.zero_();t.step()
    assert env.reset_buf.all() and not t.top.any() and (t.reward<0).all()
    print('QUAD_CONTACT_ORDER_HOLD_OK',t.parts,flush=True)
    t.reset(torch.arange(N));r[:,7]=t.vref
    active=torch.zeros_like(t.cleared);active[:,0]=True
    y=torch.full((n,),.2);up=torch.ones(n);fail=torch.zeros(n,dtype=torch.bool)
    r[:,8]=.6;r[:,10]=2.0
    bonus,spin,drift,_=t.recovery_terms(r,y,up,active,fail)
    assert spin.min()>0 and drift.min()>0 and not bonus.any()
    r[:,8]=-.6
    assert not t.recovery_terms(r,y,up,active,fail)[2].any()
    r[:,8]=0;r[:,10]=0;r[:,7]=0
    for i in range(6):assert not t.recovery_terms(r,y,up,active,fail)[0].any()
    r[:,7]=t.vref
    bonuses=sum(t.recovery_terms(r,y,up,active,fail)[0] for i in range(12))
    assert torch.allclose(bonuses,torch.full_like(bonuses,.2))
    from keep import masked_mse
    pred=torch.ones(4,29,requires_grad=True)
    masked_mse(pred,torch.zeros_like(pred),torch.tensor([0,1,1,0])).backward()
    assert not pred.grad[[0,3]].any() and pred.grad[[1,2]].min()>0
    print('RECOVERY_AND_MASK_OK',flush=True)
    print('CONTACT_AND_BYPASS_OK',n,flush=True)
