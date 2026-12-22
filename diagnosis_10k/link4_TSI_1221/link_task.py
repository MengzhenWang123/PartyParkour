"""TSI: real third landings on high-speed four-obstacle training rows only."""
import numpy as np
import torch

class LinkTask:
    def __init__(self,env,cmd,folder):
        self.env=env;self.cmd=cmd;device=cmd.device
        self.n=n=2*round(env.num_envs*.075)
        assert env.num_envs == 4096 and n == 614
        self.parts = (205, 205, 102, 102)
        layouts = np.load(folder/'lanes.npy')
        assert layouts.shape == (512, 26) and np.isfinite(layouts).all()
        assert not layouts[:256,14:].any() and not layouts[:384,20:].any()
        heights = np.array([[.35,.76,0,0], [.76,.35,0,0], [.76,.35,.76,0], [.35,.76,.35,.76]])
        assert np.allclose(layouts[:,4::6], np.repeat(heights,128,axis=0))
        self.lanes = torch.as_tensor(layouts, device=device, dtype=torch.float32)
        self.lane = torch.zeros((n,26), device=device)
        idx = torch.arange(n, device=device)
        # Within each block, every third row starts a low-speed rollout.
        pattern = torch.cat([idx.new_full((size,), k) for k,size in enumerate(self.parts)])
        offsets = idx.new_tensor([0,205,410,512])
        self.fast = (idx-offsets[pattern]) % 3 != 0
        self.group = pattern*2 + self.fast.long()
        self.triple = pattern == 2
        self.quad = pattern == 3
        self.has_third = self.triple | self.quad
        self.last_idx = 1 + self.has_third.long() + self.quad.long()
        self.active_box = torch.arange(4,device=device)[None,:] <= self.last_idx[:,None]
        self.limit = idx.new_tensor([1000,1000,1600,2250])[pattern]
        self.vref=torch.where(self.fast,2.,1.)
        self.top=torch.zeros(n,4,dtype=torch.bool,device=device)
        self.land=torch.zeros(n,4,2,dtype=torch.bool,device=device)
        self.cleared=self.top.clone();self.hold=torch.zeros_like(idx)
        self.wait=torch.zeros_like(idx);self.max_x=torch.zeros(n,device=device)
        self.last_move=torch.zeros_like(idx);self.best_x=self.max_x.clone()
        # Each pattern has low/high rows. Preserve D columns 0:12 and append fourth top/pass.
        self.sums=torch.zeros(8,14,device=device,dtype=torch.float64)
        self.feet=[env.robot_config.body_names.index(side+'_ankle_roll_link') for side in ('left','right')]
        self.recovery_age=torch.zeros((n,4),dtype=torch.long,device=device)
        self.recovered=torch.zeros_like(self.cleared)
        self.streak=torch.zeros_like(self.recovery_age)
        self.recovery_stats=torch.zeros(8,6,dtype=torch.float64,device=device)
        self.tsi=None
        self.offset=torch.zeros_like(idx)
        self.fault=torch.zeros((),dtype=torch.bool,device=device)

    def reset(self,ids):
        ids=ids[ids<self.n];sim=self.env.simulator
        lane=self.lanes[self.group[ids]*64+torch.randint(64,ids.shape,device=ids.device)]
        self.offset[ids]=0
        self.lane[ids]=lane;self.top[ids]=False;self.land[ids]=False;self.cleared[ids]=False
        self.recovery_age[ids]=0;self.recovered[ids]=False;self.streak[ids]=0
        self.wait[ids]=torch.randint(12,51,ids.shape,device=ids.device)
        self.max_x[ids]=lane[:,0];self.best_x[ids]=lane[:,0];self.last_move[ids]=0;self.hold[ids]=0
        sim.robot_root_states[ids,:13]=0.;sim.robot_root_states[ids,:2]=lane[:,:2]
        sim.robot_root_states[ids,2]=.78;sim.robot_root_states[ids,6]=1.
        sim.dof_pos[ids]=self.env.default_dof_pos[ids];sim.dof_vel[ids]=0.
        sim.dof_state[ids,:,0]=self.env.default_dof_pos[ids];sim.dof_state[ids,:,1]=0.

        if self.tsi is not None:self.tsi.reset(ids)

    def code(self):
        # 与部署的离散方向指令一致，不给 actor 输入关卡标签或绝对位置。
        y=self.env.simulator.robot_root_states[:self.n,1]-self.lane[:,1]
        turn=torch.where(y>.55,3,torch.where(y<-.55,1,0))+(y.abs()>1.25).long()
        return torch.where((self.env.episode_length_buf[:self.n]+self.offset)<self.wait,0,1+5*self.fast.long()+turn)

    def step(self):
        env=self.env;sim=env.simulator;n=self.n;r=sim.robot_root_states[:n]
        x,y,z=r[:,0],r[:,1]-self.lane[:,1],r[:,2]
        up=1-2*(r[:,3].square()+r[:,4].square())
        elapsed=env.episode_length_buf[:n]+self.offset;active=elapsed>self.wait
        feet=sim._rigid_body_pos[:n,self.feet];fz=feet[:,:,2]-.035
        loaded=sim.contact_forces[:n,self.feet,2]>5.
        boxes=self.lane[:,2:].reshape(n,4,6)
        cx,length,height,c,s,far=boxes.unbind(2)
        dx=feet[:,None,:,0]-cx[:,:,None];dy=feet[:,None,:,1]-self.lane[:,None,1:2]
        u=c[:,:,None]*dx+s[:,:,None]*dy;v=c[:,:,None]*dy-s[:,:,None]*dx
        hit=((u.abs()<=length[:,:,None]/2+.05)&(v.abs()<=.80)&loaded[:,None,:]&
             ((fz[:,None,:]-height[:,:,None]).abs()<=.06)).any(2)
        hit&=self.active_box
        hit[:,1:]&=self.cleared[:,:-1]
        first_hit=hit&~self.top;self.top|=hit
        self.land|=self.top[:,:,None] & (feet[:,None,:,0]>=far[:,:,None]) & (dy.abs()<1.1) & loaded[:,None,:] & (fz[:,None,:].abs()<=.08)
        passed=self.land.all(2)&(x[:,None]>far+.1)&(up[:,None]>.42)&(z[:,None]>.43)
        new=passed&~self.cleared;self.cleared|=passed
        stable=(z>.48)&(up>.70)&(y.abs()<1.25)
        final_far=far.gather(1,self.last_idx[:,None]).squeeze(1)
        complete=(self.cleared | ~self.active_box).all(1)
        self.hold=torch.where(complete&(x>final_far+1.5)&stable,self.hold+1,0)
        success=self.hold>=25
        moved=x>self.best_x+.15
        self.last_move=torch.where(moved,elapsed,self.last_move);self.best_x=torch.where(moved,x,self.best_x)
        bypass=(self.active_box & ~self.top & (x[:,None]>far+.55)).any(1)
        fall=(z<.28)|(up<-.15)|(y.abs()>1.8)|(x<self.lane[:,0]-.85)
        expired=(elapsed>=self.limit)|((elapsed-self.last_move)>240)|(x>final_far+4.)
        fail=~success&(fall|bypass|expired)
        # 增量只奖励新的前进距离。站住不走、绕行、反复踩顶均不能反复得分。
        progress=(x-self.max_x).clamp(0,.08);self.max_x=torch.maximum(x,self.max_x)
        speed=torch.exp(-.8*(r[:,7]-self.vref).square()-.5*r[:,8].square())
        tracking=torch.exp(-1.8*y.square())*up.clamp(0,1)
        standing=.02*(1.5*tracking-.2*r[:,7:9].square().sum(1))
        reward=torch.where(active,progress/self.vref*(1.7+1.1*speed+1.6*tracking)-.012*y.square(),standing)
        # A third obstacle on a four-obstacle route is worth one intermediate pass.
        middle=(new[:,1]&self.has_third).float()+(new[:,2]&self.quad).float()
        last=new.gather(1,self.last_idx[:,None]).squeeze(1)
        reward+=.65*first_hit.sum(1)+new[:,0].float()+middle+1.4*last.float()+2.*success.float()-1.3*fail.float()
        # Footfall may be staggered. Start one 25-frame window per obstacle only
        # after both feet have touched down and the root has passed its far edge.
        # End the first window early if the next obstacle is already mounted.
        self.recovery_age.add_(self.cleared.long()).clamp_(max=26)
        window=(self.recovery_age>0)&(self.recovery_age<=25)
        window[:,:-1]&=~self.top[:,1:]
        bonus,spin,drift,earned=self.recovery_terms(r,y,up,window,fail)
        self.reward=reward+bonus-spin-drift
        metrics=torch.stack((new.sum(1),window.any(1),earned,bonus,spin,drift),1)
        env.reset_buf[:n]=(success|fail).to(env.reset_buf.dtype);env.time_out_buf[:n]=False
        row=torch.stack((success|fail,first_hit[:,0],new[:,0],first_hit[:,1],new[:,1],success,fall,bypass,expired,active,first_hit[:,2],new[:,2],first_hit[:,3],new[:,3]),1)
        if self.tsi is not None:
            full=self.tsi.on_step(new[:,2],success|fail,row)
            row=row*full[:,None]
            metrics=metrics*full[:,None]
        self.recovery_stats.index_add_(0,self.group,metrics.double())
        self.sums.index_add_(0,self.group,row.double())
        self.fault.logical_or_(~torch.isfinite(self.reward).all()|self.cmd.motion_end_reset[:n].any())

    def recovery_terms(self,r,y,up,window,fail):
        # World root velocities. Yaw is free. No charge for moving back toward
        # the centerline. Cap both terms so an awkward landing still pays off.
        active=window.any(1)
        roll_pitch=r[:,10:12].norm(dim=1)
        outward=(r[:,8]*y.sign()).clamp_min(0.)
        spin=.004*(roll_pitch-1.5).clamp(0,1.5).square()*active
        drift=.012*(outward-.15).clamp(0,.8).square()*active*(y.abs()>.05)
        ready=(up>.85)&(r[:,2]>.53)&(roll_pitch<1.5)&(y.abs()<.55)
        ready&=(r[:,8].abs()<.45)&(r[:,7]>.45*self.vref)&(r[:,7]<1.6*self.vref)&~fail
        self.streak=torch.where(window&ready[:,None],self.streak+1,0)
        hit=(self.streak>=5)&~self.recovered
        self.recovered|=hit
        earned=hit.any(1)
        return .20*earned.float(),spin,drift,earned

    def critic_features(self,val):
        # 29 joint angles + 29 rates. D occupies 0:39, the last obstacle adds 39:49.
        assert val.shape[1]>=49
        n=self.n;env=self.env;r=env.simulator.robot_root_states[:n]
        g=self.lane[:,2:].reshape(n,4,6).clone()
        g[:,:,0]-=r[:,0,None];g[:,:,5]-=r[:,0,None]
        g=g.clamp(-6,6)/3
        val[:,:12]=g[:,:2].flatten(1)
        val[:,12]=r[:,1]-self.lane[:,1];val[:,13]=self.vref/2
        val[:,14:16]=self.top[:,:2];val[:,16:18]=self.cleared[:,:2]
        val[:,18]=(env.episode_length_buf[:n]+self.offset)<self.wait
        val[:,19:23]=r[:,3:7];val[:,23]=r[:,2]
        val[:,24:28]=self.land[:,:2].flatten(1);val[:,28]=self.hold/25.
        val[:,29:35]=g[:,2]*self.has_third[:,None]
        val[:,35]=self.top[:,2];val[:,36]=self.cleared[:,2]
        val[:,37:39]=self.land[:,2]
        val[:,39:45]=g[:,3]*self.quad[:,None]
        val[:,45]=self.top[:,3];val[:,46]=self.cleared[:,3]
        val[:,47:49]=self.land[:,3]

    def install(self,probs):
        env=self.env;cmd=self.cmd;n=self.n
        assert not env._update_tasks_before_termination and cmd.motion_cfg.resample_on_motion_end
        assert not cmd.motion.motion_ends[1].item() and abs(env.dt-.02)<1e-6
        from transition import ThirdLanding
        self.tsi=ThirdLanding(self)
        self.tsi.install()
        edges=torch.tensor(probs[:-1],device=cmd.device).cumsum(0)
        def sample(ids,count):
            k=torch.searchsorted(edges,torch.rand(count,device=cmd.device),right=True)
            pos=(torch.rand(count,device=cmd.device)*cmd._expert_pool_lengths[k]).long()
            ts=torch.empty_like(k)
            for i,pool in enumerate(cmd._expert_frame_pools):
                mask=k==i;ts[mask]=pool[pos[mask]]
            cmd.motion_ids[ids]=k;cmd.time_steps[ids]=ts
            return torch.zeros_like(ts),torch.full_like(ts,cmd.motion.time_step_total)
        cmd._sample_expert_balanced=sample
        reset0=env.reset_envs_idx
        def reset(env_ids,*args,**kw):
            reset0(env_ids,*args,**kw)
            if env_ids.numel():self.reset(env_ids)
        env.reset_envs_idx=reset
        # Keep the merged NPZ cursor away from clip boundaries on free-running rows only.
        step0=cmd.step
        def advance():
            cmd.time_steps[:n]=0
            step0()
        cmd.step=advance
        obs0=env.observation_manager._compute_term
        def observations(group_name,term_name,term_cfg,**kw):
            val=obs0(group_name,term_name,term_cfg,**kw)
            if group_name=='actor_obs' and term_name=='velocity_command':
                val[:n].zero_().scatter_(1,self.code()[:,None],1.)
            elif group_name=='teacher_obs' and term_name=='which_motion':val[:n]=-1
            elif group_name=='critic_obs' and term_name.startswith('motion_'):
                val[:n]=0.
                if term_name=='motion_command':
                    # Critic-only geometry and phase replace the absent reference at fixed input width.
                    self.critic_features(val[:n])
            return val
        env.observation_manager._compute_term=observations
        terminate0=env._check_termination
        def check():
            terminate0();self.step()
        env._check_termination=check
        # Leave contact, action-rate and joint-limit costs intact. Drop all six reference terms.
        rm=env.reward_manager
        names=[k for k in rm._term_names if k.startswith('motion_')]
        assert len(names)==6 and set(rm._term_names)-set(names)=={'action_rate_l2','limits_dof_pos','undesired_contacts'}
        def masked(fn):
            def call(*args,**kw):
                value=fn(*args,**kw).clone();value[:n]=0.;return value
            return call
        for name in names:
            table=rm._term_instances if name in rm._term_instances else rm._term_funcs
            table[name]=masked(table[name])
        original=env._compute_reward
        def reward():
            original();env.rew_buf[:n]+=self.reward
        env._compute_reward=reward
