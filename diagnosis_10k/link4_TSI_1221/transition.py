"""One extra on-policy attempt per real high-speed third landing, on its original row."""
import torch


class ThirdLanding:
    fields = ('lane','top','land','cleared','hold','wait','max_x','best_x','last_move',
              'recovery_age','recovered','streak')

    def __init__(self, task):
        self.t = task
        self.env = e = task.env
        assert not getattr(e, '_randomize_ctrl_delay', False)
        self.cam = e.observation_manager._term_instances['depth_camera']['depth_cam']
        assert self.cam.depth_buffer.shape[1:] == (6,58,87)
        assert tuple(self.cam.latency_frame_range) == (3,4)
        self.start = sum(task.parts[:-1])
        self.eligible = task.fast & task.quad
        assert self.eligible.sum().item()==68
        self.replay = torch.zeros_like(task.fast)
        self.valid = torch.zeros_like(task.fast)
        self.capture = torch.zeros_like(task.fast)
        self.restore = torch.empty(0,dtype=torch.long,device=task.fast.device)
        self.bank = {}
        self.replay_counts = torch.zeros(14,dtype=torch.int64,device=task.fast.device)
        self.events = torch.zeros(4,dtype=torch.int64,device=task.fast.device)
        self.errors = torch.zeros(5,device=task.fast.device)
        self.speed_sum = torch.zeros((),device=task.fast.device)

    def install(self):
        # The normal reset writes the root and joints to PhysX, then advances
        # the managers. Only complete observations include the real camera history.
        compute = self.env._compute_observations
        def step():
            compute()
            self.after_observations()
        self.env._compute_observations = step

    def on_step(self, passed_third, done, row):
        full = ~self.replay
        self.capture = (self.eligible & full & passed_third & ~done & ~self.t.top[:,3]
                        & self.t.cleared[:,:3].all(1))
        self.replay_counts += (row.bool() & self.replay[:,None]).long().sum(0)
        # A replay can never re-earn the first three obstacles.
        self.t.fault.logical_or_((self.replay & (row[:,1:5].bool().any(1)|row[:,10:12].bool().any(1))).any())
        return full

    def _write(self, key, src, ids, slots):
        if key not in self.bank:
            self.bank[key] = src.new_empty((self.t.n-self.start,*src.shape[1:]))
        self.bank[key][slots] = src[ids]

    def _save(self, ids):
        e = self.env
        sim = e.simulator
        slots = ids-self.start
        self.t.fault.logical_or_(self.valid[ids].any() | self.replay[ids].any())
        for name in self.fields:
            self._write(name,getattr(self.t,name),ids,slots)
        for key,value in [('root',sim.robot_root_states[:,:13]), ('q',sim.dof_pos), ('dq',sim.dof_vel),
                          ('action',e.action_manager.action), ('previous',e.action_manager.prev_action),
                          ('time',e.episode_length_buf), ('history',self.cam.depth_buffer),
                          ('depth',self.cam._cached_output), ('actor',e.obs_buf_dict['actor_obs']),
                          ('critic',e.obs_buf_dict['critic_obs'])]:
            self._write(key,value,ids,slots)
        self.valid[ids] = True
        self.events[0] += ids.numel()
        self.speed_sum += self.bank['root'][slots,8].abs().sum()
        self.events[3] += (self.bank['root'][slots,8].abs()>.45).long().sum()

    def reset(self, ids):
        # Called after the ordinary reset and before _refresh_envs_after_reset.
        self.replay[ids] = False
        rows = ids[self.valid[ids] & self.eligible[ids]]
        self.restore = rows
        if rows.numel() == 0:
            return
        e = self.env
        sim = e.simulator
        slots = rows-self.start
        b = self.bank
        for name in self.fields:
            getattr(self.t,name)[rows] = b[name][slots]
        # Preserve the course clock without lengthening the new PPO episode.
        self.t.offset[rows] = b['time'][slots]
        sim.robot_root_states[rows,:13] = b['root'][slots]
        sim.dof_pos[rows] = b['q'][slots]
        sim.dof_vel[rows] = b['dq'][slots]
        e.action_manager.action[rows] = b['action'][slots]
        e.action_manager.prev_action[rows] = b['previous'][slots]
        self.replay[rows] = True
        self.valid[rows] = False
        self.events[1] += rows.numel()
        self.t.fault.logical_or_((e.reset_buf[rows]==0).any()|e.time_out_buf[rows].any()|
                                  (e.episode_length_buf[rows]!=0).any())

    def _finish_restore(self, ids):
        # Fresh, zero-length episodes. Restore history AFTER normal reset rendering,
        # avoiding a second camera roll. Next step samples real sensors and actions.
        e = self.env
        sim = e.simulator
        cam = self.cam
        slots = ids-self.start
        b = self.bank
        cam.depth_buffer[ids] = b['history'][slots]
        cam._cached_output[ids] = b['depth'][slots]
        cam.reset_episodes[ids] = False
        cam._prev_time_step[ids] = self.t.cmd.time_steps[ids]
        depth = e.obs_buf_dict['depth_camera']['depth_cam']
        depth[ids] = b['depth'][slots]
        e.obs_buf_dict['actor_obs'][ids] = b['actor'][slots]
        e.obs_buf_dict['critic_obs'][ids] = b['critic'][slots]
        def diff(a,key):
            return (a[ids]-b[key][slots]).abs().max()
        root=sim.robot_root_states[ids,:13]
        ori=(root[:,3:7]*b['root'][slots,3:7]).sum(1).sign()
        root[:,3:7] *= ori[:,None]
        delta=torch.stack([(root-b['root'][slots]).abs().max(),diff(sim.dof_pos,'q'),
                           diff(sim.dof_vel,'dq'),diff(e.action_manager.action,'action'),diff(depth,'depth')])
        self.errors = torch.maximum(self.errors,delta)
        self.events[2] += ids.numel()
        self.t.fault.logical_or_(~torch.isfinite(delta).all() | (delta[1:].max()>1.e-3) |
                                  (delta[0]>.005) | (self.t.code()[ids]==0).any())

    def after_observations(self):
        rows = self.capture.nonzero(as_tuple=False).flatten()
        if rows.numel():
            self._save(rows)
        self.capture.zero_()
        if self.restore.numel():
            self._finish_restore(self.restore)
            self.restore = self.restore[:0]

    def stats(self):
        saved,restored,verified,lateral = self.events.tolist()
        assert saved >= restored == verified and saved-restored==self.valid.sum().item()
        assert not self.t.fault.item(), self.errors.tolist()
        return dict(saved=saved, restored=restored, verified=verified, lateral_gt_045=lateral,
                    mean_abs_vy=self.speed_sum.item()/max(1,saved),max_errors=self.errors.tolist(),
                    counts=self.replay_counts.tolist())
