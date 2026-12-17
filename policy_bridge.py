"""Query the exported unified teacher in Isaac; used for assessment and student labels."""
import json
import torch
from isaac_env import physical_scan
from observation import policy_input,OBS_FIELDS
from partymimic.rotations import mat_to_6d,mv3,quat_to_mat,yaw_mat

class Teacher:
    def __init__(self,env,model,names,noise):
        self.env,self.actor,self.noise=env,model,noise
        self.cmd=env.command_manager.get_state("motion_command")
        if list(self.cmd.motion_cfg.body_name_ref)!=["torso_link"]:
            raise ValueError("Expected the torso-anchored PHP motion command")
        php=list(env.robot_config.dof_names)
        if len(names)!=29 or len(set(names))!=29 or set(names)!=set(php): raise ValueError("Joint name mismatch")
        self.to_party=[php.index(n) for n in names]
        self.to_php=[names.index(n) for n in php]
        self.history=torch.zeros((env.num_envs,10,449),device=env.device)
        self.previous_frame=torch.full((env.num_envs,),-2,device=env.device,dtype=torch.long)
        self.noise_scale=torch.tensor([a for _,n,a in OBS_FIELDS for i in range(n)]+[0.]*289,device=env.device)
        self.offset=torch.arange(1,11,device=env.device)

    @torch.no_grad()
    def act(self,teacher_obs=None,teacher_idx=None):
        env,cmd,order=self.env,self.cmd,self.to_party
        motion=cmd.motion
        f=cmd.time_steps
        root=env.simulator.robot_root_states
        R=quat_to_mat(root[:,[6,3,4,5]])
        reset=(self.previous_frame+1!=f)|(env.episode_length_buf==0)|cmd.motion_end_reset.bool()
        prev=env.action_manager.action[:,order]
        default=env.default_dof_pos[:,order]
        # Recover native teacher action units even when queried in a scaled student environment.
        prev=prev*env.action_scales[order]
        prev=torch.where(reset[:,None],0.,prev)
        ref_R=quat_to_mat(cmd.root_quat_w[:,[3,0,1,2]])
        o=policy_input(cmd.robot_ref_pos_w,quat_to_mat(cmd.robot_ref_quat_w[:,[3,0,1,2]]),R,root[:,7:10],root[:,10:13],env.simulator.dof_pos[:,order],
                       env.simulator.dof_vel[:,order],prev,default,cmd.ref_pos_w,quat_to_mat(cmd.ref_quat_w[:,[3,0,1,2]]),
                       cmd.joint_pos[:,order],cmd.joint_vel[:,order],physical_scan(env))
        if self.noise:
            o=o+(torch.rand_like(o)*2-1)*self.noise_scale
        self.history.copy_(torch.where(reset[:,None,None],o[:,None],torch.cat((self.history[:,1:],o[:,None]),1)))
        self.previous_frame.copy_(f)
        fut=torch.minimum(f[:,None]+self.offset,motion.motion_end_idx[cmd.motion_ids,None]-1)
        idx=fut.flatten()
        root_idx=cmd._root_body_index_in_motion
        p=motion._body_pos_w[idx,root_idx].reshape(-1,10,3)+env.simulator.scene.env_origins[:,None,:]
        rot=quat_to_mat(motion._body_quat_w[idx,root_idx][:,[3,0,1,2]]).reshape(-1,10,3,3)
        rt=rot.transpose(-1,-2)
        ht=yaw_mat(ref_R).transpose(-1,-2)[:,None]
        v=motion._body_lin_vel_w[idx,root_idx].reshape(-1,10,3)
        w=motion._body_ang_vel_w[idx,root_idx].reshape(-1,10,3)
        q=motion.get_joint_pos(idx)[:,order].reshape(-1,10,29)
        qd=motion.get_joint_vel(idx)[:,order].reshape(-1,10,29)
        g=torch.cat((mv3(ht,p-cmd.root_pos_w[:,None]),mat_to_6d(ht@rot),mv3(rt,v),mv3(rt,w),q,qd*.1),-1).flatten(1)
        return (self.actor(self.history,g)/env.action_scales[order])[:,self.to_php]

def load_bridge(env,path,noise=False):
    meta={"teacher.json":""}
    actor=torch.jit.load(str(path),map_location=env.device,_extra_files=meta).eval()
    info=json.loads(meta["teacher.json"])
    if info.get("schema")!="php-torso-native-v2" or info["obs_dim"]!=449:
        raise ValueError("Incompatible teacher observation contract")
    return Teacher(env,actor,info["dof_names"],noise)

