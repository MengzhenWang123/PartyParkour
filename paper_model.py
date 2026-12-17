"""Fields shared by the real and imagined PHP teacher. Joint vectors use PartyMimic order."""
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from partymimic import terrain
from partymimic.mdp import MDP,invariant_features
from partymimic.rotations import mat_to_6d,mv3,mm3,quat_to_mat

from observation import policy_input,OBS_FIELDS,TERRAIN_SAMPLES

def configure_terrain():
    # WorldModel.inputs and Critic use the same physical height signal as the policy.
    terrain.SCAN_X=terrain.SCAN_Y=(-.8,.8,17)
    terrain.scan_points=native_scan_points
    terrain.SCAN_DIM=TERRAIN_SAMPLES
    terrain.scan=paper_scan

def native_scan_points(device):
    line=torch.arange(-.8,.8+1e-9,.1,device=device)
    return torch.stack(torch.meshgrid(line,line,indexing="xy"),dim=-1).reshape(-1,2)

def paper_scan(S,boxes):
    from physical_height import world_height
    return world_height(S,boxes)

class PaperMDP(MDP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.base_obs_dim=sum(width for _,width,_ in OBS_FIELDS)
        self.obs_dim=self.base_obs_dim+TERRAIN_SAMPLES
        self.obs_noise=self.default_q.new_tensor([level for _,width,level in OBS_FIELDS for i in range(width)])

    def obs(self,S,a_prev,xi,f):
        return self.obs_from_height(S,a_prev,xi,f,paper_scan(S,xi[...,-terrain.XI_DIM:]))

    def obs_from_height(self,S,a_prev,xi,f,height):
        p,R,v,w,q,qd=S
        off,axes=self.kin.pose(R,q,[self.php_torso])
        return policy_input(p+off[...,0,:],axes[...,0,:,:],R,v,w,q,qd,a_prev,
                            self.default_q+xi[...,1:30],self.motion.body_p[f,self.php_torso],
                            self.motion.body_R[f,self.php_torso],self.motion.q[f],self.motion.qd[f],height)

class ContactTermination(nn.Module):
    def __init__(self, n_bodies):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(71+29+TERRAIN_SAMPLES,192),nn.SiLU(),nn.Linear(192,n_bodies+1))

    def forward(self,S,a,height):
        return self.net(torch.cat((invariant_features(S),a,height),dim=-1))

def apply_recorded_refs(motion,robot,directory):
    import json
    manifest=json.loads((directory/'manifest.json').read_text())
    with np.load(manifest['motion']) as data:
        if motion.clip_len.tolist()!=[c['frames'] for c in manifest['clips']]:
            raise ValueError("50 Hz clip/frame mapping changed")
        joints=[list(data['joint_names']).index(n) for n in robot.joint_names]
        bodies=[list(data['body_names']).index(n) for n in robot.tracked_bodies]
        def tensor(key,select):
            return torch.as_tensor(data[key][select].copy(),device=motion.device,dtype=torch.float32)
        motion.q=tensor('joint_pos',(slice(None),np.array(joints)+7))
        motion.qd=tensor('joint_vel',(slice(None),np.array(joints)+6))
        bp=tensor('body_pos_w',(slice(None),bodies))
        bR=quat_to_mat(tensor('body_quat_w',(slice(None),bodies)))
        bv=tensor('body_lin_vel_w',(slice(None),bodies))
        bw=tensor('body_ang_vel_w',(slice(None),bodies))
        pelvis=list(robot.tracked_bodies).index("pelvis")
        motion.root_p,motion.root_R,motion.root_v,motion.root_w=bp[:,pelvis],bR[:,pelvis],bv[:,pelvis],bw[:,pelvis]
        rt=motion.root_R.transpose(-1,-2)
        motion.root_v_local=mv3(rt,motion.root_v)
        motion.root_w_local=mv3(rt,motion.root_w)
        motion.body_p,motion.body_R,motion.body_v,motion.body_w=bp,bR,bv,bw
        motion.lazy_fk=False

