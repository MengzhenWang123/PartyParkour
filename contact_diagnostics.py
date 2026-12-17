"""Score the learned contact/termination head against observed PhysX labels before resets."""
import torch
from isaac_env import contacts,physical_scan
from partymimic.rotations import quat_to_mat,mat_to_6d,mv3,yaw_mat

class ContactDiagnostics:
    def __init__(self,env,cfg,model,path):
        self.env,self.cfg,self.order=env,cfg,model.to_party
        self.head=torch.jit.load(str(path),map_location=env.device).eval()
        self.table=torch.zeros((27,4),device=env.device,dtype=torch.long)
        self.names=contacts(env,cfg)[1]+["hard_termination"]
        self.allowed=torch.zeros(2,device=env.device,dtype=torch.long)
        self.surfaces=torch.zeros(1,device=env.device,dtype=torch.long)

    @torch.inference_mode()
    def add(self,active):
        e=self.env
        raw=e.simulator.robot_root_states
        R=quat_to_mat(raw[:,[6,3,4,5]])
        t=R.transpose(-1,-2)
        q=e.simulator.dof_pos[:,self.order]
        qd=e.simulator.dof_vel[:,self.order]
        action=e.action_manager.action[:,self.order]*e.action_scales[self.order]
        features=torch.cat((raw[:,2:3],mat_to_6d(yaw_mat(R).transpose(-1,-2)@R),mv3(t,raw[:,7:10]),
                            mv3(t,raw[:,10:13]),q,qd,action,physical_scan(e)),1)
        guess=self.head(features)>0
        truth=torch.cat((contacts(e,self.cfg)[0],e.termination_manager.terminated[:,None].bool()),1)
        for i,mask in enumerate((guess&truth,guess&~truth,~guess&truth,~guess&~truth)):
            self.table[:,i]+=(mask&active[:,None]).sum(0)
        force=e.simulator.contact_forces_history.norm(dim=-1).amax(1)
        for j,fragment in enumerate(("wrist_yaw","ankle_roll")):
            ids=[i for i,n in enumerate(e.simulator.body_names) if fragment in n]
            self.allowed[j]+=((force[:,ids]>1.).any(1)&active).sum()

    def result(self):
        return dict(columns=["true_positive","false_positive","false_negative","true_negative"],
                    labels=dict(zip(self.names,self.table.tolist())),allowed_wrist_ankle_force_steps=self.allowed.tolist())

