import torch
from partymimic.rotations import mat_to_6d,mv3,mm3

TERRAIN_SAMPLES=289
OBS_FIELDS=(("command_q",29,0.),("command_qd",29,0.),("reference_p",3,.25),
            ("reference_rotation",6,.05),("base_v",3,.5),("base_w",3,.2),
            ("joint_pos",29,.01),("joint_vel",29,.5),("last_action",29,0.))

def policy_input(p,R,root_R,v,w,q,qd,previous,default,ref_p,ref_R,ref_q,ref_qd,height):
    rt=R.transpose(-1,-2)
    return torch.cat((ref_q,ref_qd,mv3(rt,ref_p-p),mat_to_6d(mm3(rt,ref_R)),
                      mv3(root_R.transpose(-1,-2),v),mv3(root_R.transpose(-1,-2),w),q-default,qd,previous,height),-1)


