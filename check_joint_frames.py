"""Compare named body positions against independently recomputed G1 forward kinematics."""
import json,os
from pathlib import Path
import numpy as np
import torch
from partymimic.kinematics import Kinematics
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat
root=Path(os.environ["PHP_LAYOUT_DIR"])
m=json.loads((root/"manifest.json").read_text())
r=get_robot("g1php")
kin=Kinematics(r,"cpu")
with np.load(m["motion"]) as data:
    joints=list(data["joint_names"])
    bodies=list(data["body_names"])
    ji=[joints.index(j)+7 for j in r.joint_names]
    bi=[bodies.index(n) for n in r.tracked_bodies]
    pos=data["body_pos_w"]
    quat=data["body_quat_w"][:,0]
    q=data["joint_pos"][:,ji]
ends=np.cumsum([c["frames"] for c in m["clips"]])
starts=np.r_[0,ends[:-1]]
results={}
for group in m["groups"]:
    sel=[i for i,c in enumerate(m["clips"]) if c["group"]==group]
    idx=np.concatenate([np.arange(starts[i],ends[i],11) for i in sel])
    differences=[]
    for ix in np.array_split(idx,max(1,len(idx)//512)):
        p=torch.from_numpy(pos[ix,0])
        R=quat_to_mat(torch.from_numpy(quat[ix]))
        angle=torch.from_numpy(q[ix])
        v=torch.zeros_like(p)
        xyz,*_=kin.forward(p,R,v,v,angle,torch.zeros_like(angle))
        differences.append((xyz-torch.from_numpy(pos[ix][:,bi])).norm(dim=-1).numpy())
    err=np.concatenate(differences)
    results[group]=dict(frames=len(idx),mean_m=err.mean().item(),p99_m=np.quantile(err,.99).item(),
                         max_m=err.max().item(),worst_body=list(r.tracked_bodies)[err.max(0).argmax()])
(root/"joint_fk.json").write_text(json.dumps(results,indent=2))
print(results)

