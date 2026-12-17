import json,os
from pathlib import Path
import numpy as np
from partymimic.robot import get_robot
from php_height import build

root=Path(os.environ["PHP_LAYOUT_DIR"])
cfg=json.loads((root/"manifest.json").read_text())
out=root/"party_clips"
out.mkdir(exist_ok=True)
robot=get_robot("g1php")
with np.load(cfg["motion"]) as f:
    order=[list(f["joint_names"]).index(k)+7 for k in robot.joint_names]
    pos,rot,joints=f["body_pos_w"][:,:1],f["body_quat_w"][:,:1],f["joint_pos"][:,order]
    start=0
    for c in cfg["clips"]:
        end=start+c["frames"]
        np.savez(out/("php_%04d.npz"%c["clip"]),fps=[50],body_pos_w=pos[start:end],body_quat_w=rot[start:end],
                 joint_pos=joints[start:end])
        start=end
    assert end==len(pos)
(out/"terrain.json").write_text("{}")
build()

