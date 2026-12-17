"""Compare the Isaac terrain mesh and the learner's local geometry at representative box centres and edges."""
import json,os,traceback,sys
from pathlib import Path
import numpy as np
import torch
from isaac_env import build,ROOT
from holosoma.utils.sim_utils import close_simulation_app
from rented_student import initial_observation

def run():
    from isaaclab.utils.warp import raycast_mesh
    from wbt_training.config_values.terrain import height_scan
    from isaac_env import physical_scan
    m=json.loads((root/"manifest.json").read_text())
    with np.load(root/"surfaces.npz") as data: faces,ends=data["faces"],data["ends"]
    starts=np.r_[0,ends[:-1]]
    mesh=env.simulator.scene.sensors["height_scanner"]
    mesh=mesh.meshes[mesh.cfg.mesh_prim_paths[0]]
    np.savez(root/"isaac_triangles.npz",points=mesh.points.numpy(),indices=mesh.indices.numpy(),source=m["sha256"])
    rows=[r for r in m["layouts"] if r["split"]=="validation"]
    coords=[];expected=[];slots=[];local=[]
    for row in rows:
        tris=faces[starts[row["slot"]]:ends[row["slot"]]]
        if len(tris):
            centers=tris.mean(1)[:,:2]
            samples=np.concatenate((centers,centers+np.array([.04,.02])))
        else: samples=np.zeros((1,2))
        height=np.zeros(len(samples))
        for a,b,c in tris:
            edges=np.column_stack((b[:2]-a[:2],c[:2]-a[:2]))
            if abs(np.linalg.det(edges))<1e-8: continue
            uv=(samples-a[:2])@np.linalg.inv(edges).T
            inside=(uv[:,0]>=0)&(uv[:,1]>=0)&(uv.sum(1)<=1)
            z=a[2]+uv@(np.array([b[2],c[2]])-a[2])
            height[inside]=np.maximum(height[inside],z[inside])
        origins=np.array(row["origin"])
        coords.append(np.c_[samples+origins[:2],np.full(len(samples),5.)])
        local.append(samples.astype(np.float32))
        slots.append(np.full(len(samples),row["slot"]))
        expected.append(height)
    world=torch.tensor(np.concatenate(coords),device=env.device,dtype=torch.float32)[None]
    down=torch.zeros_like(world);down[...,2]=-1
    hits=raycast_mesh(world,down,mesh)[0][0,:,2].cpu().numpy()
    errors=np.abs(hits-np.concatenate(expected))
    env.set_is_evaluating()
    initial_observation(env,cmd,torch.arange(env.num_envs,device=env.device))
    native=height_scan(env)
    direct=physical_scan(env)
    result=dict(rays=len(errors),finite=int(np.isfinite(errors).sum()),within_1cm=int((errors<.01).sum()),
                p99_m=float(np.quantile(errors,.99)),max_m=float(errors.max()),
                native_vs_teacher_max_m=float((native-direct).abs().max()),source=m["sha256"])
    np.savez(root/"isaac_ray_oracle.npz",slot=np.concatenate(slots),xy=np.concatenate(local),global_xy=world[0,:,:2].cpu().numpy(),z=hits)
    assert np.isfinite(errors).all() and result["native_vs_teacher_max_m"]<.01,result
    (root/"isaac_mesh_check.json").write_text(json.dumps(result))
    print(result,flush=True)

if __name__=="__main__":
    root=Path(os.environ.get("PHP_LAYOUT_DIR",ROOT/"layouts"))
    env,cmd,app,_,_,_=build(12,"validation",root,clean=True)
    try: run()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    close_simulation_app(app)

