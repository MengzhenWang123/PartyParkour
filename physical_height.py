"""Query Isaac's exported Warp mesh in imagined rollouts with piecewise planar gradients."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import warp as wp

meshes={}
origins={}

@wp.kernel
def _height_kernel(mesh:wp.uint64,x:wp.array(dtype=float),y:wp.array(dtype=float),
                   h:wp.array(dtype=float),dx:wp.array(dtype=float),dy:wp.array(dtype=float)):
    i=wp.tid()
    hit=wp.mesh_query_ray(mesh,wp.vec3(x[i],y[i],5.),wp.vec3(0.,0.,-1.),1000.)
    h[i]=0.
    dx[i]=0.
    dy[i]=0.
    if hit.result:
        h[i]=wp.max(0.,5.-hit.t)
        if wp.abs(hit.normal[2])>1.e-6 and h[i]>0.:
            dx[i]=-hit.normal[0]/hit.normal[2]
            dy[i]=-hit.normal[1]/hit.normal[2]

def setup():
    root=Path(os.environ["PHP_LAYOUT_DIR"])
    meta=json.loads((root/"manifest.json").read_text())
    db=root/"isaac_triangles.npz"
    with np.load(db) as f:
        if str(f["source"])!=meta["sha256"]: raise ValueError("Height mesh mismatch")
        xyz,indices=f["points"],f["indices"].reshape(-1)
    wp.init()
    for k in range(torch.cuda.device_count()):
        dev=f"cuda:{k}"
        meshes[k]=wp.Mesh(wp.array(xyz,dtype=wp.vec3,device=dev),wp.array(indices,dtype=wp.int32,device=dev))
        origins[k]=torch.tensor([r["origin"][:2] for r in meta["layouts"]],dtype=torch.float32,device=dev)

@torch.library.custom_op("php_physical::sample",mutates_args=())
def sample(x:torch.Tensor,y:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    x,y=x.contiguous(),y.contiguous()
    out=tuple(torch.empty_like(x) for _ in range(3))
    stream=wp.stream_from_torch(torch.cuda.current_stream(x.device))
    wp.launch(_height_kernel,dim=x.numel(),inputs=[meshes[x.device.index].id,wp.from_torch(x.reshape(-1)),
        wp.from_torch(y.reshape(-1)),*(wp.from_torch(z.reshape(-1)) for z in out)],device=str(x.device),stream=stream)
    return out

@sample.register_fake
def _(x,y):
    return tuple(torch.empty_like(x) for _ in range(3))

def ctx_setup(ctx,inputs,output):
    ctx.save_for_backward(output[1],output[2])
    ctx.mark_non_differentiable(output[1],output[2])

def gradient(ctx,g,gx,gy):
    dx,dy=ctx.saved_tensors
    return g*dx,g*dy
sample.register_autograd(gradient,setup_context=ctx_setup)

def world_height(S,box):
    from partymimic import terrain
    p,R=S[:2]
    ids=box[...,0].long()
    origin=origins[p.device.index][ids]
    pos=p[...,:2]+origin
    heading=torch.atan2(R[...,1,0],R[...,0,0]).unsqueeze(-1)
    cs,sn=heading.cos(),heading.sin()
    points=terrain.scan_points(p.device)
    x=(cs*points[:,0]-sn*points[:,1])+pos[...,0:1]
    y=(sn*points[:,0]+cs*points[:,1])+pos[...,1:2]
    return p[...,2:3]-sample(x,y)[0]-.5

