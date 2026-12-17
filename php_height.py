"""Sparse cells accelerate exact projected-triangle height queries on both GPUs."""
from pathlib import Path
import numpy as np
import torch
from collections import defaultdict

import os
root=Path(os.environ['PHP_LAYOUT_DIR'])
def build():
    data=np.load(root/'surfaces.npz')
    tris=np.split(data['faces'], data['ends'][:-1])
    all_planes=[np.zeros(9)]
    index=[]; origins=[]; cells=[]
    for triangles in tris:
        mapping=defaultdict(list)
        for triangle in triangles:
            t=triangle.astype(float)
            a,b,c=t
            uv=np.column_stack((b[:2]-a[:2],c[:2]-a[:2]))
            if abs(np.linalg.det(uv))<1e-9 or t[:,2].max()<.00001: continue
            inv=np.linalg.inv(uv)
            u=np.r_[inv[0],-inv[0]@a[:2]]
            v=np.r_[inv[1],-inv[1]@a[:2]]
            z=(b[2]-a[2])*u+(c[2]-a[2])*v+[0,0,a[2]]
            idx=len(all_planes)
            all_planes.append(np.r_[u,v,z])
            lo=np.floor(t[:,:2].min(0)*4).astype(int)
            hi=np.floor(t[:,:2].max(0)*4).astype(int)
            for x in range(lo[0],hi[0]+1):
                for y in range(lo[1],hi[1]+1):
                    mapping[x,y].append(idx)
        xy=np.array(list(mapping) or [[0,0]])
        lo=xy.min(0); nx,ny=xy.max(0)-lo+1
        origins.append([lo[0],lo[1],nx,ny,len(cells)])
        for x in range(lo[0],lo[0]+nx):
            for y in range(lo[1],lo[1]+ny):
                cells.append(mapping[x,y])
    arr=np.zeros((len(cells),max(map(len,cells))),dtype=np.int32)
    for i,ls in enumerate(cells): arr[i,:len(ls)]=ls
    np.savez(root/'height_tables.npz',origins=origins,cells=arr,planes=np.array(all_planes))
    print('tables',arr.shape,len(all_planes),flush=True)
tables={}
def setup():
    db=np.load(root/'height_tables.npz')
    for d in range(torch.cuda.device_count()):
        tables[d]=tuple(torch.as_tensor(db[k],device=f'cuda:{d}',dtype=dtype) for k,dtype in [('origins',torch.long),('cells',torch.int32),('planes',torch.float32)])
def top_reference(boxes,x,y,soft=0.0):
    origins,cells,planes=tables[x.device.index]
    lid=boxes[...,0,0].long()
    y=torch.where(boxes[...,0,1:2]<0,-y,y)
    loc=origins[lid]
    gx=(x*4).floor().long()-loc[...,0:1]; gy=(y*4).floor().long()-loc[...,1:2]
    nx,ny=loc[...,2:3],loc[...,3:4]
    valid=(gx>=0)&(gx<nx)&(gy>=0)&(gy<ny)
    offset=loc[...,4:5]+gx.clamp_min(0).minimum(nx-1)*ny+gy.clamp_min(0).minimum(ny-1)
    coeff=planes[cells[offset].long()]
    x=x.unsqueeze(-1); y=y.unsqueeze(-1)
    u=coeff[...,0]*x+coeff[...,1]*y+coeff[...,2]
    v=coeff[...,3]*x+coeff[...,4]*y+coeff[...,5]
    z=coeff[...,6]*x+coeff[...,7]*y+coeff[...,8]
    result=torch.where((u>=0)&(v>=0)&(u+v<=1),z,0.).amax(-1).clamp_min(0.)
    return torch.where(valid,result,0.)
def top(boxes,x,y,soft=0.):
    from raster_query import ray
    slot=boxes[...,0,0].long()
    y=torch.where(boxes[...,0,1:2]<0,-y,y)
    return ray(slot,x,y,*tables[x.device.index])[0]
def mirror(boxes):
    out=boxes.clone()
    out[...,1]=-out[...,1]
    return out
if __name__=='__main__':build()
