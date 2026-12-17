"""Read the highest real collision triangle along each vertical ray with bounded working memory."""
import torch
import triton
import triton.language as tl


@triton.jit
def _query(slot, x, y, origins, cells, planes, height, dx, dy, count,
           POINTS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=i<count
    slot_id=tl.load(slot+i//POINTS,mask=valid,other=0).to(tl.int64)
    px=tl.load(x+i,mask=valid,other=0.)
    py=tl.load(y+i,mask=valid,other=0.)
    row=origins+slot_id*5
    ix=tl.floor(px*4).to(tl.int32)-tl.load(row)
    iy=tl.floor(py*4).to(tl.int32)-tl.load(row+1)
    nx=tl.load(row+2)
    ny=tl.load(row+3)
    active=valid & (ix>=0) & (iy>=0) & (ix<nx) & (iy<ny)
    off=tl.load(row+4)+ix*ny+iy
    z=tl.full((BLOCK,),0.,tl.float32)
    sx=tl.full((BLOCK,),0.,tl.float32)
    sy=tl.full((BLOCK,),0.,tl.float32)
    for k in range(WIDTH):
        idx=tl.load(cells+off*WIDTH+k,mask=active,other=0)
        plane=planes+idx.to(tl.int64)*9
        u=tl.load(plane)*px+tl.load(plane+1)*py+tl.load(plane+2)
        v=tl.load(plane+3)*px+tl.load(plane+4)*py+tl.load(plane+5)
        zx=tl.load(plane+6)
        zy=tl.load(plane+7)
        pz=zx*px+zy*py+tl.load(plane+8)
        hit=active & (idx>0) & (u>=0) & (v>=0) & (u+v<=1) & (pz>z)
        z=tl.where(hit,pz,z)
        sx=tl.where(hit,zx,sx)
        sy=tl.where(hit,zy,sy)
        active=active & (idx>0)
    tl.store(height+i,z,mask=valid)
    tl.store(dx+i,sx,mask=valid)
    tl.store(dy+i,sy,mask=valid)

@torch.library.custom_op("php_terrain::vertical_ray",mutates_args=())
def ray(slot:torch.Tensor,x:torch.Tensor,y:torch.Tensor,origins:torch.Tensor,cells:torch.Tensor,
        planes:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    x,y,slot=x.contiguous(),y.contiguous(),slot.contiguous()
    z,dx,dy=(torch.empty_like(x) for _ in range(3))
    with torch.cuda.device(x.device):
        _query[(triton.cdiv(x.numel(),128),)](slot,x,y,origins,cells,planes,z,dx,dy,x.numel(),
                                              x.shape[-1],cells.shape[-1],128,enable_fp_fusion=False)
    return z,dx,dy

@ray.register_fake
def _(slot,x,y,origins,cells,planes):
    return tuple(torch.empty_like(x) for _ in range(3))

def setup_context(ctx,inputs,output):
    ctx.save_for_backward(output[1],output[2])
    ctx.mark_non_differentiable(output[1],output[2])

def backward(ctx,grad,dx_unused,dy_unused):
    dx,dy=ctx.saved_tensors
    return None,grad*dx,grad*dy,None,None,None

ray.register_autograd(backward,setup_context=setup_context)

