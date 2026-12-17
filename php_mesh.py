"""PHP collision meshes and exact triangle-based heights in PartyMimic."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import torch
import mujoco

ROOT=Path(__file__).resolve().parent
TRI=np.load(ROOT/'triangles.npy')
N,BOX=TRI.shape[:2]
WIDTH=BOX*12
use=np.max(abs(TRI),axis=(-1,-2,-3))>0
slots=np.zeros((N,BOX,12),np.int32)
centers=[np.zeros(3)]
dummy=np.array([[0,0,.01],[.012,0,.01],[0,.013,.01],[0,0,.022]],float)
meshes=[dummy]
for row,i in zip(*np.where(use)):
    tri=TRI[row,i].astype(float)
    inner=np.unique(tri.reshape(-1,3),axis=0).mean(0)
    for t,face in enumerate(tri):
        tetra=np.vstack([inner,face])
        ctr=tetra.mean(0)
        slots[row,i,t]=len(meshes)
        centers.append(ctr)
        meshes.append(tetra-ctr)
centers=np.asarray(centers)
slots=slots.reshape(N,WIDTH)
def add(spec):
    spec.compiler.usethread=False
    for k,verts in enumerate(meshes):
        spec.add_mesh(name=f'php_mesh_{k}',uservert=verts.ravel().tolist())
    # The robot can contact these pieces. Obstacle pieces never collide with each other.
    for g in spec.geoms:
        if g.contype or g.conaffinity: g.conaffinity |= 4
    for i in range(WIDTH):
        body=spec.worldbody.add_body(name=f'php_piece_{i}',mocap=True,pos=[0,0,-20])
        body.add_geom(name=f'php_piece_{i}',type=mujoco.mjtGeom.mjGEOM_MESH,meshname='php_mesh_0',contype=4,conaffinity=0,condim=3)
    print('PHP_SPEC',N,'layouts',len(meshes)-1,'tetrahedra',flush=True)

def attach(env):
    m=env.sim.mj_model
    geom_ids=np.array([m.geom(f'php_piece_{i}').id for i in range(WIDTH)])
    mocap_ids=[m.body_mocapid[m.body(f'php_piece_{i}').id] for i in range(WIDTH)]
    env.terrain_geom=torch.tensor(geom_ids,device=env.device)
    env.terrain_mocap=torch.tensor(mocap_ids,device=env.device)
    ids=np.array([m.mesh(f'php_mesh_{i}').id for i in range(len(meshes))])
    pos=m.mesh_pos[ids]+centers
    rot=m.mesh_quat[ids].copy()
    counts=m.mesh_vertnum[ids]; assert np.all(counts==4)
    verts=m.mesh_vert[m.mesh_vertadr[ids,None]+np.arange(4)]
    # Native MuJoCo centers/rotates mesh assets during compilation. Match those canonical coordinates.
    original=np.asarray(meshes)+centers[:,None,:]
    from scipy.spatial.transform import Rotation
    def mats(q): return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    restored=np.einsum('nij,nkj->nki',mats(rot),verts)+pos[:,None]
    diff=np.linalg.norm(original[:,:,None]-restored[:,None],axis=-1).min(2).max()
    assert diff<.0001,diff
    lo=verts.min(1); hi=verts.max(1)
    size=np.maximum(abs(lo),abs(hi))
    aabb=np.stack([(hi+lo)*.5,(hi-lo)*.5],axis=1)
    radius=np.linalg.norm(verts,axis=-1).max(1)
    # All mocap bodies share a placeholder geom-local transform. Make it identity.
    wpmodel=env.sim.model
    wpmodel.geom_pos[0,env.terrain_geom]=torch.zeros((WIDTH,3),device=env.device)
    identity=torch.zeros((WIDTH,4),device=env.device); identity[:,0]=1
    wpmodel.geom_quat[0,env.terrain_geom]=identity
    pos[0]=[0,0,-20]
    env.sim.expand_model_fields(('geom_dataid','geom_size','geom_aabb','geom_rbound'))
    def expanded(arr,dtype):
        return torch.as_tensor(arr[slots],device=env.device,dtype=dtype)
    env.php_fields=tuple(expanded(a,d) for a,d in [(ids,torch.int32),(pos,torch.float32),(rot,torch.float32),(size,torch.float32),(aabb,torch.float32),(radius,torch.float32)])
    audit=dict(source_sha256=json.loads((ROOT/'manifest.json').read_text())['sha256'],layouts=N,geometry_count=int(len(meshes)-1),
               max_world_vertex_error_m=float(diff),slots_per_env=WIDTH)
    (ROOT/'geometry_audit.json').write_text(json.dumps(audit,indent=2))
    print('PHP_AUDIT',audit,flush=True)
def place(env,boxes,env_ids=None):
    rows=boxes[...,0,0].long()
    mesh,pos,rot,size,aabb,radius=[t[rows] for t in env.php_fields]
    sim=env.sim
    worlds=slice(None) if env_ids is None else env_ids[:,None]
    gids=env.terrain_geom
    sim.model.geom_dataid[worlds,gids]=mesh
    sim.model.geom_size[worlds,gids]=size
    sim.model.geom_aabb[worlds,gids]=aabb
    sim.model.geom_rbound[worlds,gids]=radius
    sim.data.mocap_pos[worlds,env.terrain_mocap]=pos
    sim.data.mocap_quat[worlds,env.terrain_mocap]=rot
