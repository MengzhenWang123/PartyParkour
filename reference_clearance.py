"""Measure wrist/ankle joint-centre penetration into each true obstacle solid, in reference coordinates."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parent/"layouts"

def depth(points,tri):
    # Intersect a vertical line with the box. Include only points between its bottom and top.
    flat=points.reshape(-1,3)
    hi=np.full(len(flat),-np.inf)
    lo=np.full(len(flat),np.inf)
    for a,b,c in tri:
        edges=np.column_stack((b[:2]-a[:2],c[:2]-a[:2])).astype(float)
        if abs(np.linalg.det(edges))<1e-8: continue
        uv=(flat[:,:2]-a[:2])@np.linalg.inv(edges).T
        mask=(uv[:,0]>=0)&(uv[:,1]>=0)&(uv.sum(1)<=1)
        h=a[2]+uv@(np.array([b[2],c[2]])-a[2])
        hi[mask]=np.maximum(hi[mask],h[mask])
        lo[mask]=np.minimum(lo[mask],h[mask])
    return np.where((flat[:,2]>=lo)&(flat[:,2]<=hi),hi-flat[:,2],0.).reshape(points.shape[:-1])

def surface_depth(points,tri,vertical):
    """Shortest distance to any box face, for joint centres inside the solid."""
    inside=vertical>0
    result=np.zeros_like(vertical)
    if inside.any():
        centres=points[inside]
        minimum=np.full(len(centres),np.inf)
        for triangle in tri:
            closest=trimesh.triangles.closest_point(np.broadcast_to(triangle,(len(centres),3,3)),centres)
            minimum=np.minimum(minimum,np.linalg.norm(closest-centres,axis=1))
        result[inside]=minimum
    return result

meta=json.loads((ROOT/"manifest.json").read_text())
with np.load(meta["motion"]) as f:
    names=list(f["body_names"])
    ids=[names.index(n) for n in ("left_wrist_yaw_link","right_wrist_yaw_link","left_ankle_roll_link","right_ankle_roll_link")]
    points=f["body_pos_w"][:,ids]
    ends=np.flatnonzero(f["motion_ends"])+1
starts=np.r_[0,ends[:-1]]
with np.load(ROOT/"surfaces.npz") as d:
    faces,face_ends=d["faces"],d["ends"]
face_starts=np.r_[0,face_ends[:-1]]
records=[]
train_94=[]
for row in meta["layouts"]:
    k=row["clip"]
    group=meta["clips"][k]["group"]
    if row["split"]!="validation" and not (row["split"]=="train" and "climb_94" in group): continue
    query=points[starts[k]:ends[k]]
    worst=np.zeros(query.shape[:-1])
    nearest=np.zeros_like(worst)
    tris=faces[face_starts[row["slot"]]:face_ends[row["slot"]]]
    for box in tris.reshape(-1,12,3,3):
        vertical=depth(query,box)
        np.maximum(worst,vertical,out=worst)
        np.maximum(nearest,surface_depth(query,box,vertical),out=nearest)
    result=dict(clip=k,group=group,slot=row["slot"],variant=row["variant"],max_wrist_m=float(worst[:,:2].max()),
                wrist_frame=int(worst[:,:2].max(axis=1).argmax()),max_ankle_m=float(worst[:,2:].max()))
    result.update(wrist_inside_surface_m=float(nearest[:,:2].max()),ankle_inside_surface_m=float(nearest[:,2:].max()))
    if row["split"]=="train":
        train_94.append(result)
        continue
    records.append(result)
    source=Path(meta["clips"][k]["source"])
    nominal=source.with_name(source.name.replace("_motion.npz","_terrain.obj"))
    if "climb_94" in records[-1]["group"] and nominal.exists():
        pieces=trimesh.load_mesh(nominal,process=True).split(only_watertight=False)
        boxes=[piece.triangles for piece in pieces if len(piece.faces)>=4 and piece.bounds[1,2]>.1]
        depths=[depth(query,box) for box in boxes]
        if not depths: raise ValueError(nominal)
        nominal_depth=np.maximum.reduce(depths)
        nearest_nominal=np.maximum.reduce([surface_depth(query,box,v) for box,v in zip(boxes,depths)])
        records[-1].update(nominal_max_wrist_m=float(nominal_depth[:,:2].max()),
                           nominal_max_ankle_m=float(nominal_depth[:,2:].max()),
                           nominal_wrist_surface_m=float(nearest_nominal[:,:2].max()),
                           nominal_ankle_surface_m=float(nearest_nominal[:,2:].max()))
summary={}
for group in meta["groups"]:
    cases=[r for r in records if r["group"]==group]
    summary[group]=dict(total=len(cases),wrist_deeper_10cm=sum(r["max_wrist_m"]>.1 for r in cases),
                        peak_wrist_m=max(r["max_wrist_m"] for r in cases))
(ROOT/"reference_clearance.json").write_text(json.dumps(dict(split="validation",summary=summary,cases=records,train_94=train_94),indent=2))
print(summary)

