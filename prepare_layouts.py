"""Build the PHP collision meshes and one shared reference per clip. Run inside the PHP environment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import trimesh
from wbt_training.training_runs.motion_convert import convert
from wbt_training.utils.obstacle_helpers import sample_obstacle, save_obstacles_to_file

ROOT = Path(__file__).resolve().parent
VARIANTS = {"train": 64, "validation": 1, "confirmation": 1, "test": 1}
BASE = ["locomotion", "low-step", "high-step", "low-climb-76", "high-climb-76"]

def inputs(fixture):
    specs = json.loads((ROOT / "additional_skill_scenarios.json").read_text())["scenarios"]
    releases = json.loads((ROOT / "source_pinned/release-assets.json").read_text())["components"]
    groups = []
    for name in BASE:
        files = releases["motions-" + name]["files"]
        expected = [p for p in files if p["path"].endswith("_motion.npz")]
        found = {p.name: p for p in (ROOT / "original" / name).rglob("*_motion.npz")}
        if fixture and not found:
            continue
        if {Path(p["path"]).name for p in expected} != set(found):
            raise ValueError(f"Incomplete official bundle {name}: {len(found)}/{len(expected)}")
        groups.append((name, [found[k] for k in sorted(found)]))
    for group in specs:
        name = group["scenario"]
        paths = [ROOT / "motions" / name / (c["name"] + "_motion.npz") for c in group["configs"]]
        if fixture:
            paths = [p for p in paths if p.with_name(p.name.replace("_motion.npz","_terrain.npy")).is_file()]
        if paths:
            groups.append((name, paths))
    if not groups or (not fixture and sum(len(p) for _,p in groups) != 533):
        raise ValueError("Incomplete motion set")
    return [(name,p) for name,paths in groups for p in (paths[:1] if fixture else paths)]

def prepare(out, fixture, without_94=False):
    from wbt_training.config_values.robot_config import G1_29DOF_JOINT_NAMES, G1_32BODY_NAMES
    entries = inputs(fixture)
    source_slots = {}
    if without_94:
        source = json.loads((ROOT / "layouts" / "manifest.json").read_text())
        paths = {c["clip"]: c["source"] for c in source["clips"]}
        source_slots = {(paths[r["clip"]], r["split"], r["variant"]): r for r in source["layouts"]}
        entries = [(g,p) for g,p in entries if g not in {"low_speed_climb_94","high_speed_climb_94"}]
        if len(entries) != 498:
            raise ValueError("Expected 498 retained reference clips")
    fields = ["joint_pos","joint_vel","body_pos_w","body_quat_w","body_lin_vel_w","body_ang_vel_w"]
    arrays = {key: [] for key in fields + ["motion_ends","motion_idxs"]}
    clips, all_meshes, triangles, rows = [], [], [], []
    names = list(dict.fromkeys(g for g, _ in entries))
    variants = [(split, i) for split,n in VARIANTS.items() for i in range(n)]
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for clip_id,(group,path) in enumerate(entries):
            terrain_path = path.with_name(path.name.replace("_motion.npz","_terrain.npy"))
            if not terrain_path.exists() and group != "locomotion":
                raise FileNotFoundError(terrain_path)
            boxes = np.load(terrain_path) if terrain_path.exists() else np.empty((0,1,10))
            with np.load(path) as raw:
                converted = raw["joint_pos"].shape[1] == 29
            ref = Path(scratch)/"converted.npz" if converted else path
            if converted and not convert(str(path),str(ref)):
                raise ValueError(path)
            with np.load(ref) as data:
                if list(data["joint_names"]) != list(G1_29DOF_JOINT_NAMES) or list(data["body_names"]) != list(G1_32BODY_NAMES):
                    raise ValueError(f"Unrecognized joint/body order in {path}")
                length = len(data["joint_pos"])
                assert int(data["fps"].item()) == 50
                for key in fields:
                    val = data[key].astype(np.float32)
                    if val.shape[0] != length or not np.isfinite(val).all(): raise ValueError((path,key))
                    arrays[key].append(val)
                xy = arrays["body_pos_w"][-1][:,0,:2]
            end = np.zeros(length,dtype=bool)
            end[-1] = True
            arrays["motion_ends"].append(end)
            arrays["motion_idxs"].append(np.full(length,names.index(group),np.int64))
            clips.append(dict(clip=clip_id,group=group,name=path.stem,frames=length,source=str(path)))
            # Each variant uses PHP's candidate sampler and PHP's yaw / vertex perturbations.
            for j,(split,index) in enumerate(variants):
                slot = j*len(entries)+clip_id
                original = source_slots[(str(path),split,index)] if without_94 else None
                seed = original["seed"] if original else 471531 + slot
                np.random.seed(seed)
                torch.manual_seed(seed)
                state = torch.zeros(1,len(boxes),10)
                if len(boxes):
                    sample_obstacle([0],torch.zeros(1,dtype=torch.long),torch.from_numpy(boxes).float(),
                                    torch.tensor([0,len(boxes)]),state,torch.zeros(1,2))
                # Generate local geometry before applying the world translation.
                _,mesh = save_obstacles_to_file(state,np.zeros((1,3)),env_spacing=1.)
                faces = mesh.triangles
                # The pinned exporter appends twelve floor faces after all object faces.
                if len(faces) != (len(boxes)+1)*12 or faces[-12:,:,2].max() > 1e-6:
                    raise ValueError(f"Unexpected PHP mesh order: {path}")
                tri = faces[:-12].copy()
                origin = np.array(original["origin"] if original else [(slot%192)*64., (slot//192)*64.,0.])
                if np.abs(xy).max()>28 or (len(tri) and np.abs(tri[:,:,:2]).max()>28):
                    raise ValueError(f"Terrain cell would overlap for {path}")
                if len(tri):
                    all_meshes.append(trimesh.Trimesh(vertices=(tri+origin).reshape(-1,3),
                                    faces=np.arange(3*len(tri)).reshape(-1,3),process=False))
                triangles.append((slot,tri.astype(np.float32)))
                rows.append(dict(slot=slot,clip=clip_id,variant=index,split=split,seed=seed,origin=origin.tolist(),
                                 obstacles=len(boxes),geometry=hashlib.sha256(tri.round(5).tobytes()).hexdigest()))
                if original and rows[-1]["geometry"] != original["geometry"]:
                    raise ValueError(f"Retained geometry changed for {path}: {split} {index}")
    rows.sort(key=lambda r:r["slot"])
    for clip in clips:
        keys=[r["geometry"] for r in rows if r["clip"]==clip["clip"] and r["obstacles"]]
        if len(set(keys))!=len(keys): raise ValueError(f"Repeated obstacle geometry: {clip}")
    origins=np.array([r["origin"] for r in rows])
    floor=trimesh.creation.box(extents=[origins[:,0].max()+128,origins[:,1].max()+128,.1])
    floor.apply_translation([origins[:,0].max()/2,origins[:,1].max()/2,-.05])
    meshfile=out/"collision.obj"
    trimesh.util.concatenate([floor]+all_meshes).export(meshfile)
    lengths=[len(a) for _,a in sorted(triangles,key=lambda x:x[0])]
    np.savez(out/"surfaces.npz",faces=np.concatenate([a for _,a in sorted(triangles,key=lambda x:x[0])]),
             ends=np.cumsum(lengths))
    motionfile=out/"motions.npz"
    np.savez(motionfile,**{k:np.concatenate(v) for k,v in arrays.items()},fps=[50],
             joint_names=list(G1_29DOF_JOINT_NAMES),body_names=list(G1_32BODY_NAMES))
    manifest=dict(fixture=fixture,groups=names,clips=clips,layouts=rows,variants=VARIANTS,
                  collision=str(meshfile),motion=str(motionfile),sha256=hashlib.sha256(meshfile.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(manifest))
    print("READY",len(clips),dict(Counter(r["split"] for r in rows)),flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixture",action="store_true")
    parser.add_argument("--without-94",action="store_true")
    args=parser.parse_args()
    if args.fixture and args.without_94:
        parser.error("--without-94 requires the complete source dataset")
    dest=ROOT/("layouts_no94" if args.without_94 else "fixture_layouts" if args.fixture else "layouts")
    if dest.exists(): raise FileExistsError(dest)
    scratch=Path(tempfile.mkdtemp(dir=ROOT,prefix=dest.name+"-"))
    prepare(scratch,args.fixture,args.without_94)
    data=json.loads((scratch/"manifest.json").read_text())
    for field in ("collision","motion"): data[field]=str(dest/Path(data[field]).name)
    (scratch/"manifest.json").write_text(json.dumps(data))
    scratch.rename(dest)

