"""保留原双障场地，新增箱、台阶、箱。深度图和物理碰撞共用三角网格。"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent.parent
V = D / 'vision45'
PARENT = '94d491c253a48811d9895b99d1c417d948f043dd7c242a16ade8e50925b4e00d'
FROZEN_SHA = 'e07c0d1e7d4e2b778caf052e20230d571b383e29f14d75be995256493afd387e'
TEACHER = D.parent / 'training/teacher_019000.ts'


def checkpoint(key, *paths):
    if os.environ.get(key):
        return Path(os.environ[key]).expanduser().resolve()
    return next((p for p in paths if p.is_file()), paths[0])


SOURCE = checkpoint('LINK_SOURCE', V/'link2_recovery_B/train/model_21500.pt',
                    V/'courseB_1219_21500/model_21500.pt', V/'link2_recovery_B/model_21500.pt')
FROZEN = checkpoint('LINK_FROZEN', V/'gain20_dual/train/model_16500.pt',
                    V/'course16500_1216/model_16500.pt')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_obj(p, vertices, faces):
    lines = p.read_text().splitlines()
    xyz = np.array([line.split()[1:4] for line in lines if line.startswith('v ')], dtype=np.float32)
    ids = np.array([line.split()[1:4] for line in lines if line.startswith('f ')], dtype=np.int64) - 1
    assert np.allclose(xyz, vertices, rtol=0, atol=1e-6) and np.array_equal(ids, faces)


def build_lanes(vert, faces):
    # 原始地面为文件末尾的长方体。检查顶面覆盖跑道、站立起点与终点缓冲带。
    floor = vert[-8:]
    assert (floor[:4,2] < 0).all() and (floor[4:,2] == 0).all()
    assert np.array_equal(faces[-10:-8] - (len(vert)-8), [[4,5,6],[4,6,7]])
    xmin, ymin = floor[4,:2]
    xmax, ymax = floor[6,:2]
    assert np.array_equal(floor[4:,:2], [[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]])
    original_start = vert[:-8,1].min()
    rng = np.random.default_rng(161237)
    points, tri, lanes = [vert], [faces], []
    offset = len(vert)
    ids = [[0,2,1],[0,3,2],[4,5,6],[4,6,7]]
    for k in range(4):
        t = (k+1) % 4
        ids.extend([[k,t,t+4], [k,t+4,k+4]])
    ids = np.array(ids, dtype=faces.dtype)
    step, box = (.8,.35), (1.2,.76)
    courses = [(step,box), (box,step), (box,step,box)]
    for i in range(384):
        route = courses[i//128]
        fast = (i//64) % 2
        # 保留前 256 条的随机数流、坐标和障碍尺寸。三障另占 8 行。
        if i < 256:
            x, y = -160+20*(i%16), -20-12*(i//16)
        else:
            x, y = -256+32*(i%16), -224-12*((i-256)//16)
        assert ymin < y-4 and y+4 < min(ymax, original_start) and xmin < x-2
        obs, cursor = [], x
        for j, (length,height) in enumerate(route):
            gap_range = ((2.8,3.8) if fast else (2.2,3.2)) if j else ((3.,4.5) if fast else (1.5,3.))
            gap = rng.uniform(*gap_range)
            yaw = rng.uniform(-math.pi/9, math.pi/9)
            c,s = math.cos(yaw), math.sin(yaw)
            half = (length*abs(c)+1.50*abs(s))/2
            cx = cursor+gap+half
            xyz = np.array([[a*length,b*1.5,z*height] for z in (0,1)
                            for a,b in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])
            xyz[:,:2] = xyz[:,:2] @ np.array([[c,s],[-s,c]]) + [cx,y]
            assert abs(xyz[:,0].min()-cursor-gap) < 1e-7 and np.abs(xyz[:,1]-y).max() < 1.1
            cursor = cx+half
            points.append(xyz.astype(np.float32))
            tri.append(ids+offset)
            offset += 8
            obs.extend([cx,length,height,c,s,cursor])
        assert cursor+4 < xmax
        lanes.append([x,y,*obs,*([0.]*6 if i < 256 else [])])
    lanes = np.asarray(lanes,np.float32)
    assert lanes.shape == (384,20) and not lanes[:256,14:].any()
    # 包括出发前 2 米、清关后 4 米及两侧各 4 米。防止邻道障碍物侵入。
    x,y = lanes[:,:2].T
    far = np.where(lanes[:,19] == 0, lanes[:,13], lanes[:,19])
    overlap = (x[:,None]-2 < far[None,:]+4) & (np.abs(y[:,None]-y[None,:]) < 8)
    assert np.array_equal(overlap & overlap.T, np.eye(len(lanes),dtype=bool))
    return lanes, np.vstack(points), np.vstack(tri)


def prepare(out):
    if not __debug__:
        raise RuntimeError('Run with validation enabled')
    root = V/'train/cache'
    assert sha(SOURCE) == PARENT and sha(FROZEN) == FROZEN_SHA
    assert sha(TEACHER) == 'bda9ac3bf135ab9aede0c817fb86541545c75492c04e3fd2e201da3f282b71ec'
    assert sha(root/'depth.npz') == '01281a273e579c6f16ac4302da1b777a49812dedc35dcdaf301c7ce261911993'
    assert sha(root/'collision.obj') == '739dc1247e21b098fe29b5b77af9bb2b6c221c08f7eca6a5af7f6d95f2829c5b'
    assert (V/'motions.npz').stat().st_size == 1947027618
    with np.load(root/'depth.npz') as mesh:
        vert, faces = mesh['vertices'], mesh['faces']
    check_obj(root/'collision.obj', vert, faces)
    lanes, vert, faces = build_lanes(vert, faces)
    np.save(out/'lanes.npy', lanes)
    np.savez(out/'depth.npz',vertices=vert,faces=faces)
    with (out/'collision.obj').open('w') as f:
        np.savetxt(f,vert,fmt='v %.10f %.10f %.10f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    with np.load(out/'depth.npz') as mesh:
        check_obj(out/'collision.obj', mesh['vertices'], mesh['faces'])
    (out/'input.json').write_text(json.dumps(dict(motion=str(V/'motions.npz'),collision='collision.obj',depth='depth.npz')))
    print('MESH_OK',len(lanes),len(faces),sha(out/'lanes.npy'),flush=True)
