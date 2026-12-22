"""D 原布局续训，E 追加独立四障场地。深度与物理使用同一网格，不重建地面。"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent.parent
V = D / 'vision45'
VARIANT = os.environ['LINK_VARIANT']
if VARIANT not in ('D', 'E'):
    raise ValueError('Expected LINK_VARIANT=D or E')
PARENT = 'f340d47088f7011751f5e4a30c4a698f6c7b63c2d8f7824af15a5d57fce8a390'
FOUR_SEED = 161241
FROZEN_SHA = 'e07c0d1e7d4e2b778caf052e20230d571b383e29f14d75be995256493afd387e'
TEACHER = D.parent / 'training/teacher_019000.ts'


def checkpoint(key, *paths):
    if os.environ.get(key):
        return Path(os.environ[key]).expanduser().resolve()
    return next((p for p in paths if p.is_file()), paths[0])


SOURCE = checkpoint('LINK_SOURCE', V/'link3_D_1220/model_26000.pt')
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
    if VARIANT == 'E':
        courses.append((step,box,step,box))
    width = 2 + 6*len(courses[-1])
    for i in range(128*len(courses)):
        route = courses[i//128]
        fast = (i//64) % 2
        # 前 384 条沿用 D 的随机数流。四障独立采样，占地面负 Y 侧剩余的 8 行。
        if i < 256:
            x, y = -160+20*(i%16), -20-12*(i//16)
        elif i < 384:
            x, y = -256+32*(i%16), -224-12*((i-256)//16)
        else:
            if i == 384:
                rng = np.random.default_rng(FOUR_SEED)
            x, y = -256+32*(i%16), -320-12*((i-384)//16)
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
        lanes.append([x,y,*obs,*([0.]*(width-2-len(obs)))])
    lanes = np.asarray(lanes,np.float32)
    assert lanes.shape == ((512,26) if VARIANT == 'E' else (384,20))
    assert not lanes[:256,14:].any() and not lanes[:384,20:].any()
    if VARIANT == 'E':
        assert np.array_equal(lanes[384:,4::6], np.tile(np.array([.35,.76,.35,.76],np.float32),(128,1)))
        assert np.isfinite(lanes).all()
    # 包括出发前 2 米、清关后 4 米及两侧各 4 米。防止邻道障碍物侵入。
    x,y = lanes[:,:2].T
    # 不能取最大值，因为负 X 区间内末沿坐标可小于补齐用的零。
    far = lanes[:,13].copy()
    far[256:384] = lanes[256:384,19]
    if VARIANT == 'E':
        far[384:] = lanes[384:,25]
    overlap = (x[:,None]-2 < far[None,:]+4) & (np.abs(y[:,None]-y[None,:]) < 8)
    assert np.array_equal(overlap & overlap.T, np.eye(len(lanes),dtype=bool))
    vertices, triangles = np.vstack(points), np.vstack(tri)
    assert np.array_equal(vertices[:len(vert)],vert) and np.array_equal(triangles[:len(faces)],faces)
    return lanes, vertices, triangles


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
    previous = V/'link3_D_1220'
    if (previous/'lanes.npy').is_file():
        old = np.load(previous/'lanes.npy', allow_pickle=False)
        assert np.array_equal(lanes[:384,:20],old)
    if (previous/'depth.npz').is_file():
        extra = 512 if VARIANT == 'E' else 0  # 128 条四障新增 512 个长方体
        with np.load(previous/'depth.npz') as old:
            assert np.array_equal(vert[:len(vert)-8*extra],old['vertices'])
            assert np.array_equal(faces[:len(faces)-12*extra],old['faces'])
    np.save(out/'lanes.npy', lanes)
    np.savez(out/'depth.npz',vertices=vert,faces=faces)
    with (out/'collision.obj').open('w') as f:
        np.savetxt(f,vert,fmt='v %.10f %.10f %.10f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    with np.load(out/'depth.npz') as mesh:
        check_obj(out/'collision.obj', mesh['vertices'], mesh['faces'])
    (out/'input.json').write_text(json.dumps(dict(motion=str(V/'motions.npz'),collision='collision.obj',depth='depth.npz')))
    print('MESH_OK',len(lanes),len(faces),sha(out/'lanes.npy'),flush=True)
