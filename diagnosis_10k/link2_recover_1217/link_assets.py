"""双障碍放到旧地面未使用的区域，碰撞与深度共用同一份顶点和面。"""
from pathlib import Path
import hashlib,json,math
import numpy as np

D=Path(__file__).resolve().parent.parent
V=D/'vision45'
PARENT='e07c0d1e7d4e2b778caf052e20230d571b383e29f14d75be995256493afd387e'
TEACHER=D.parent/'training/teacher_019000.ts'
SOURCE=next(p for p in (V/'gain20_dual/train/model_16500.pt',V/'course16500_1216/model_16500.pt') if p.is_file())

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(out):
    root=V/'train/cache'
    assert sha(SOURCE)==PARENT and sha(TEACHER)=='bda9ac3bf135ab9aede0c817fb86541545c75492c04e3fd2e201da3f282b71ec'
    assert sha(root/'depth.npz')=='01281a273e579c6f16ac4302da1b777a49812dedc35dcdaf301c7ce261911993'
    assert sha(root/'collision.obj')=='739dc1247e21b098fe29b5b77af9bb2b6c221c08f7eca6a5af7f6d95f2829c5b'
    assert (V/'motions.npz').stat().st_size==1947027618
    mesh=np.load(root/'depth.npz');vert=mesh['vertices'];faces=mesh['faces']
    original=(root/'collision.obj').read_text().splitlines()
    vv=np.array([line.split()[1:4] for line in original if line.startswith('v ')],dtype=np.float32)
    ff=np.array([line.split()[1:4] for line in original if line.startswith('f ')],dtype=np.int32)-1
    assert np.allclose(vv,vert,atol=1e-6) and np.array_equal(ff,faces)
    assert vert[vert[:,2]>0,1].min()>-5
    rng=np.random.default_rng(161237)
    points=[vert];tri=[faces];lanes=[];offset=len(vert)
    # 每个组合 64 布局。不同于固定四障碍测试种子 123。
    for i in range(256):
        reverse=i//128;fast=(i//64)%2
        x=-160+20*(i%16);y=-20-12*(i//16)
        obs=[];cursor=x
        for j in range(2):
            length,height=((.8,.35),(1.2,.76))[reverse^j]
            gap=rng.uniform(*(((2.8,3.8) if fast else (2.2,3.2)) if j else ((3.,4.5) if fast else (1.5,3.))))
            yaw=rng.uniform(-math.pi/9,math.pi/9);c,s=math.cos(yaw),math.sin(yaw)
            half=(length*abs(c)+1.50*abs(s))/2
            cx=cursor+gap+half;cursor=cx+half
            xyz=np.array([[a*length,b*1.5,z*height] for z in (0,1) for a,b in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])
            xyz[:,:2]=xyz[:,:2]@np.array([[c,s],[-s,c]])+[cx,y]
            ids=[[0,2,1],[0,3,2],[4,5,6],[4,6,7]]
            for k in range(4):
                t=(k+1)%4;ids.extend([[k,t,t+4],[k,t+4,k+4]])
            points.append(xyz.astype(np.float32));tri.append(np.array(ids,dtype=faces.dtype)+offset);offset+=8
            obs.extend([cx,length,height,c,s,cursor])
        assert cursor+2<x+16
        lanes.append([x,y,*obs])
    vert=np.vstack(points);faces=np.vstack(tri)
    np.save(out/'lanes.npy',np.asarray(lanes,np.float32))
    np.savez(out/'depth.npz',vertices=vert,faces=faces)
    with (out/'collision.obj').open('w') as f:
        np.savetxt(f,vert,fmt='v %.10f %.10f %.10f');np.savetxt(f,faces+1,fmt='f %d %d %d')
    (out/'input.json').write_text(json.dumps(dict(motion=str(V/'motions.npz'),collision='collision.obj',depth='depth.npz')))
    print('MESH_OK',len(lanes),len(faces),sha(out/'lanes.npy'),flush=True)
