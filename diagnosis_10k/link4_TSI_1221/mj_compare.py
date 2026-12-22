"""Full MuJoCo replay from standing for TSI-trained students. Examples with LINK_OUT, LINK_VARIANT and assigned EGL GPU set:

  python -B -u mj_compare.py 26000 --check-only
  python -B -u mj_compare.py 26000 high 123 --lane 0
  python -B -u mj_compare.py 26500 low 123
  python -B -u mj_compare.py 27000 high 20261222
  python -B -u mj_compare.py 27000 both --include-old-high

Default is both speeds, seeds 123 and 20261222. A full replay runs 24 lanes
per (speed,seed). Multiple workers with identical arguments can safely share
lanes under file locks. A baseline uses the original D checkpoint independent
of LINK_VARIANT. LINK_OUT is always the new output directory, never the source.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
VISION = HERE.parent / 'vision45'
ROOT = VISION / 'courseB_mj_1219'
TEMPLATE = ROOT / '26000'
ORIGINAL = VISION / 'link3_D_1220' / 'model_26000.pt'
PARENT = 'f340d47088f7011751f5e4a30c4a698f6c7b63c2d8f7824af15a5d57fce8a390'
TEMPLATE_HASHES = {
    'depth_backbone.onnx': '134600a9e6b006de0ebf8386972384cb7f4170bb900f3c6792aa06d9d875f6df',
    'student.onnx': 'b61d52b4f9f919e4febf36c7ba4dc701cca9e9caacb7fa430b5d5fa87c34965c',
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', type=int, choices=range(26000,31001,500))
    p.add_argument('speed', nargs='?', choices=['low','high','both'], default='both')
    p.add_argument('seed', nargs='?', type=int, choices=[123,20261221,20261222])
    p.add_argument('--lane', type=int, choices=range(24))
    p.add_argument('--check-only', action='store_true', help='Validate models and layouts without EGL rendering')
    p.add_argument('--include-old-high', action='store_true')
    return p.parse_args()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, content):
    if not path.exists():
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        try:
            tmp.write_bytes(content)
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    if path.read_bytes() != content:
        raise ValueError(f'Previous result differs: {path}')


def check_configuration(current, baseline):
    import copy
    new = current['experiment_config']
    old = baseline['experiment_config']
    for key in ('robot','action','sensor'):
        assert new[key] == old[key], key
    assert new['algo']['config']['module'] == old['algo']['config']['module']
    def observation(config):
        group = copy.deepcopy(config['observation'])
        camera = group['groups']['depth_camera']['terms']['depth_cam']['params']
        for key in ('terrain_mesh_vertices', 'terrain_mesh_faces'):
            camera.pop(key, None)
        return group
    assert observation(new) == observation(old)


def check_numerics(bundle, weights):
    import torch.nn.functional as F
    generator = torch.Generator().manual_seed(1215)
    errors = []
    for _ in range(16):
        image = torch.rand(58,87,generator=generator) - .5
        z = image[None,None]
        for layer, pad in ((0,2),(2,1),(4,1)):
            name = f'depth_backbone.image_compression.{layer}'
            z = F.elu(F.conv2d(z,weights[name+'.weight'],weights[name+'.bias'],stride=2,padding=pad))
        z = F.adaptive_avg_pool2d(z,(1,1)).flatten(1)
        name = 'depth_backbone.image_compression.8'
        z = F.elu(F.linear(z,weights[name+'.weight'],weights[name+'.bias']))
        proprio = torch.randn((1,108),generator=generator)
        a = torch.cat([proprio,z],dim=1)
        for i in range(0,11,2):
            name = f'student.{i}'
            a = F.linear(a,weights[name+'.weight'],weights[name+'.bias'])
            if i != 10:
                a = F.elu(a)
        latent = bundle.encode_depth(image.numpy())
        act = bundle.act(np.concatenate([proprio[0].numpy(),latent]))
        errors.append((np.max(abs(latent-z[0].numpy())),np.max(abs(act-a[0].clamp(-100,100).numpy()))))
    assert np.isfinite(errors).all() and np.max(errors) <= 1e-4, errors
    return np.max(errors,axis=0).tolist()


def student(step, out):
    from onnx import numpy_helper
    from tools.mujoco_video.onnx_student import OnnxDepthStudentBundle
    if sha(ORIGINAL) != PARENT:
        raise ValueError('Original D-26000 checkpoint has changed')
    old = torch.load(ORIGINAL, map_location='cpu', weights_only=True)
    assert old['iter'] == 26000
    if step == 26000:
        new, digest = old, PARENT
    else:
        from eval_course_d import verified_checkpoint
        assert Path(sys.modules['eval_course_d'].__file__).resolve() == HERE/'eval_course_d.py'
        checkpoint, digest = verified_checkpoint(step)
        new = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert sha(checkpoint) == digest
        check_configuration(new, old)
    cfg = new['experiment_config']
    wd = new['model_state_dict']
    learned = {k for k in wd if k.startswith(('depth_backbone.','student.'))}
    used = set()
    template = TEMPLATE / 'model_26000'
    target = out / f'model_{step}' if step != 26000 else template
    with (out / 'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if step != 26000:
            target.mkdir(exist_ok=True)
        for file, expected in TEMPLATE_HASHES.items():
            assert sha(template/file) == expected
            graph = onnx.load(str(template/file))
            for initializer in graph.graph.initializer:
                key = ('depth_backbone.' + initializer.name if file == 'depth_backbone.onnx'
                       else initializer.name.replace('_actor.', 'student.', 1))
                base = numpy_helper.to_array(initializer)
                np.testing.assert_array_equal(old['model_state_dict'][key].numpy(), base, err_msg=key)
                values = wd[key].numpy()
                assert base.shape == values.shape and base.dtype == values.dtype and np.isfinite(values).all()
                assert key not in used
                used.add(key)
                initializer.CopyFrom(numpy_helper.from_array(values,initializer.name))
            props = {p.key:p for p in graph.metadata_props}
            assert props['source_checkpoint_sha256'].value == PARENT
            props['source_checkpoint_sha256'].value = digest
            if 'run_path' in props:
                props['run_path'].value = f'link4_TSI_{variant}_{step}'
            onnx.checker.check_model(graph)
            if step != 26000:
                publish(target/file, graph.SerializeToString())
        assert used == learned and len(used) == 20
        bundle = OnnxDepthStudentBundle.load(target)
        assert bundle.joint_names == list(cfg['robot']['dof_names']) and len(set(bundle.joint_names)) == 29
        assert bundle.observation_names == sorted(cfg['observation']['groups']['actor_obs']['terms'])+['placeholder']
        assert bundle.obs_dim == 140 and bundle.depth_hw == (58,87)
        q = cfg['robot']['init_state']['default_joint_angles']
        np.testing.assert_allclose(bundle.default_joint_pos,[q[n] for n in bundle.joint_names],atol=.00051)
        depth_err, act_err = check_numerics(bundle,wd)
        report = dict(iteration=step,variant=variant,source_sha256=digest,parent_sha=PARENT,
                      input_trials=16,tensors=len(used),max_depth_delta=depth_err,max_action_delta=act_err,
                      onnx_sha256={name:sha(target/name) for name in TEMPLATE_HASHES},
                      onnx=onnx.__version__,torch=torch.__version__,mujoco=mj.__version__,numpy=np.__version__)
        publish(out/'export.json',json.dumps(report,sort_keys=True,allow_nan=False).encode())
    print('ONNX_OK',step,variant,digest,depth_err,act_err,flush=True)
    return bundle,report


def courses(args):
    expected = TEMPLATE / 'expected.json'
    assert sha(expected) == '78185e774ce52ccb74b8ca5f3be3b3b3d7523558a7416c894e05d0a883ac99ec'
    reference = json.loads(expected.read_text())
    seeds = [args.seed] if args.seed is not None else [123,20261222]
    if args.include_old_high and 20261221 not in seeds:
        seeds.append(20261221)
    for seed in seeds:
        for speed in ('low','high'):
            if args.speed not in ('both',speed) or (seed == 20261221 and speed == 'low'):
                continue
            spec = next(s for s in rec.default_scenario_specs() if s.course_mode=='multi_course' and s.speed_mode==speed)
            assert spec.max_duration_s == 45
            lanes = rec.build_lanes_for_scenario(spec,num_lanes=24,yaw_max_deg=20.,yaw_deg=None,
                        lane_id=None,repeats=1,lane_start=0,lane_stop=None,seed=seed)
            assert len(lanes) == 24
            layout = []
            for idx,lane in enumerate(lanes):
                obs = [ob.layout(lane.origin_y) for ob in lane.obstacles]
                assert lane.lane_id == idx and [ob['height_m'] for ob in obs] == [.35,.76,.35,.76]
                assert all(abs(ob['yaw_deg'])<=20 for ob in obs)
                layout.append(dict(lane_id=idx,goal_x=lane.goal_x,obstacles=obs))
            if seed in (123,20261221):
                compare_geometry(layout,reference['holdout' if seed==20261221 else speed])
            isaac = run / 'course' / str(args.step)
            if seed != 123:
                isaac = isaac / f'seed_{seed}'
            isaac = isaac / f'isaac_{speed}_C.json'
            if isaac.exists() and args.step != 26000:
                report = json.loads(isaac.read_text())
                assert report['variant'] == variant and report['seed']==seed and report['speed_mode']==speed
                assert report['sha'] == sha(run/f'model_{args.step}.pt')
                compare_geometry(layout,report['lanes'])
            yield seed,speed,spec,lanes,layout


def compare_geometry(layout,reference):
    for lane,ref in zip(layout,reference,strict=True):
        assert lane['lane_id']==ref['lane_id'] and abs(lane['goal_x']-ref.get('goal_x',ref.get('goal_x_m')))<.00051
        for ob,old in zip(lane['obstacles'],ref['obstacles'],strict=True):
            for k,v in ob.items():
                assert v==old[k] or (k!='name' and abs(v-old[k])<1e-8), (k,v,old[k])


def trial(bundle,spec,lane):
    old,cm = mj.mj_forward,rec.compute_lane_steering_cmd
    state, xs, ys, cmd, yaw, vy = [],[],[],[],[],[]
    def reset(m,d,*args,**kw):
        if not state:
            assert d.time==0 and not np.any(d.qvel)
            state.append(d)
        return old(m,d,*args,**kw)
    def steer(y,center,speed,*,enable_lane_steer):
        k = 0 if len(ys)<49 else cm(y,center,speed,enable_lane_steer=enable_lane_steer)
        d=state[0]
        w,x0,y0,z=d.qpos[3:7]
        yaw.append(float(np.arctan2(2*(w*z+x0*y0),1-2*(y0*y0+z*z))))
        xs.append(float(d.qpos[0]))
        ys.append(float(y-center))
        vy.append(float(d.qvel[1]))
        cmd.append(int(k))
        return k
    try:
        mj.mj_forward=reset
        rec.compute_lane_steering_cmd=steer
        t=rec.run_and_record_lane(bundle,spec,lane,None,None,width=1280,height=720,depth_hz=50.,
                    depth_latency_frames=3,standing_z=.78,enable_lane_steer=True,viz_overlay=False,
                    require_foot_contacts=True,record_video=False)
    finally:
        mj.mj_forward=old
        rec.compute_lane_steering_cmd=cm
    t.pop('onnx_bundle')
    assert len(cmd)==t['frames'] and cmd[:49]==[0]*49 and cmd[49]==(6 if spec.speed_mode=='high' else 1)
    assert t['control_hz']==50 and t['sim_hz']==500 and t['lane_id']==lane.lane_id
    return dict(i=lane.lane_id,group='C',stand=49,trial=t,x=xs,y=ys,vy=vy,yaw=yaw,cmd=cmd)


def gpu_available():
    gpu=os.environ['MUJOCO_EGL_DEVICE_ID']
    assert gpu.isdigit()
    start=time.monotonic()
    while True:
        line=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
        uid,free,load=[s.strip() for s in line.split(',')]
        allowed=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        if uid not in allowed and gpu not in allowed:
            raise ValueError('MuJoCo device outside the job assignment')
        if int(free)>18000 and int(load)<75 and os.getloadavg()[0]<.85*os.cpu_count():
            return
        if time.monotonic()-start>400:
            raise RuntimeError('Busy GPU')
        time.sleep(8)


def replay(args, out, bundle, export):
    jobs=list(courses(args))
    if not jobs:
        raise ValueError('20261221 only supports high')
    for seed,speed,spec,lanes,layout in jobs:
        folder=out/f'seed_{seed}'/speed
        folder.mkdir(parents=True,exist_ok=True)
        publish(folder/'layout.json',json.dumps(layout,sort_keys=True,allow_nan=False).encode())
        print('LAYOUT_OK',seed,speed,len(lanes),flush=True)
        if args.check_only:
            continue
        meta=dict(start_mode='standing',seed=seed,part='course' if seed==123 else 'holdout',iteration=str(args.step),
                  variant=variant,weights=export['onnx_sha256'],source_sha256=export['source_sha256'],code=sha(Path(__file__)))
        for i in range(24) if args.lane is None else [args.lane]:
            file=folder/f'{i:02d}.json'
            with file.with_suffix('.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if file.exists():
                    existing=json.loads(file.read_text())
                    assert all(existing[k]==v for k,v in meta.items()) and existing['i']==i
                    assert existing['trial']['speed_mode']==speed
                    continue
                gpu_available()
                start=time.monotonic()
                row=trial(bundle,spec,lanes[i])
                row.update(meta)
                if args.step==26000 and seed!=20261222:
                    prior=TEMPLATE/'trials'/f"{speed}_{meta['part']}_{i:02d}.json"
                    if prior.exists():
                        ref=json.loads(prior.read_text())
                        assert ref['weights']==row['weights'] and ref.get('seed',123)==seed
                        for field in ('succeeded','fail_reason','obstacles_passed','foot_contact_evidence'):
                            assert ref['trial'][field]==row['trial'][field], ('baseline mismatch',field)
                        assert ref['cmd']==row['cmd']
                        print('BASELINE_MATCH',seed,speed,i,flush=True)
                publish(file,json.dumps(row,allow_nan=False).encode())
                print('LANE',seed,speed,i,row['trial']['succeeded'],round(time.monotonic()-start,2),flush=True)
        if args.lane is None:
            # Other workers may still hold one or more lanes. The last one publishes the summary.
            paths=[folder/f'{i:02d}.json' for i in range(24)]
            if all(p.exists() for p in paths):
                trials=[]
                for i,path in enumerate(paths):
                    data=json.loads(path.read_text())
                    assert all(data[k]==v for k,v in meta.items()) and data['i']==i and data['trial']['speed_mode']==speed
                    trials.append(data['trial'])
                stats=dict(**meta,speed=speed,trials=24,succeeded=sum(t['succeeded'] for t in trials),
                           passed=[sum(t['obstacles_passed'][ob['name']] for t in trials) for ob in layout[0]['obstacles']])
                with (folder/'summary.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    publish(folder/'summary.json',json.dumps(stats,sort_keys=True).encode())
                print('COMPLETE',seed,speed,stats['passed'],stats['succeeded'],flush=True)


if __name__=='__main__':
    args=arguments()
    run=Path(os.environ['LINK_OUT'])
    variant='D' if args.step==26000 else os.environ['LINK_VARIANT']
    if not __debug__ or (args.step != 26000 and variant != 'E') or not run.is_absolute() or VISION not in run.resolve().parents:
        raise ValueError('Expected LINK_OUT below vision45, LINK_VARIANT E and assertions enabled')
    if run.resolve() in [VISION/'link3_D_1220',ROOT,TEMPLATE]:
        raise ValueError('Choose a new output folder, not the reference run')
    out=run/'mujoco'/str(args.step)
    cache=out/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(MUJOCO_GL='glfw' if args.check_only else 'egl',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='1',
                      XDG_CACHE_HOME=str(cache),TMPDIR=str(cache))
    sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'deps')]
    import numpy as np
    import torch
    import onnx
    import mujoco as mj
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from tools.mujoco_video import studio,record_stage2_student as rec
    studio.HOLOSOMA_G1_XML=ROOT/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_halfspherehand.xml'
    assert mj.__version__=='3.5.0' and sha(studio.HOLOSOMA_G1_XML)=='3d936f6c49deccb906f04f9d02ba109424b7a19a477674d1d3d3ced5b17d1ea0'
    for file,expected in json.loads((ROOT/'paired_22500_1216/manifest.json').read_text())['models']['dependencies'].items():
        assert sha(ROOT/file)==expected, file
    with torch.inference_mode():
        bundle,report=student(args.step,out)
        replay(args,out,bundle,report)
    print('CHECK_OK' if args.check_only else 'WORKER_DONE',args.step,variant,flush=True)
