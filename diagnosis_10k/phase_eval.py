'''Replay held-out cases and keep per-step rewards for alternative stop rules.'''
import os
import sys
import hashlib
import shlex
import traceback
# Use the device allocation set by the caller.
import numpy as np
import torch
import eval_vision45 as ev
import rollout_student as replay


def evaluate(variant, k, yaw_limit_deg=45):
    assert variant in ('main', 'A', 'B', 'C', 'D', 'E', 'F', 'G')
    if yaw_limit_deg not in (20,45) or (yaw_limit_deg == 20 and variant not in ('A','G')):
        raise ValueError((variant, yaw_limit_deg))
    source = ev.BASE / 'phase_ab' / variant
    out = source / f'eval20_{k}' if yaw_limit_deg == 20 else source
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f'traces_{k}.npz'
    if dest.exists():
        raise FileExistsError(dest)
    if yaw_limit_deg == 20 or variant in ('C', 'D', 'E', 'F', 'G'):
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
            raise RuntimeError('Assign exactly one GPU to the evaluation process')
        if not (source / 'train' / f'model_{k:05d}.pt').is_file():
            raise FileNotFoundError(f'Missing {variant} checkpoint {k}')
        cache = out / f'kit_eval_{k}'
        cache.mkdir(exist_ok=True)
        kit = shlex.split(os.environ['PHP_KIT_ARGS'])
        kit[kit.index('--portable-root')+1] = str(cache)
        os.environ['PHP_KIT_ARGS'] = shlex.join([*kit, f'--/log/file={cache}/isaac.log'])
    # Keep the held-out simulator and original reward terms identical for all arms.
    cfg, assets = ev.setup([k], yaw_limit_deg=yaw_limit_deg)
    print('PHASE_EVAL_LAYOUT', variant, k, yaw_limit_deg, assets['seed'], assets['collision_sha256'], flush=True)
    env, _, app = ev.setup_simulation_environment(cfg)
    if variant != 'main':
        def load(env, cfg, steps, out):
            path = source / 'train' / f'model_{k:05d}.pt'
            state = torch.load(path, map_location=env.device, weights_only=False)
            assert state['iter'] == k
            agent = ev.VisionStudent(device=env.device, env=env, config=cfg.algo.config,
                                     log_dir=str(out), multi_gpu_cfg=None)
            agent.num_teachers = 1
            agent.setup()
            agent.policy.load_training_state_dict(state['model_state_dict'])
            agent._eval_mode()
            return [agent.policy.eval()], {k: hashlib.sha256(path.read_bytes()).hexdigest()}
        replay.load_models = load
    step = env.step
    rewards = []
    def record(*args, **kwargs):
        ret = step(*args, **kwargs)
        rewards.append(ret[1].detach().reshape(env.num_envs).clone())
        return ret
    env.step = record
    def save(x, rows, env, rec, k, sha, out, duration):
        live = np.arange(len(x))[:, None] <= duration[None, :]
        x[~live] = 0
        r = torch.stack(rewards[-(len(x)-1):]).cpu().numpy()
        assert r.shape == live[1:].shape and np.isfinite(r).all()
        r[~live[1:]] = 0
        errors = x[:, :, 72:78]
        masks = {}
        for tag, scale in [('strict', 1.), ('at_ckpt', 1+np.clip((k-1000)/9000,0,1)), ('loose', 2.)]:
            bad = (errors > (np.asarray(rec.limits, np.float32)*scale)).any(-1)
            bad[0] = False
            masks[tag] = bad.argmax(0)
            print(tag, [int(sum((masks[tag][i]==0) for i, row in enumerate(rows) if row['group']==g))
                        for g in ev.SKILLS], flush=True)
        tmp = out / f'.{dest.stem}.{os.getpid()}.part.npz'
        try:
            np.savez_compressed(tmp, root=x[:,:,:7], ref=x[:,:,36:39], rewards=r,
                ankles=x[:,:,78:].reshape(len(x),len(rows),2,3), duration=duration, dt=env.dt,
                fields=rec.keys, limits=rec.limits, errors=errors, sha=sha,
                mesh=assets['collision_sha256'], seed=assets['seed'], yaw_limit_deg=yaw_limit_deg, **masks)
            # Publish a closed archive atomically without replacing a concurrent winner.
            os.link(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        print('PHASE_EVAL_DONE', variant, k, sha, r.shape, r.sum()/live[1:].sum(), flush=True)
    replay.write_files = save
    replay.run(env, cfg, assets, k, out)
    ev.close_simulation_app(app)


if __name__ == '__main__':
    variant, checkpoint, *angle = sys.argv[1:]
    if angle not in ([], ['20'], ['45']):
        raise ValueError(angle)
    sys.argv = sys.argv[:1]
    torch.set_num_threads(3)
    try:
        evaluate(variant, int(checkpoint), int(angle[0]) if angle else 45)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
