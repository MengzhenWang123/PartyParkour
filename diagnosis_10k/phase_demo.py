"""Collect arm D's training-only takeovers: bash isaac.sh diagnosis_10k/phase_demo.py

Output: vision45/phase_ab/D/demo.npz. Flat frame-major actor_obs (N,108),
depth_obs (N,58,87), teacher_actions (N,29), slot (N,), offset (N,).
"""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

import numpy as np
import torch

from phase_reset_ab import COLLISION, SLOTS


OUT = Path(__file__).resolve().parent / 'vision45/phase_ab/D'
DEST = OUT / 'demo.npz'
START, STOP = -15, 65

# support_original_train_teacher_extra.csv: split=train, low-climb-76,
# first_support on this exact terrain in increasing slot order at 50 Hz.
HAND = (
    223,171,195,176,206,209,218,225,178,167,194,197,194,210,224,225,172,180,180,194,
    227,269,224,216,181,225,210,211,202,209,229,228,171,222,191,209,201,198,221,265,
    178,162,195,194,189,208,221,225,160,222,194,194,207,238,227,223,177,187,238,189,
    209,217,242,223,179,153,245,206,213,210,226,224,222,173,192,196,251,214,266,214,
    164,181,196,195,210,251,226,220,154,180,182,189,187,208,215,216,176,178,175,198,
    270,228,227,267,183,223,232,209,219,253,220,225,173,153,238,199,211,214,221,268,
)


def prepare():
    if DEST.exists():
        raise FileExistsError(DEST)
    OUT.mkdir(parents=True, exist_ok=True)
    kit = shlex.split(os.environ['PHP_KIT_ARGS'])
    root = OUT / 'demo_kit'
    root.mkdir(exist_ok=True)
    kit[kit.index('--portable-root') + 1] = str(root)
    os.environ['PHP_KIT_ARGS'] = shlex.join([*kit, f'--/log/file={root}/isaac.log'])


def build():
    import pair_rollout as p
    from phase_train import check_inputs
    _, manifest = check_inputs()
    cfg, meta, source = p.setup('train', 'student')
    assert (meta['seed'], meta['variants'], meta['fps'], meta['collision_sha256']) == (
        2026121201, 3, 50, COLLISION)
    rows = [r for r in meta['layouts'] if r['group'] == 'low-climb-76']
    assert len(rows) == len(HAND) == 120 and tuple(r['slot'] for r in rows) == SLOTS
    assert all((r['variant'], r['clip']) == divmod(r['slot'], 296) for r in rows)
    # Use the training mesh and camera, even when the diagnostic cache is a symlink.
    assert hashlib.sha256((manifest.parent/'collision.obj').read_bytes()).hexdigest() == COLLISION
    traj = json.loads((source/'cache/preprocessed.json').read_text())
    assert (source/'cache'/traj['motion']).samefile(p.BASE/'motions.npz')
    cfg = replace(cfg, training=replace(cfg.training, num_envs=len(rows)))
    return cfg, rows, manifest.parent


def train_boxes(cache):
    with np.load(cache/'depth.npz', allow_pickle=False) as f:
        boxes = f['vertices'][f['faces']].reshape(-1, 12, 3, 3).astype(float)
    layouts = json.loads((cache/'layouts.json').read_text())['layouts']
    ends = np.cumsum([len(r['yaw_degrees']) for r in layouts])
    assert len(layouts) == 888 and ends[-1] == len(boxes) - 1
    return np.split(boxes[:-1], ends[:-1])


@torch.no_grad()
def collect(env, cfg, rows, cache):
    import pair_rollout as p
    from phase_train import STUDENT_SHA, TEACHER_SHA
    from policy_bridge import load_bridge
    from wbt_training.config_values.motion_command import which_motion

    cmd = env.command_manager.get_state('motion_command')
    (student,), hashes = p.load_models(env, cfg, [5500], OUT)
    assert hashes[5500] == STUDENT_SHA
    teacher = load_bridge(env, p.TEACHER, False)
    teacher.cmd = p.TeacherCommand(cmd)
    env.set_is_evaluating()
    cmd.motion = p.ClipView(cmd.motion)
    n, width = len(rows), STOP - START
    device = env.device
    ids = torch.tensor(SLOTS, device=device)
    starts = cmd.motion.motion_start_idx[ids]
    stops = cmd.motion.motion_end_idx[ids]
    duration = stops-starts-2
    assert starts.tolist() == [r['start'] for r in rows]
    assert stops.tolist() == [r['end_exclusive'] for r in rows]
    hand = torch.tensor(HAND, device=device)
    assert (hand+START > 0).all() and (hand+STOP < duration).all()
    assert abs(env.dt-.02)<1e-6 and torch.allclose(env.action_scales, torch.ones_like(env.action_scales))
    assert env.simulator.scene.env_origins.abs().max() < 1e-5
    obs = p.initial_observation(env, cmd, ids)
    assert torch.equal(cmd.time_steps, starts+1) and torch.equal(teacher.cmd.motion_ids, ids)
    assert obs['actor_obs'].shape == (n,108) and obs['depth_camera']['depth_cam'].shape == (n,58,87)
    rec = p.Recorder(env, cmd, cfg, [dict(origin=[0.,0.,0.])]*n)
    assert rec.keys[2:4] == ['left_ankle_roll_link', 'right_ankle_roll_link']
    actor = torch.empty((n,width,108), device=device)
    images = torch.empty((n,width,58,87), device=device, dtype=torch.float16)
    labels = torch.empty((n,width,29), device=device)
    valid = torch.zeros((n,width), device=device, dtype=torch.bool)
    observed = torch.zeros_like(valid)
    poses = []
    check = env._check_termination

    def snapshot():
        rec.add(duration >= len(poses))
        actual, ref, _, _ = rec.frames.pop()
        feet = cmd.robot_body_pos_w[:, rec.limbs[:2]].flatten(1)
        poses.append(torch.cat((actual[:,:7], ref[:,:3], feet), dim=1))

    def observe():
        check()
        snapshot()
        env.reset_buf.zero_()

    snapshot()
    env._check_termination = observe
    # State and previous action are never reset at either handover. Keep both
    # policies current; copy only teacher-controlled pairs BEFORE env.step.
    try:
        for t in range(int(duration.max())):
            proprio, depth = obs['actor_obs'], obs['depth_camera']['depth_cam']
            student_a = student.act_inference({'actor_obs': proprio, 'depth_obs': depth})
            if min(HAND)+START <= t < max(HAND)+STOP:
                action_t = teacher.act()
                active = (t >= hand + START) & (t < hand + STOP)
                idx = active.nonzero().flatten()
                col = t - hand[idx] - START
                a = torch.where(active[:,None], action_t, student_a)
                actor[idx,col] = proprio[idx]
                images[idx,col] = depth[idx].half()
                labels[idx,col] = a[idx]
                valid[idx,col] = which_motion(env).flatten()[idx] == 3
                observed[idx,col] = (cmd.time_steps[idx] == starts[idx]+t+1)
            else:
                if t < min(HAND)+START:
                    teacher.act()
                a = student_a
            obs, _, done, _ = env.step({'actions': a})
            if t % 150 == 0:
                print('DEMO_FRAME', t, flush=True)
    finally:
        env._check_termination = check
    assert observed.all() and len(poses) == int(duration.max())+1
    x = torch.stack(poses).cpu().numpy()
    assert np.isfinite(x).all()
    keep = select(x, duration.cpu().numpy(), valid.cpu().numpy(), train_boxes(cache))
    selected = torch.as_tensor(keep, device=device)
    fields = dict(actor_obs=actor[selected].flatten(0,1).cpu().numpy(),
                  depth_obs=images[selected].flatten(0,1).cpu().numpy(),
                  teacher_actions=labels[selected].flatten(0,1).cpu().numpy())
    assert all(np.isfinite(a).all() for a in fields.values())
    assert (fields['teacher_actions'] != 0).any(-1).all()
    slots = np.repeat(np.array(SLOTS)[keep], width)
    assert len(slots) == len(fields['teacher_actions']) > 0
    tmp = DEST.with_suffix('.part.npz')
    np.savez_compressed(tmp, **fields, slot=slots, offset=np.tile(np.arange(START, STOP), int(keep.sum())),
                        split='train', seed=2026121201, mesh=COLLISION, student_sha=STUDENT_SHA,
                        teacher_sha=TEACHER_SHA, hand=np.array(HAND)[keep], fps=50)
    tmp.replace(DEST)
    print('DEMO_DONE', int(keep.sum()), 'segments', len(slots), 'frames', DEST, flush=True)


def select(x, duration, valid, boxes):
    from score_crossing import score
    records = []
    for j, (slot, h) in enumerate(zip(SLOTS, HAND)):
        trial = x[:int(duration[j])+1,j].astype(float)
        result = score(trial[:,:7], trial[:,10:16].reshape(-1,2,3), trial[:,7:10], boxes[slot], .02)
        rise = float(trial[h:h+STOP+1,2].max() - trial[h,2])
        passed = result['top'] is not None and rise >= .25 and bool(valid[j].all())
        records.append(dict(slot=slot, hand=h, rise=rise, status=result['status'], top=result['top'],
                            valid_frames=int(valid[j].sum()), keep=passed))
    keep = np.array([r['keep'] for r in records])
    (OUT/'demo_cases.json').write_text(json.dumps(records, allow_nan=False, indent=2))
    counts = keep.reshape(3,40).sum(axis=1)
    print('DEMO_FILTER', counts.tolist(), 'per variant', flush=True)
    if int(keep.sum()) < 10 or (counts == 0).any():
        raise RuntimeError('Not enough successful lift demonstrations across training variants')
    return keep


if __name__ == '__main__':
    torch.set_num_threads(3)
    try:
        prepare()
        cfg, rows, cache = build()
        import pair_rollout as p
        env, device, app = p.setup_simulation_environment(cfg)
        collect(env, cfg, rows, cache)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    p.close_simulation_app(app)
