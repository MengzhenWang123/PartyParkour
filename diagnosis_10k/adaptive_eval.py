"""Autonomous validation: bash isaac.sh diagnosis_10k/adaptive_eval.py 6000"""
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import traceback
from unittest.mock import patch

import numpy as np
import phase_score as ps
import score_crossing as sc


ROOT = Path(__file__).resolve().parent / 'vision45/adaptive_dual'
SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')
TOTALS = [300, 168, 180, 120, 120]
MESH = '43045b7e1b9ac6e7550ed358f7bfabe98589f8868a20cdc8423f0fca3308d209'
ANCHORS = '445c4eebf86c73a32768351caae31a9ab82f556a23cf8571f8704277eee871e7'
# Measured on paired5/eval/teacher.npz (19,000). Only advance20 uses the
# 110 successful teacher cases; the other counts use all 120 low climbs.
TEACHER = dict(support50=93, advance20=94, over_top=117, mid=114, passed=110)
WEIGHTS = dict(support50=.15, advance20=.20, over_top=.20, mid=.20, passed=.25)


def validation_data(meta):
    rows = meta['layouts']
    if (meta['split'], meta['seed'], meta['yaw_limit_deg'], meta['collision_sha256'],
            meta['fps'], tuple(meta['groups'])) != ('eval', 2026121202, 45, MESH, 50, SKILLS):
        raise ValueError('Expected original +/-45 degree validation set')
    if len(rows) != 888 or [sum(r['group'] == s for r in rows) for s in SKILLS] != TOTALS:
        raise ValueError('Incomplete validation cases')
    for i, r in enumerate(rows):
        if (r['slot'], r['variant'], r['clip']) != (i, *divmod(i, 296)):
            raise ValueError(f'Unexpected layout order at {i}')
    anchors = ps.teacher_support(meta)
    if len(anchors) != 110 or hashlib.sha256(json.dumps(anchors, sort_keys=True).encode()).hexdigest() != ANCHORS:
        raise ValueError('Missing or changed vision45/paired5/support_eval_teacher.csv')
    return rows, sc.load_mesh(meta), anchors


def hand_support(wrist, quat, loads, triangles):
    # Like support_window_audit.records, without its local-only URDF path.
    # Both fixed palm joints have xyz="0.029 -0.003 0" in the PHP G1 URDF.
    from scipy.spatial.transform import Rotation
    mask = (loads >= 50.).all(1)
    mask[0] = False
    if not sc.run_starts(mask, 11).any():
        return False
    q = quat[mask]
    if not np.allclose(np.linalg.norm(q, axis=-1), 1., atol=.002):
        raise ValueError('Invalid wrist rotation')
    delta = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).apply([.029, -.003, 0.])
    palms = wrist[mask].reshape(-1, 3) + delta
    # Minimum distance to the closed faces, including their three edges.
    near = np.zeros(len(palms), dtype=bool)
    for tri in triangles.reshape(-1, 3, 3):
        edges = tri[1:] - tri[0]
        offset = palms - tri[0]
        uv = offset @ edges.T @ np.linalg.inv(edges @ edges.T)
        inside = (uv.min(1) >= -1e-10) & (uv.sum(1) <= 1 + 1e-10)
        near |= inside & (np.linalg.norm(offset - uv @ edges, axis=1) <= .08)
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            edge = b - a
            t = np.clip((palms - a) @ edge / (edge @ edge), 0., 1.)
            near |= np.linalg.norm(palms - a - t[:, None] * edge, axis=1) <= .08
    mask[mask] = near.reshape(-1, 2).all(1)
    return bool(sc.run_starts(mask, 11).any())


def successes_by_variant(cases):
    """Count one complete replay, rows in SKILLS order and columns for layouts 0, 1, 2."""
    counts = [[0] * 3 for _ in SKILLS]
    attempts = [[0] * 3 for _ in SKILLS]
    seen, groups = set(), {}
    for case in cases:
        slot, clip, variant = case['slot'], case['clip'], case['variant']
        skill = SKILLS.index(case['group'])
        passed = case['passed']
        if (not 0 <= slot < 888 or slot in seen or (variant, clip) != divmod(slot, 296)
                or groups.setdefault(clip, skill) != skill or passed not in (0, 1)):
            raise ValueError(f'Invalid or duplicate validation case at slot {slot}')
        seen.add(slot)
        attempts[skill][variant] += 1
        counts[skill][variant] += int(passed)
    if attempts != [[n // 3] * 3 for n in TOTALS]:
        raise ValueError('Incomplete skill or layout coverage')
    return counts


def score(data, k, sha, duration, dt, names, root, ref, ankles, wrist, quat, force):
    rows, meshes, anchors = data
    if not np.isclose(dt, .02) or not np.array_equal(duration, [r['end_exclusive']-r['start']-2 for r in rows]):
        raise ValueError('Unexpected sample interval or incomplete durations')
    expected = (int(max(duration)) + 1, len(rows))
    for array, tail in ((root, (7,)), (ref, (3,)), (ankles, (2, 3)), (wrist, (2, 3)),
                        (quat, (2, 4)), (force, (len(names), 3))):
        if array.shape != (*expected, *tail) or not np.isfinite(array).all():
            raise ValueError(f'Incomplete or invalid traces: {array.shape}')
    hands = [[i for i, name in enumerate(names) if name.startswith(side) and
              any(key in name for key in ('wrist_yaw', 'hand_palm', 'sphere_hand'))]
             for side in ('left', 'right')]
    if not all(hands) or len(set(names)) != len(names):
        raise ValueError('Missing or duplicate contact sensors')
    cases = []
    for i, row in enumerate(rows):
        n = int(duration[i]) + 1
        r, goal, feet = (x[:n, i].astype(float) for x in (root, ref, ankles))
        if not np.allclose(np.linalg.norm(r[:, 3:], axis=1), 1., atol=.001):
            raise ValueError(f'Invalid root orientation at {i}')
        case = {key: row[key] for key in ('slot', 'clip', 'variant', 'group')}
        cases.append(case)
        if row['group'] == SKILLS[0]:
            upright = 1 - 2 * (r[:, 4]**2 + r[:, 5]**2)
            case['passed'] = int(not sc.run_starts((r[:, 2] < .35) | (upright < 0), 10).any())
            continue
        cross = sc.score(r, feet, goal, meshes[i], dt)
        case.update(passed=int(cross['status'] == 'passed'), status=cross['status'])
        if row['group'] != SKILLS[3]:
            continue
        stop = n if cross['fall'] is None else cross['fall']
        if stop <= 0:
            raise ValueError(f'Invalid initial state at {i}')
        tops, _, axis, *_ = sc.platform(goal, meshes[i], dt)
        height = sc.overhead(r[:stop], tops)
        loads = np.stack([force[:stop, i, ids, 2].astype(float).sum(1) for ids in hands], axis=1)
        support = hand_support(wrist[:stop, i], quat[:stop, i], loads, tops)
        case.update(support50=int(support), over_top=int((np.isfinite(height) &
                    (r[:stop, 2] >= height + .20)).any()), mid=int(cross['top'] is not None), advance20=None)
        if i in anchors:
            h = anchors[i]
            delta = (r[h:min(h + 61, stop), :3] - r[h, :3]) * 100
            case['advance20'] = int(np.minimum(delta[:, 2], delta[:, :2] @ axis).max(initial=0.) >= 20)
    return summarize(cases, k, sha), cases


def summarize(cases, k, sha):
    by_variant = successes_by_variant(cases)
    successes = [sum(counts) for counts in by_variant]
    low_cases = [c for c in cases if c['group'] == SKILLS[3]]
    if len(low_cases) != 120 or sum(c['advance20'] is not None for c in low_cases) != 110:
        raise ValueError('Incomplete low-climb evaluation')
    low = {key: sum(c[key] or 0 for c in low_cases) for key in WEIGHTS}
    value = sum(weight * min(1., low[key] / TEACHER[key]) for key, weight in WEIGHTS.items())
    return dict(iteration=k, sha=sha, successes=successes, score=value, low=low,
                successes_by_variant=by_variant,
                teacher=TEACHER, weights=WEIGHTS, skills=SKILLS, totals=TOTALS, mesh=MESH,
                seed=2026121202, yaw_limit_deg=45, autonomous=True, split='validation')


def publish(path, obj):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.part')
    try:
        tmp.write_text(json.dumps(obj, allow_nan=False) + '\n', encoding='utf8')
        os.link(tmp, path)  # Atomic publication that cannot replace an existing report.
    finally:
        tmp.unlink(missing_ok=True)


def evaluate(k):
    import torch
    if not __debug__ or not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
        raise RuntimeError('Run validation on one assigned GPU, with assertions enabled')
    torch.set_num_threads(3)
    path = ROOT / 'train' / f'model_{k:05d}.pt'
    out = ROOT / 'eval' / str(k)
    cache = out / 'kit'
    cache.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        raise FileExistsError(out / 'result.json')
    kit = shlex.split(os.environ['PHP_KIT_ARGS'])
    kit[kit.index('--portable-root') + 1] = str(cache)
    os.environ['PHP_KIT_ARGS'] = shlex.join([*kit, f'--/log/file={cache}/isaac.log'])
    import eval_vision45 as ev
    import pair_rollout as replay
    cfg, meta = ev.setup([k], yaw_limit_deg=45)
    data = validation_data(meta)
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    state = torch.load(io.BytesIO(content), map_location='cpu', weights_only=False)
    if state['iter'] != k:
        raise ValueError('Wrong checkpoint iteration')

    def load(env, cfg, steps, directory):
        agent = ev.VisionStudent(device=env.device, env=env, config=cfg.algo.config,
                                 log_dir=str(directory), multi_gpu_cfg=None)
        agent.num_teachers = 1
        agent.setup()
        agent.policy.load_training_state_dict(state['model_state_dict'])
        agent._eval_mode()
        return [agent.policy.eval()], {k: sha}

    def save(x, rows, env, rec, role, digest, directory, duration, init, names, assets):
        if role != 'student' or digest != sha or tuple(rec.keys) != ps.FIELDS:
            raise ValueError('Unexpected model or body order')
        shape = (*x.shape[:2], 2)
        result, cases = score(data, k, sha, duration, env.dt, names, x[:, :, :7], x[:, :, 36:39],
                              x[:, :, 78:84].reshape(*shape, 3), x[:, :, 84:90].reshape(*shape, 3),
                              x[:, :, 90:98].reshape(*shape, 4), x[:, :, 98:].reshape(*x.shape[:2], len(names), 3))
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Checkpoint changed during validation')
        publish(out / 'cases.json', cases)
        publish(out / 'result.json', result)
        print('ADAPTIVE_VALIDATION', json.dumps(result), flush=True)

    env, _, app = ev.setup_simulation_environment(cfg)
    with patch.multiple(replay, STUDENT=k, load_models=load, save=save):
        replay.run(env, cfg, 'student', meta, out)
    ev.close_simulation_app(app)


def run_validation(k):
    """Serialize the original queue and any supplemental replays before loading Isaac."""
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = ROOT / 'eval' / str(k)
        result, details = out / 'result.json', out / 'cases.json'
        if not result.exists() and not details.exists():
            return evaluate(k)
        if not result.is_file() or not details.is_file():
            raise ValueError(f'Incomplete validation at {out}, refusing to overwrite it')

        checkpoint = ROOT / 'train' / f'model_{k:05d}.pt'
        sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        report = json.loads(result.read_text(encoding='utf8'))
        cases = json.loads(details.read_text(encoding='utf8'))
        for i, case in enumerate(cases):
            if case['slot'] != i or (case['group'] != SKILLS[0] and
                                     case['passed'] != (case['status'] == 'passed')):
                raise ValueError(f'Inconsistent validation case {i} at {out}')
            if case['group'] == SKILLS[3] and any(
                    case[key] not in (0, 1) for key in WEIGHTS
                    if key != 'advance20' or case[key] is not None):
                raise ValueError(f'Invalid low-climb metrics at slot {i}')
        expected = summarize(cases, k, sha)
        # Compare serialized JSON to distinguish booleans from integers and normalize tuples.
        if json.dumps(report, sort_keys=True, allow_nan=False) != json.dumps(
                expected, sort_keys=True, allow_nan=False):
            raise ValueError(f'Validation does not match checkpoint or cases at {out}')
        print('ADAPTIVE_VALIDATION_REUSED', json.dumps(report), flush=True)


if __name__ == '__main__':
    try:
        checkpoint, = sys.argv[1:]
        sys.argv = sys.argv[:1]
        run_validation(int(checkpoint))
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
