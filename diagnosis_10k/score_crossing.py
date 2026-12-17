'''Score unbroken student trajectories; a diagnostic, not the official PHP benchmark.'''
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / 'vision45' / 'eval'


def first(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def run_starts(mask, frames):
    counts = np.cumsum(np.r_[0, mask], dtype=int)
    return counts[frames:] - counts[:-frames] == frames


def load_mesh(meta):
    with np.load(ROOT / 'cache/depth.npz') as data:
        blocks = data['vertices'][data['faces']].reshape(-1, 12, 3, 3).astype(float)
    ends = np.cumsum([len(r['yaw_degrees']) for r in meta['layouts']])
    assert ends[-1] == len(blocks) - 1
    assert (blocks[-1, 2:4, :, 2] == 0).all() and (blocks[:-1, :2, :, 2] == 0).all()
    assert (blocks[:-1, 2:4, :, 2] > 0).all()
    assert np.array_equal(blocks[:, 2, [0, 2]], blocks[:, 3, [0, 1]])
    return np.split(blocks[:-1], ends[:-1])


def overhead(path, tops):
    # Noisy top corners need not be coplanar; interpolate each triangle.
    height = np.full(len(path), -np.inf)
    for tri in tops.reshape(-1, 3, 3):
        edges = tri[1:] - tri[0]
        assert np.linalg.det(edges[:, :2]) > 0
        uv = (path[:, :2] - tri[0, :2]) @ np.linalg.inv(edges[:, :2])
        inside = (uv >= -1e-7).all(1) & (uv.sum(1) <= 1 + 1e-7)
        height[inside] = np.maximum(height[inside], tri[0, 2] + uv[inside] @ edges[:, 2])
    return height


def platform(ref, blocks, dt):
    # The adjacent, often overlapping mesh boxes jointly represent the platform.
    tops = blocks[:, 2:4]
    centre = tops[:, [0, 0, 0, 1], [0, 1, 2, 2], :2].mean((0, 1))
    hits = np.flatnonzero(np.isfinite(overhead(ref, tops)))
    if not len(hits):
        raise ValueError('Reference missed the platform; verify world coordinates')
    pad = round(.5 / dt)
    axis = ref[min(len(ref)-1, hits[-1]+pad), :2] - ref[max(0, hits[0]-pad), :2]
    assert np.linalg.norm(axis) > .1
    axis /= np.linalg.norm(axis)
    edge = (blocks[..., :2] - centre) @ axis
    lo, hi = edge.min(), edge.max()
    ref_x = (ref[:, :2] - centre) @ axis
    return tops, centre, axis, lo, hi, ref_x


def score(root, ankles, ref, blocks, dt):
    tops, centre, axis, near, far, ref_x = platform(ref, blocks, dt)
    x = (root[:, :2] - centre) @ axis
    ft = (ankles[:, :, :2] - centre) @ axis
    z = overhead(root, tops)
    mid = (near + far) / 2
    span = far - near
    body_z = root[:, 2]
    upright = 1 - 2 * (root[:, 4]**2 + root[:, 5]**2)  # w,x,y,z
    idx = np.arange(len(x))
    # Exclude any trajectory after a sustained collapse.
    fall = first(run_starts((body_z < .35) | (upright < 0), round(.2 / dt)))
    live = idx < (fall if fall is not None else len(x))
    entered = first(live & (x >= near))
    over = np.isfinite(z) & (body_z >= z + .20) & (ankles[:, :, 2].max(1) >= z - .12)
    top = first(live & over & (np.abs(x - mid) <= .20 * span))
    past = (ft.min(1) > far) & (x > far)
    ground = ankles[:, :, 2].min(1) <= .16
    stable = (body_z >= .50) & (upright >= .60)
    eligible = live & (idx > (top if top is not None else len(x)))
    clear = first(eligible & past)
    land = first(eligible & past & ground)
    window = round(.4 / dt) + 1
    stable_end = None
    if land is not None:
        good = live & stable & (x > far)
        stable_windows = run_starts(good, window)
        start = first((eligible & past & ground)[:len(stable_windows)] & stable_windows)
        if start is not None:
            stable_end = start + window - 1
    extended = first(live & stable & (x >= far + 1.5) & (idx >= land)) if stable_end is not None else None
    stages = [('before_approach', entered), ('no_central_crossing', top),
              ('feet_not_clear', clear), ('no_landing', land), ('unstable_or_short', stable_end)]
    status = next((s for s, t in stages if t is None), 'passed')
    box_frames = [first(live & np.isfinite(overhead(root, box))) for box in tops]
    return dict(status=status, entered=entered, top=top, feet_clear=clear,
                landing=land, stable=stable_end, plus_1p5=extended, fall=fall,
                platform_m=round(float(span), 3), ref_start_m=round(float(ref_x[0]-near), 3),
                ref_max_exit_m=round(float(ref_x.max()-far), 3),
                max_exit_m=round(float((x[live] - far).max()), 3),
                first_pelvis_over_each_mesh_piece=box_frames)


def main(k):
    meta = json.loads((ROOT / 'cache/layouts.json').read_text())
    mesh = load_mesh(meta)
    with np.load(ROOT / f'traces_{k}.npz') as tr:
        dt = float(tr['dt'])
        assert np.isclose(dt * meta['fps'], 1.)
        root, ref, ankles = (tr[n].astype(float) for n in ('root', 'ref', 'ankles'))
        duration = tr['duration']
        flags = {f: tr[f] for f in ('strict', 'at_ckpt', 'loose')}
        assert 'ankle' in str(tr['fields'][2]) and 'ankle' in str(tr['fields'][3])
        assert len(mesh) == len(duration) == root.shape[1]
        assert np.max(np.linalg.norm(ref[0] - root[0, :, :3], axis=-1)) < .15
        assert all(np.isfinite(a).all() for a in (root, ref, ankles))
        print('Model', k, str(tr['sha']), 'frames', len(root), 'dt', dt)
    rows = []
    for i, row in enumerate(meta['layouts']):
        n = int(duration[i]) + 1
        assert i == row['slot'] and n == row['end_exclusive'] - row['start'] - 1
        assert n <= len(root) and np.allclose(np.linalg.norm(root[:n, i, 3:], axis=1), 1., atol=1e-3)
        case = {key: row[key] for key in ('slot', 'clip', 'variant', 'group')}
        case.update(last_frame=n-1, pieces=len(mesh[i]), **{f: int(flags[f][i]) for f in flags})
        if row['group'] == 'locomotion':
            case.update(status='not_applicable')  # Some walks have distractors.
        else:
            case.update(score(root[:n, i], ankles[:n, i], ref[:n, i], mesh[i], dt))
        rows.append(case)
    with (ROOT / f'crossing_{k}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=max(rows, key=len).keys())
        writer.writeheader()
        writer.writerows(rows)
    for group in meta['groups'][1:]:
        group_rows = [r for r in rows if r['group'] == group]
        print(group, len(group_rows), dict(Counter(r['status'] for r in group_rows)))
        print({key: sum(r[key] is not None for r in group_rows)
               for key in ('entered', 'top', 'feet_clear', 'landing', 'stable', 'plus_1p5', 'fall')})
        print('passed despite strict stop', sum(r['strict'] > 0 and r['stable'] is not None for r in group_rows),
              'ref_start_max', max(r['ref_start_m'] for r in group_rows),
              'ref_exit_min', min(r['ref_max_exit_m'] for r in group_rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=int)
    main(p.parse_args().checkpoint)
