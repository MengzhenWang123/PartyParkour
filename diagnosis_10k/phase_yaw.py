"""Replay paired vision45 boxes with yaw scaled to +/-20 deg on CPU.

Run as a separate process before phase_train.py. Training calls check_yaw_cache()
only; it does not regenerate anything or reseed a training process.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import vision_data as vd


BASE = vd.DEST / 'train' / 'cache'
G = vd.DEST / 'phase_ab' / 'G' / 'cache'
EVAL = vd.DEST / 'eval' / 'cache'
EVAL20 = vd.DEST / 'eval20' / 'cache'
MOTION = vd.DEST / 'motions.npz'
SEED = 2026121201
RATIO = 20 / 45
BOXES = 3417
COLLISION = '739dc1247e21b098fe29b5b77af9bb2b6c221c08f7eca6a5af7f6d95f2829c5b'
EVAL_COLLISION = '43045b7e1b9ac6e7550ed358f7bfabe98589f8868a20cdc8423f0fca3308d209'
BOUNDARIES = 'dc4981ec0eeb09bc6f0514e9acfb236a763ac70e8fa0baf6c831b71f19e338cb'


def _assets(cache):
    return dict(motion=str(MOTION), depth=str(cache / 'depth.npz'), collision=str(cache / 'collision.obj'))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(cache, target):
    import trimesh

    meta = json.loads((cache / 'layouts.json').read_text())
    if (json.loads((cache / 'preprocessed.json').read_text()) != _assets(target)
            or _digest(cache / 'collision.obj') != meta['collision_sha256']):
        raise ValueError(f'Asset path or collision digest mismatch: {cache}')
    mesh = trimesh.load(cache / 'collision.obj', process=False, force='mesh')
    with np.load(cache / 'depth.npz') as depth:
        vertices, faces = depth['vertices'], depth['faces']
    if (vertices.shape != ((BOXES + 1) * 8, 3) or faces.shape != ((BOXES + 1) * 12, 3)
            or vertices.dtype != np.float32 or faces.dtype != np.int64 or not np.isfinite(vertices).all()
            or not np.array_equal(vertices, mesh.vertices.astype(np.float32))
            or not np.array_equal(faces, mesh.faces)):
        raise ValueError(f'Physical and depth triangles differ: {cache}')
    return meta, vertices, faces


def _baseline(split='train'):
    cache, seed, collision = {'train': (BASE, SEED, COLLISION),
                              'eval': (EVAL, 2026121202, EVAL_COLLISION)}[split]
    meta, vertices, faces = _read(cache, cache)
    clips, rows = meta['clips'], meta['layouts']
    if ((meta['split'], meta['seed'], meta['fps'], meta['variants'], meta['yaw_limit_deg'],
         meta['collision_sha256']) != (split, seed, 50, 3, 45, collision)
            or meta['groups'] != list(vd.SKILLS) or len(rows) != 888
            or [c['group'] for c in clips] != np.repeat(vd.SKILLS, vd.COUNTS).tolist()
            or [c['clip'] for c in clips] != list(range(296))):
        raise ValueError(f'Expected the original 296-clip vision45 {split} cache')
    ends = np.cumsum(np.tile([c['frames'] for c in clips], 3)).astype('<i8')
    if hashlib.sha256(ends.tobytes()).hexdigest() != BOUNDARIES:
        raise ValueError('Paired clip lengths changed')
    with np.load(MOTION) as ref:
        if not np.array_equal(np.flatnonzero(ref['motion_ends']) + 1, ends):
            raise ValueError(f'Shared motion does not match the {split} cache')
    for slot, row in enumerate(rows):
        variant, i = divmod(slot, len(clips))
        if ((row['slot'], row['variant'], row['clip'], row['group'], row['start'], row['end_exclusive'])
                != (slot, variant, i, clips[i]['group'], ends[slot - 1] if slot else 0, ends[slot])
                or len(row['yaw_degrees']) != len(rows[i]['yaw_degrees'])):
            raise ValueError(f'Unexpected {split} slot: {slot}')
    expected = np.random.RandomState(seed).uniform(-np.pi / 4, np.pi / 4, BOXES)
    if not np.allclose(np.concatenate([r['yaw_degrees'] for r in rows]), np.rad2deg(expected),
                       rtol=0, atol=1e-12):
        raise ValueError(f'{split} yaw sequence changed')
    return meta, vertices, faces


def _scaled_meta(base, digest):
    rows = [dict(r, yaw_degrees=[y * RATIO for y in r['yaw_degrees']]) for r in base['layouts']]
    label = 'G: scale training yaw by 20/45' if base['split'] == 'train' else 'paired eval: scale held-out yaw by 20/45'
    return dict(base, yaw_limit_deg=20, layouts=rows, collision_sha256=digest,
                source_collision_sha256=base['collision_sha256'], intervention=label)


def _verify(cache, base, vertices, faces):
    target = {'train': G, 'eval': EVAL20}[base['split']]
    meta, changed, indices = _read(cache, target)
    digest = meta['collision_sha256']
    if (meta != _scaled_meta(base, digest) or digest == base['collision_sha256'] or not np.array_equal(faces, indices)
            or not np.array_equal(vertices[:, 2], changed[:, 2])
            or not np.array_equal(vertices[-8:], changed[-8:]) or np.array_equal(vertices, changed)):
        raise ValueError('Only the obstacle yaw should change')
    return target / 'preprocessed.json', digest


def check_yaw_cache(split='train'):
    """Read-only preflight, including indexed collision vs. depth mesh checks."""
    return _verify({'train': G, 'eval': EVAL20}[split], *_baseline(split))


def _inputs(scratch, meta):
    from wbt_training.utils import multi_motion_helpers as helpers

    roots, commands, terrains = [], [], []
    for clip in meta['clips']:
        source = Path(clip['source'])
        terrain = source.with_name(source.name.replace('_motion.npz', '_terrain.npy'))
        if not terrain.exists() and clip['group'] == 'locomotion':
            terrain = None
        terrains.append(terrain)
        # PHP's placement grid uses root XY only. Both source formats have root at 0.
        with np.load(source) as raw:
            root = raw['body_pos_w'][:, :1, :].copy()
            cmd = raw['vel_cmd']
            if len(root) != clip['frames'] or cmd.shape != (len(root), 15) or not np.isfinite(cmd).all():
                raise ValueError(f'Unexpected source motion: {source}')
            roots.append(root)
            commands.append(cmd)
    ends = vd.check_motion(MOTION, meta['clips'], np.concatenate(commands))[:len(roots)]
    boundaries = np.zeros(int(ends[-1]), dtype=bool)
    boundaries[ends - 1] = True
    placements = scratch / 'placements.npz'
    np.savez(placements, body_pos_w=np.concatenate(roots), motion_ends=boundaries)
    with patch.object(helpers, '_TMP_DIR', scratch):
        terrain = helpers.combine_terrains(terrains)
    with np.load(terrain) as data:
        counts = np.diff(data['obj_count_list'])
    if not np.array_equal(np.tile(counts, 3), [len(r['yaw_degrees']) for r in meta['layouts']]):
        raise ValueError('Paired box counts changed')
    return placements, terrain


def _generate(scratch, base, vertices, faces):
    from wbt_training.utils import obstacle_helpers as php

    motion, terrain = _inputs(scratch, base)
    make_mesh = php.save_obstacles_to_file
    capture = {}

    def record(state, origins, spacing):
        capture.update(args=(state.clone(), origins.copy(), spacing), rng=np.random.get_state())
        return make_mesh(state, origins, spacing)

    with patch.object(php, 'save_obstacles_to_file', record):
        path, old, yaw = vd.generate(motion, terrain, base['seed'], BOXES // vd.VARIANTS)
    with np.load(path) as placed, np.load(MOTION) as ref:
        if not np.array_equal(placed['body_pos_w'], ref['body_pos_w'][:, :1]):
            raise ValueError('Reference world positions changed')
    if (not np.array_equal(old.vertices.astype(np.float32), vertices) or not np.array_equal(old.faces, faces)
            or not np.array_equal(yaw.ravel(), np.concatenate([r['yaw_degrees'] for r in base['layouts']]))):
        raise ValueError('Original +/-45 mesh did not replay exactly')

    # Reuse the exact chosen candidate poses. Replay the original draws *before*
    # adding the world-space vertex noise, so the noise itself is never rotated.
    rng = np.random.RandomState(0)
    rng.set_state(capture['rng'])
    angles = []

    def scale_draw(low, high, size=None):
        if size is not None:
            return rng.uniform(low, high, size)
        if (low, high) != (-np.pi, np.pi):
            raise ValueError('Unexpected PHP scalar draw')
        angles.append(rng.uniform(-np.pi / 4, np.pi / 4) * RATIO)
        return angles[-1]

    with patch.object(np.random, 'uniform', scale_draw):
        _, mesh = make_mesh(*capture['args'])
    if not np.allclose(np.rad2deg(angles), yaw.ravel() * RATIO, rtol=0, atol=1e-12):
        raise ValueError('Paired yaw replay failed')
    return mesh


def prepare(split='train'):
    target = {'train': G, 'eval': EVAL20}[split]
    if target.exists():
        return check_yaw_cache(split)
    baseline = _baseline(split)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        scratch = Path(tmp)
        out = scratch / 'cache'
        out.mkdir()
        mesh = _generate(scratch, *baseline)
        mesh.vertices = mesh.vertices.astype(np.float32)
        mesh.export(out / 'collision.obj', digits=15)
        np.savez(out / 'depth.npz', vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.int64))
        meta = _scaled_meta(baseline[0], _digest(out / 'collision.obj'))
        (out / 'layouts.json').write_text(json.dumps(meta))
        (out / 'preprocessed.json').write_text(json.dumps(_assets(target), indent=2))
        result = _verify(out, *baseline)
        out.rename(target)
    return result


if __name__ == '__main__':
    import torch

    torch.set_num_threads(2)
    print('READY G', *prepare(), flush=True)
