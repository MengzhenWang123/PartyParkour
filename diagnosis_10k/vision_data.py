"""Prepare the five-skill PHP depth student. Run once before launching Isaac:

    bash isaac.sh diagnosis_10k/vision_data.py

Pass ``data_root('train')`` or ``data_root('eval')`` to use_cached_terrain.
Each root contains cache/preprocessed.json with motion, collision and depth paths.
Both splits use the 296 source clips, not held-out motions. Only terrain differs.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'layouts_no94' / 'manifest.json'
DEST = HERE / 'vision45'
SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')
COUNTS = (100, 56, 60, 40, 40)
SEEDS = {'train': 2026121201, 'eval': 2026121202}
VARIANTS = 3


def data_root(split, dest=DEST):
    if split not in SEEDS:
        raise ValueError(f'Unknown split: {split}')
    return Path(dest) / split


def inputs(manifest, scratch):
    from wbt_training.config_values.robot_config import G1_29DOF_JOINT_NAMES, G1_32BODY_NAMES
    from wbt_training.training_runs.motion_convert import convert

    clips = [c for c in manifest['clips'] if c['group'] in SKILLS]
    expected = [name for name, n in zip(SKILLS, COUNTS) for _ in range(n)]
    if (manifest['fixture'] or [c['group'] for c in clips] != expected
            or [c['clip'] for c in clips] != list(range(sum(COUNTS)))
            or len({c['source'] for c in clips}) != len(clips)):
        raise ValueError('Expected all 296 unique PHP references in teacher order')
    if set(SEEDS.values()).intersection(r['seed'] for r in manifest['layouts']):
        raise ValueError('Reused teacher layout seed')

    motions, terrains = [], []
    for clip in clips:
        path = Path(clip['source'])
        n = clip['frames']
        if path.stem != clip['name'] or not path.name.endswith('_motion.npz'):
            raise ValueError(f'Unexpected reference name: {path}')
        terrain = path.with_name(path.name.replace('_motion.npz', '_terrain.npy'))
        if not terrain.is_file():
            if clip['group'] != 'locomotion':
                raise FileNotFoundError(terrain)
            terrain = None
        terrains.append(terrain)
        with np.load(path) as raw:
            bm = raw['joint_pos'].shape[1] == 29
        if bm:
            dst = scratch / f"{clip['clip']}_motion.npz"
            if not convert(str(path), str(dst)):
                raise ValueError(f'Failed PHP conversion: {path}')
            path = dst
        with np.load(path) as ref:
            if (ref['fps'].item() != 50 or ref['joint_names'].tolist() != list(G1_29DOF_JOINT_NAMES)
                    or ref['body_names'].tolist() != list(G1_32BODY_NAMES)):
                raise ValueError(f'Incorrect G1 order or frequency: {path}')
            cmd = ref['vel_cmd']
            if cmd.shape != (n, 15) or not np.isfinite(cmd).all():
                raise ValueError(f'Invalid PHP velocity commands: {path}')
            if 'motion_ends' in ref and np.flatnonzero(ref['motion_ends']).tolist() != [n - 1]:
                raise ValueError(f'Unexpected clip boundary: {path}')
        motions.append(path)
    return clips, motions, terrains


def generate(motion, terrain, seed, n_boxes):
    from wbt_training.utils.obstacle_helpers import add_onpath_obstacle_standalone

    # The pinned PHP exporter has no yaw option. Limit only its scalar yaw draw;
    # candidate box sampling, vertex noise, floor and motion translations stay native.
    uniform = np.random.uniform
    yaws = []

    def limit_yaw(low, high, size=None):
        if size is not None:
            return uniform(low, high, size)
        if (low, high) != (-np.pi, np.pi):
            raise ValueError('Unexpected PHP scalar draw; check exporter version')
        yaws.append(uniform(-np.pi / 4, np.pi / 4))
        return yaws[-1]

    with patch.object(np.random, 'uniform', limit_yaw):
        _, path, mesh, _ = add_onpath_obstacle_standalone(VARIANTS, str(motion), str(terrain), seed)
    if len(yaws) != VARIANTS * n_boxes or len(mesh.faces) != (len(yaws) + 1) * 12:
        raise ValueError('Unexpected PHP obstacle or yaw count')
    return Path(path), mesh, np.rad2deg(yaws).reshape(VARIANTS, n_boxes)


def check_motion(path, clips, commands):
    lengths = np.array([c['frames'] for c in clips])
    groups = np.repeat(np.arange(len(SKILLS)), COUNTS)
    ends = np.cumsum(np.tile(lengths, VARIANTS))
    with np.load(path) as data:
        if not np.array_equal(np.flatnonzero(data['motion_ends']) + 1, ends):
            raise ValueError('Corrupt reference boundaries')
        if not np.array_equal(data['motion_idxs'], np.tile(np.repeat(groups, lengths), VARIANTS)):
            raise ValueError('Mismatched PHP skill routing')
        for block in np.split(data['vel_cmd'], VARIANTS):
            if not np.array_equal(block, commands):
                raise ValueError('Velocity commands changed during layout generation')
        for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'):
            values = data[key]
            if len(values) != ends[-1] or not np.isfinite(values).all():
                raise ValueError(f'Invalid reference frames: {key}')
            del values
    return ends


def prepare(source, dest):
    import trimesh
    from wbt_training.utils import multi_motion_helpers as helpers

    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError(f'Refusing to replace an existing dataset: {dest}')
    manifest = json.loads(source.read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        out = scratch / 'result'
        out.mkdir()
        clips, motions, terrains = inputs(manifest, scratch)
        with patch.object(helpers, '_TMP_DIR', scratch):
            motion = helpers.combine_motions(motions)
            helpers.add_motion_idx_from_motion_counts(motion, list(COUNTS))
            terrain = helpers.combine_terrains(terrains)
        with np.load(terrain) as boxes:
            offsets = boxes['obj_count_list']
            if len(offsets) != len(clips) + 1 or np.any(np.diff(offsets)[COUNTS[0]:] == 0):
                raise ValueError('Missing paired obstacle arrays')
        with np.load(motion) as data:
            commands = data['vel_cmd']
            # PHP computes the layout translations from these two arrays alone.
            # Rebuild them for the held-out boxes, then compare every frame before
            # sharing the much larger file containing all the DOFs and commands.
            placements = scratch / 'placements.npz'
            np.savez(placements, body_pos_w=data['body_pos_w'], motion_ends=data['motion_ends'])
        shared = out / 'motions.npz'
        seen = set()
        for split, seed in SEEDS.items():
            cache = data_root(split, out) / 'cache'
            cache.mkdir(parents=True)
            target = data_root(split, dest) / 'cache'
            path, mesh, yaw = generate(motion if split == 'train' else placements, terrain, seed, int(offsets[-1]))
            if split == 'train':
                path.rename(shared)
                ends = check_motion(shared, clips, commands)
            else:
                with np.load(path) as held, np.load(shared) as train:
                    for key in ('body_pos_w', 'motion_ends'):
                        if not np.array_equal(held[key], train[key]):
                            raise ValueError(f'Placement mismatch: {key}')

            # Quantize the common vertices once. The OBJ has enough digits for
            # float32 recovery; depth rays hit exactly the same indexed triangles.
            mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)
            mesh.export(cache / 'collision.obj', digits=15)
            physical = trimesh.load(cache / 'collision.obj', process=False, force='mesh')
            vertices = np.asarray(physical.vertices, dtype=np.float32)
            if (not np.array_equal(vertices, mesh.vertices)
                    or not np.array_equal(physical.faces, mesh.faces)):
                raise ValueError('Physical mesh changed on OBJ export')
            np.savez(cache / 'depth.npz', vertices=vertices, faces=np.asarray(physical.faces, dtype=np.int64))
            geom = mesh.triangles[:-12].reshape(VARIANTS, -1, 12, 3, 3)
            records = []
            for slot, end in enumerate(ends):
                variant, i = divmod(slot, len(clips))
                lo, hi = offsets[i:i+2]
                faces = geom[variant, lo:hi]
                if len(faces):
                    # Ignore the placement of a grid cell when checking for duplicates.
                    key = (i, hashlib.sha256((faces - faces[0, 0, 0]).round(4).tobytes()).hexdigest())
                    if key in seen:
                        raise ValueError(f'Repeated obstacle layout for clip {i}')
                    seen.add(key)
                records.append(dict(slot=slot, variant=variant, clip=i, group=clips[i]['group'],
                                    start=int(ends[slot - 1]) if slot else 0, end_exclusive=int(end),
                                    yaw_degrees=yaw[variant, lo:hi].tolist()))
            assets = dict(motion=str(dest / shared.name), collision=str(target / 'collision.obj'),
                          depth=str(target / 'depth.npz'))
            (cache / 'preprocessed.json').write_text(json.dumps(assets, indent=2))
            meta = dict(split=split, seed=seed, variants=VARIANTS, groups=SKILLS,
                        yaw_limit_deg=45, fps=50, clips=clips, layouts=records,
                        collision_sha256=hashlib.sha256((cache / 'collision.obj').read_bytes()).hexdigest())
            (cache / 'layouts.json').write_text(json.dumps(meta))
        out.rename(dest)
    for split in SEEDS:
        print('READY', split, len(ends), 'clips', int(ends[-1]), 'frames',
              data_root(split, dest) / 'cache/preprocessed.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--dest', type=Path, default=DEST)
    args = parser.parse_args()
    prepare(args.source, args.dest)
