"""Dynamic five-skill reset scheduling (see skill_sampling_replay.py for -04 rule).

Integration (before install_phase):
    state = initialize()  # main 10000/10500/11000, validates all checkpoint files
    set_probs = install_sampler(cmd, state['probs'])
    # rank 0 after a complete autonomous evaluation
    state = advance(state, 11500, BRANCH)  # defaults to vision45/skill_dynamic_dual
    # broadcast the entire JSON state, checkpoint it, then on each rank
    state = restore(state)
    set_probs(state['probs'])
Keys: last, history, previous, probs, target, gaps. No mutation of input snapshots.
"""
import hashlib
import json
from pathlib import Path

from skill_sampling_replay import (BASE, MESH, SKILLS, TEACHER, TOTALS, UNIFORM,
                                   next_probs, validated_student, validated_teacher)

MAIN = BASE / 'adaptive_dual'
BRANCH = BASE / 'skill_dynamic_dual'
START = 11000
NTEACH = (297, 165, 176, 110, 104)
# Canonical digests cover the exact slots, not just the number of successes.
POOL_SHA = 'cb3bac0ba5d7b36b73b1955a17e6d51bc7da8462356eb832f6f4005ce7d19dd8'
SOURCE = {
    10000: '78efe136ebec988bc5462db6eec58b5484d7c7a08ee6a083de558439d7fe3b5a',
    10500: '716338a8d6278959cbb5c1d5a84d1bf2e0628fb26abdbc9d144cdd968491e5e6',
    11000: 'b231592164f77f63ec056f8bc0974ba656047ad9d04ad184133944a5bf710ddb',
}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, allow_nan=False, sort_keys=True).encode()).hexdigest()


def _teacher(base):
    rows, pools = validated_teacher(base)
    if _digest(pools) != POOL_SHA or tuple(map(len, pools)) != NTEACH:
        raise ValueError('Teacher success slots differ from the 19000 paired replay')
    meta = json.loads((base / 'eval/cache/layouts.json').read_text(encoding='utf8'))
    if (meta['split'], meta['seed'], meta['variants'], meta['yaw_limit_deg'], meta['fps'],
            tuple(meta['groups']), meta['collision_sha256'], len(meta['layouts'])) != (
            'eval', 2026121202, 3, 45, 50, SKILLS, MESH, sum(TOTALS)):
        raise ValueError('Unexpected validation layout manifest')
    for j, (layout, ref) in enumerate(zip(meta['layouts'], rows)):
        if any(str(layout[k]) != ref[k] for k in ('slot', 'clip', 'variant', 'group')):
            raise ValueError(f'Teacher and validation layouts disagree at slot {j}')
    return rows, pools


def _load(root, k, teacher, *, verify_checkpoint=True):
    rows, pools = teacher
    directory = root / 'eval' / str(k)
    checkpoint = root / 'train' / f'model_{k:05d}.pt'
    for path in (directory / 'result.json', directory / 'cases.json', checkpoint):
        if path.resolve() != root.parent.resolve() / path.relative_to(root.parent):
            raise ValueError(f'Wrong run path {path}')
    cases, report = validated_student(directory, k, rows)
    digest = _digest((cases, report))
    if k in SOURCE and digest != SOURCE[k]:
        raise ValueError(f'Wrong source evaluation at {k}')
    if verify_checkpoint and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report['sha']:
        raise ValueError(f'Evaluation and checkpoint disagree at {k}')
    return dict(iteration=k, run=root.name, sha=report['sha'], digest=digest,
                successes=report['successes'],
                paired=[sum(cases[j]['passed'] for j in pool) for pool in pools])


def _decision(history, previous):
    if len(history) != 3 or len(previous) != 5:
        raise ValueError('Three contiguous validations and five previous probabilities required')
    last = history[-1]['iteration']
    if type(last) is not int or last < START or last % 500:
        raise ValueError('Invalid sampling clock')
    if last == START and tuple(previous) != UNIFORM:
        raise ValueError('Must start from the uniform control distribution')
    for k, row in zip(range(last-1000, last+1, 500), history):
        if (row['iteration'] != k or row['run'] != (MAIN.name if k <= START else BRANCH.name)
                or (k in SOURCE and row['digest'] != SOURCE[k])
                or any(len(row[key]) != 64 or any(c not in '0123456789abcdef' for c in row[key])
                       for key in ('sha', 'digest'))
                or len(row['paired']) != 5 or len(row['successes']) != 5):
            raise ValueError(f'Unexpected validation history at {k}')
        for both, student, teacher, total in zip(row['paired'], row['successes'], NTEACH, TOTALS):
            if (type(both) is not int or type(student) is not int or not 0 <= both <= teacher
                    or not 0 <= student-both <= total-teacher):
                raise ValueError(f'Invalid paired counts at {k}')
    gaps = [1 - (sum(row['paired'][i] for row in history) / n) / len(history)
            for i, n in enumerate(NTEACH)]
    target, probs = next_probs(gaps, previous)
    state = dict(version=1, teacher=TEACHER, mesh=MESH, skills=list(SKILLS),
                 denominators=list(NTEACH), last=last, history=history, previous=list(previous),
                 gaps=gaps, target=list(target), probs=list(probs))
    state['checksum'] = _digest(state)
    return state


def initialize(*, base=BASE, verify_checkpoint=True):
    """Make one decision from the last three control results. Offline replay may omit weights."""
    refs = _teacher(Path(base))
    history = [_load(Path(base) / MAIN.name, k, refs, verify_checkpoint=verify_checkpoint) for k in SOURCE]
    return _decision(history, UNIFORM)


def restore(state):
    """Check a checkpoint or broadcast snapshot without advancing the sampling clock."""
    snapshot = json.loads(json.dumps(state, allow_nan=False))
    expected = _decision(snapshot['history'], snapshot['previous'])
    if _digest(snapshot) != _digest(expected):
        raise ValueError('Inconsistent sampling snapshot')
    return expected


def advance(state, iteration, root=BRANCH, *, base=BASE):
    """Advance exactly once. If the result is absent the caller keeps the old snapshot."""
    old = restore(state)
    if iteration != old['last'] + 500:
        raise ValueError(f'Expected validation {old["last"] + 500}, got {iteration}')
    root = Path(root)
    if root.resolve() in (MAIN.resolve(), (BASE / 'low25_dual').resolve()):
        raise ValueError('Control evaluations must not update the dynamic run')
    row = _load(root, iteration, _teacher(Path(base)))
    row['run'] = BRANCH.name  # Allows a temporary validation tree in the CPU probe.
    return _decision(old['history'][1:] + [row], old['probs'])


def install_sampler(cmd, probs):
    """Install before phase statistics. The returned setter only affects subsequent resets."""
    import torch
    from low25_sampler import POOL_SIZES
    if any(getattr(cmd, key, False) for key in ('_phase_installed', '_low25_installed', '_dynamic_installed')):
        raise RuntimeError('Install the dynamic sampler only once, before install_phase')
    if (not cmd._expert_balancing_active() or cmd._num_experts != 5
            or not callable(cmd._sample_expert_balanced)
            or tuple(cmd._expert_pool_lengths.tolist()) != POOL_SIZES
            or tuple(p.numel() for p in cmd._expert_frame_pools) != POOL_SIZES):
        raise ValueError('Expected five filtered vision45 training pools')
    # Four internal edges make it impossible to sample class 5 through rounding.
    edges = torch.empty(4, dtype=torch.float32, device=cmd.device)

    @torch.no_grad()
    def set_probs(values):
        values = tuple(values)
        next_probs((0.,) * 5, values)  # Validate range, size and normalization before changing the CDF.
        edges.copy_(torch.tensor(values[:-1], dtype=edges.dtype, device=edges.device).cumsum(0))

    @torch.no_grad()
    def sample(env_ids, n):
        expert_ids = torch.searchsorted(edges, torch.rand(n, device=cmd.device), right=True)
        lengths = cmd._expert_pool_lengths[expert_ids]
        positions = (torch.rand(n, device=cmd.device) * lengths.float()).long()
        frames = torch.empty(n, dtype=torch.long, device=cmd.device)
        for e, pool in enumerate(cmd._expert_frame_pools):
            mask = expert_ids == e
            frames[mask] = pool[positions[mask]]
        cmd.time_steps[env_ids] = frames
        cmd.motion_ids[env_ids] = expert_ids
        return torch.zeros_like(frames), torch.full_like(frames, cmd.motion.time_step_total)

    set_probs(probs)
    cmd._sample_expert_balanced = sample
    cmd._dynamic_installed = True
    return set_probs


def cpu_check():
    """Exercise both distributions through the real phase hook, using the filtered motion pools."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    from phase_reset_ab import install_phase
    torch.set_num_threads(1)
    torch.manual_seed(37)
    with np.load(BASE / 'motions.npz', allow_pickle=False) as f:
        skills = torch.as_tensor(f['motion_idxs'], dtype=torch.long).flatten()
        ends = torch.as_tensor(f['motion_ends'], dtype=torch.bool).flatten()
    pools = [((skills == i) & ~ends).nonzero().flatten() for i in range(5)]
    n = 400_000
    cmd = SimpleNamespace(
        device='cpu', motion=SimpleNamespace(motion_idxs=skills, motion_ends=ends,
                                              time_step_total=skills.numel()),
        motion_cfg=SimpleNamespace(use_adaptive_timesteps_sampler=False, start_at_timestep_zero_prob=0),
        _expert_balancing_active=lambda: True, _num_experts=5, _sample_expert_balanced=lambda: None,
        _expert_frame_pools=pools, _expert_pool_lengths=torch.tensor([p.numel() for p in pools]),
        time_steps=torch.full((n + 2,), -1), motion_ids=torch.full((n + 2,), -1))
    state = initialize()
    setter = install_sampler(cmd, state['probs'])
    counts = install_phase(cmd, 'raw', 'A', 37)
    ids = torch.arange(n, 0, -1)
    for index, probs in enumerate([state['probs'], state['target']]):
        if index:
            before = cmd.motion_ids.clone(), cmd.time_steps.clone()
            setter(probs)
            if not torch.equal(cmd.motion_ids, before[0]) or not torch.equal(cmd.time_steps, before[1]):
                raise ValueError('Updating probabilities affected running episodes')
        start, stop = cmd._sample_expert_balanced(ids, n)
        sampled, group = cmd.time_steps[ids], cmd.motion_ids[ids]
        if (start.any() or (stop != skills.numel()).any() or ends[sampled].any()
                or not torch.equal(skills[sampled], group) or (sampled < 0).any()
                or any((x[[0, -1]] != -1).any() for x in (cmd.motion_ids, cmd.time_steps))):
            raise ValueError('Invalid skill routing or frame bounds')
        observed = counts(clear=True)['resets']
        if any(abs(observed[name] / n - p) > .003 for name, p in zip(SKILLS, probs)):
            raise ValueError(f'Unexpected frequencies {observed}')
        for i, pool in enumerate(pools):
            loc = torch.searchsorted(pool, sampled[group == i])
            bins = torch.bincount(loc * 10 // pool.numel(), minlength=10) / loc.numel()
            if (bins - .1).abs().max() > .007:
                raise ValueError(f'Biased frame draw for {SKILLS[i]}: {bins}')
        print('SKILL_DYNAMIC_CPU_OK', index, probs, observed, flush=True)


if __name__ == '__main__':
    cpu_check()
