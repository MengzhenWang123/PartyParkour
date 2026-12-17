"""Within-skill reset experiments. Install after the dynamic sampler, before phase A.

CPU preflight: python -B bcd23_sampler.py B C D (uses the training assets only).
"""
import hashlib
import json
from pathlib import Path

import torch

from phase_reset_ab import BOUNDARIES, COLLISION, RAW, SKILLS

BASE = Path(__file__).resolve().parent / 'vision45'
# paired5/support_raw_student.csv, SHA256 f7c6573e4550e8238d7dc239a94a59e0b96af0fd66ebd9b1077896226c92bf3a
# ref_near_top is the original reference palm within 8 cm of the box top.
# Index by clip 256..295, not by source CSV slot (two unrelated clips are absent).
HIGH_RAW = (
    151,151,171,171,178,178,193,193,149,149,182,182,178,178,197,197,155,155,182,182,
    185,185,193,193,148,148,170,170,192,192,193,193,148,148,182,182,178,178,196,196,
) * 3
# skill, conditional probability, inclusive lead frames at 50 Hz
RULES = {'B': (3, .15, 25, 50), 'C': (4, .10, 50, 75), 'D': (0, .65, None, None)}


def _layout(cmd):
    meta = json.loads((BASE / 'train/cache/layouts.json').read_text(encoding='utf8'))
    if (meta['split'], meta['seed'], meta['fps'], meta['variants'], meta['yaw_limit_deg'],
            tuple(meta['groups']), meta['collision_sha256']) != ('train', 2026121201, 50, 3, 45, SKILLS, COLLISION):
        raise ValueError('Expected the vision45 training terrain')
    ends = cmd.motion.motion_ends.flatten().nonzero().flatten() + 1
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    if hashlib.sha256(ends.cpu().numpy().astype('<i8').tobytes()).hexdigest() != BOUNDARIES:
        raise ValueError('Unexpected merged clip boundaries')
    groups = cmd.motion.motion_idxs.flatten()[starts].long().tolist()
    rows = meta['layouts']
    if (len(rows) != 888 or [r['start'] for r in rows] != starts.tolist()
            or [r['end_exclusive'] for r in rows] != ends.tolist()
            or any((r['slot'], r['variant'], r['clip'], r['group']) != (i, *divmod(i, 296), SKILLS[groups[i]])
                   for i, r in enumerate(rows))):
        raise ValueError('Training motion and layout order disagree')
    return rows, starts, ends


def install_bcd(cmd, arm, seed):
    """Change reset frames only. The dynamic sampler still owns all skill draws."""
    if (not getattr(cmd, '_dynamic_installed', False) or getattr(cmd, '_phase_installed', False)
            or getattr(cmd, '_bcd_installed', False)):
        raise RuntimeError('Install exactly once, between skill_dynamic and phase_reset_ab')
    target, probability, near, far = RULES[arm]
    rows, starts, ends = _layout(cmd)
    device = ends.device
    pool = cmd._expert_frame_pools[target].flatten().long()
    if arm == 'D':
        occupied = torch.tensor([bool(r['yaw_degrees']) for r in rows], device=device)
        has_box = occupied[torch.searchsorted(ends, pool, right=True)]
        clear, boxes = pool[~has_box], pool[has_box]
        if (clear.numel(), boxes.numel()) != (102207, 110619):
            raise ValueError('Unexpected usable walking frames for the training split')
    else:
        first = 216 if arm == 'B' else 256
        slots = [i for i, r in enumerate(rows) if r['group'] == SKILLS[target]]
        if slots != [296*v+i for v in range(3) for i in range(first, first+40)]:
            raise ValueError('Unexpected climb motion IDs')
        slots = torch.tensor(slots, device=device)
        hand = starts.clone()
        hand[slots] += torch.tensor(RAW if arm == 'B' else HIGH_RAW, device=device)
        possible = hand[slots, None] - torch.arange(near, far+1, device=device)
        allowed = torch.zeros(cmd.motion.time_step_total, dtype=torch.bool, device=device)
        allowed[pool] = True
        if ((possible < starts[slots, None]).any() or (hand[slots] >= ends[slots]-1).any()
                or not allowed[possible].all()):
            raise ValueError('Climb anchor or reset window outside original clip and filtered frame pool')
    original = cmd._sample_expert_balanced
    generator = torch.Generator(device=device).manual_seed(int(seed))
    counters = torch.zeros(6, device=device, dtype=torch.long)

    @torch.no_grad()
    def sample(env_ids, n):
        bounds = original(env_ids, n)
        current = cmd.time_steps[env_ids].flatten()
        eligible = cmd.motion_ids[env_ids].flatten() == target
        slot = torch.searchsorted(ends, current, right=True)
        draw = torch.rand(n, device=device, generator=generator) < probability
        selected = eligible & draw
        if arm == 'D':
            before = eligible & occupied[slot]
            free_frame = clear[torch.randint(clear.numel(), (n,), device=device, generator=generator)]
            box_frame = boxes[torch.randint(boxes.numel(), (n,), device=device, generator=generator)]
            updated = torch.where(eligible, torch.where(draw, box_frame, free_frame), current)
            after = selected
        else:
            distance = hand[slot] - current
            before = eligible & (distance >= near) & (distance <= far)
            lead = torch.randint(near, far+1, (n,), device=device, generator=generator)
            updated = torch.where(selected, hand[slot] - lead, current)
            after = before | selected
        cmd.time_steps[env_ids] = updated.reshape_as(cmd.time_steps[env_ids])
        counters[0] += n
        counters[1:] += torch.stack((eligible.sum(), selected.sum(), before.sum(), after.sum(),
                                     (updated != current).sum()))
        return bounds

    def summary(clear=False):
        total, eligible, selected, before, after, changed = counters.tolist()
        if clear:
            counters.zero_()
        # B/C selected is the extra draw; actual includes natural in-window starts.
        # D selected and actual count the with-obstacles subset, conditional on walking.
        return dict(arm=arm, seed=int(seed), skill=SKILLS[target], total=total, eligible=eligible,
                    probability=probability, selected=selected, changed=changed,
                    metric='obstacle' if arm == 'D' else 'raw_palm_lead',
                    lead_frames=None if arm == 'D' else [near, far], original=before, actual=after,
                    selected_rate=selected/eligible if eligible else None,
                    original_rate=before/eligible if eligible else None,
                    actual_rate=after/eligible if eligible else None)

    cmd._sample_expert_balanced = sample
    cmd._bcd_installed = True
    return summary


def cpu_check(arm):
    """Replay identical outer draws twice, checking both the changed and untouched frames."""
    import numpy as np
    from types import SimpleNamespace
    from phase_reset_ab import install_phase
    from skill_dynamic import install_sampler
    with np.load(BASE / 'motions.npz', allow_pickle=False) as data:
        skills = torch.as_tensor(data['motion_idxs'], dtype=torch.long).flatten()
        mask = torch.as_tensor(data['motion_ends'], dtype=torch.bool).flatten()
    pools = [((skills == i) & ~mask).nonzero().flatten() for i in range(5)]
    target, probability, near, far = RULES[arm]
    n = 400_000
    cmd = SimpleNamespace(device='cpu', time_steps=torch.full((n+2,), -1), motion_ids=torch.full((n+2,), -1),
        motion=SimpleNamespace(motion_idxs=skills, motion_ends=mask, time_step_total=skills.numel()),
        motion_cfg=SimpleNamespace(use_adaptive_timesteps_sampler=False, start_at_timestep_zero_prob=0),
        _expert_balancing_active=lambda: True, _sample_expert_balanced=lambda: None, _num_experts=5,
        _expert_frame_pools=pools, _expert_pool_lengths=torch.tensor([p.numel() for p in pools]))
    rows, starts, ends = _layout(cmd)
    install_sampler(cmd, [.20]*5)
    ids = torch.arange(n, 0, -1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(37)
        saved = torch.get_rng_state()
        cmd._sample_expert_balanced(ids, n)
        state = torch.get_rng_state()
        baseline, group = cmd.time_steps[ids], cmd.motion_ids[ids]
        stats = install_bcd(cmd, arm, 859)
        phase = install_phase(cmd, 'raw', 'A', 37)
        torch.set_rng_state(saved)
        lo, hi = cmd._sample_expert_balanced(ids, n)
        if not torch.equal(state, torch.get_rng_state()):
            raise ValueError('Experiment consumed the outer generator')
    sampled = cmd.time_steps[ids]
    chosen = group == target
    if (lo.any() or (hi != skills.numel()).any() or (sampled < 0).any() or mask[sampled].any()
            or not torch.equal(group, cmd.motion_ids[ids]) or not torch.equal(skills[sampled], group)
            or not torch.equal(baseline[~chosen], sampled[~chosen])
            or any((x[[0, -1]] != -1).any() for x in (cmd.motion_ids, cmd.time_steps))):
        raise ValueError('Skill routing, untouched frame, reset bounds or inactive environment changed')
    slot = torch.searchsorted(ends, sampled[chosen], right=True)
    if arm == 'D':
        metric = torch.tensor([bool(r['yaw_degrees']) for r in rows])[slot]
        expected = probability
    else:
        if not torch.equal(slot, torch.searchsorted(ends, baseline[chosen], right=True)):
            raise ValueError('Changed a climb clip or terrain variant')
        anchors = torch.tensor((RAW if arm == 'B' else HIGH_RAW)[:40])
        lead = starts[slot] + anchors[slot % 296 - (216 if arm == 'B' else 256)] - sampled[chosen]
        metric = (lead >= near) & (lead <= far)
        if ((sampled[chosen] != baseline[chosen]) & ~metric).any():
            raise ValueError('Changed a frame outside the intended lead window')
        expected = probability + (1-probability)*120*(far-near+1)/pools[target].numel()
    info = stats(clear=True)
    if (info['total'] != n or info['eligible'] != phase()['resets'][SKILLS[target]]
            or info['actual'] != int(metric.sum()) or info['changed'] != int((sampled != baseline).sum())
            or abs(info['selected_rate']-probability) > .007 or abs(info['actual_rate']-expected) > .007
            or stats()['total'] != 0):
        raise ValueError(f'Unexpected reset statistics: {info}')
    print('BCD23_SAMPLER_CPU_OK', arm, n, info['eligible'],
          round(info['selected_rate'], 5), round(info['actual_rate'], 5), flush=True)
    return info


if __name__ == '__main__':
    import sys
    torch.set_num_threads(1)
    for group in sys.argv[1:] or RULES:
        cpu_check(group)
