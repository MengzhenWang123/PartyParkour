"""Reset-time ablation for the vision45 student, after VisionStudent.load_teacher.

    phase = install_phase(algo.unified_teacher.cmd.command, layouts_json, 'B', seed)
    print(json.dumps(phase()))   # per-rank, cumulative; phase(clear=True) for intervals

Use a different seed per rank. PHP still draws the skill, clip, layout and
original frame. Only B changes the time within an already selected low climb.
"""
import csv
import hashlib
import json
from pathlib import Path

import torch


SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')
LOW = 3
COLLISION = '739dc1247e21b098fe29b5b77af9bb2b6c221c08f7eca6a5af7f6d95f2829c5b'
BOUNDARIES = 'dc4981ec0eeb09bc6f0514e9acfb236a763ac70e8fa0baf6c831b71f19e338cb'
SLOTS = tuple(v * 296 + i for v in range(3) for i in range(216, 256))

# pair_support.py: first reference palm centre within 8 cm of any box top.
# Zero-based local reference frames, in slot order. No policy outcomes used.
TRAIN = (
    160,163,170,156,197,193,213,250,156,156,167,284,195,208,204,218,155,180,172,179,
    214,210,222,199,197,158,201,204,197,201,240,311,170,168,181,162,193,187,225,213,
    171,154,210,172,188,190,203,210,161,163,193,186,184,187,309,200,158,164,176,172,
    203,214,209,223,153,155,192,180,185,205,222,215,149,169,182,188,194,298,210,203,
    156,154,193,170,194,180,218,203,138,501,182,172,188,187,216,213,161,175,176,169,
    211,222,205,210,514,154,186,203,178,186,211,208,155,155,175,196,206,192,212,206,
)
# Optional independent anchors from the 40 unrandomized paired terrains.
RAW = (
    167,167,181,181,197,197,212,212,166,166,183,183,197,197,212,212,167,167,182,182,
    216,216,211,212,167,167,199,199,196,196,212,212,167,167,183,183,197,197,212,212,
) * 3


def _anchors(phase_file, ends):
    if phase_file == 'raw':
        return RAW
    if phase_file is None:
        return TRAIN
    path = Path(phase_file)
    if path.suffix == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = sorted((int(r['slot']), int(r['ref_near_top'])) for r in csv.DictReader(f)
                          if r['split'] == 'train' and r['group'] == SKILLS[LOW])
        if rows != list(zip(SLOTS, TRAIN)):
            raise ValueError('Expected the 120 vision45 train reference-palm anchors')
    else:
        meta = json.loads(path.read_text(encoding='utf8'))
        if (meta['split'], meta['seed'], meta['fps'], meta['variants'], meta['collision_sha256']) != (
                'train', 2026121201, 50, 3, COLLISION):
            raise ValueError('Phase anchors are specific to the vision45 training terrain')
        rows = meta['layouts']
        if ([r['end_exclusive'] for r in rows] != ends.tolist() or any(
                (r['slot'], r['variant'], r['clip']) != (s, *divmod(s, 296)) for s, r in enumerate(rows))):
            raise ValueError('Unexpected training layout order')
    return TRAIN


def install_phase(cmd, phase_file, variant, seed):
    """Use train/cache/layouts.json (preferred), a train support CSV or embedded
    train anchors (None). Explicit 'raw' uses the source pair for every layout.
    The returned callable reads counts without syncing the CPU on each reset.
    """
    variant = variant.upper()
    if variant not in ('A', 'B') or getattr(cmd, '_phase_installed', False):
        raise ValueError('Install exactly one A or B reset hook')
    if (not cmd._expert_balancing_active() or cmd._num_experts != 5
            or cmd.motion_cfg.use_adaptive_timesteps_sampler or cmd.motion_cfg.start_at_timestep_zero_prob
            or cmd._expert_pool_lengths[LOW].item() != 98322):
        raise ValueError('Expected the balanced five-skill VisionStudent reset pools')
    device = cmd.time_steps.device
    ends = cmd.motion.motion_ends.flatten().nonzero().flatten() + 1
    if hashlib.sha256(ends.cpu().numpy().astype('<i8').tobytes()).hexdigest() != BOUNDARIES:
        raise ValueError('Expected the 888 vision45 clip boundaries')
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    low = (cmd.motion.motion_idxs.flatten()[starts] == LOW).nonzero().flatten()
    if low.tolist() != list(SLOTS):
        raise ValueError('Unexpected low-climb slots')
    anchors = _anchors(phase_file, ends)
    hand = starts.clone()
    hand[low] += torch.tensor(anchors, device=device)
    if ((hand[low] - 25 < starts[low]) | (hand[low] >= ends[low] - 1)).any():
        raise ValueError('Palm window crosses a clip boundary')
    # An 8 cm gate can miss first ascent on a rotated mesh. Expose late
    # anchors instead of silently replacing them or filtering difficult clips.
    late = torch.zeros_like(ends, dtype=torch.bool)
    late[low] = torch.tensor(anchors, device=device) - torch.tensor(RAW, device=device) > 50
    late_slots = late.nonzero().flatten().tolist()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    original = cmd._sample_expert_balanced
    counts = torch.zeros(9, device=device, dtype=torch.long)

    @torch.no_grad()
    def sample(env_ids, n):
        bounds = original(env_ids, n)
        skill = cmd.motion_ids[env_ids].flatten().long()
        current = cmd.time_steps[env_ids]
        slot = torch.searchsorted(ends, current, right=True)
        anchor = hand[slot]
        is_low = skill == LOW
        before = is_low & (current >= anchor - 25) & (current <= anchor - 5)
        if variant == 'B':
            selected = is_low & (torch.rand(n, device=device, generator=gen) < .5)
            lead = torch.randint(5, 26, (n,), device=device, generator=gen)
            cmd.time_steps[env_ids] = torch.where(selected, anchor - lead, current)
        else:
            selected = torch.zeros_like(is_low)
        actual = cmd.time_steps[env_ids]
        window = is_low & (actual >= anchor - 25) & (actual <= anchor - 5)
        counts[:5].scatter_add_(0, skill, torch.ones_like(skill))
        counts[5:].add_(torch.stack((selected.sum(), before.sum(), window.sum(),
                                     (selected & late[slot]).sum())))
        return bounds

    def summary(clear=False):
        values = counts.tolist()
        if clear:
            counts.zero_()
        return dict(variant=variant, seed=int(seed), anchors='raw' if anchors is RAW else 'train',
                    resets=dict(zip(SKILLS, values[:5])), total=sum(values[:5]), low=values[LOW],
                    selected=values[5], original_window=values[6], actual_window=values[7],
                    late_slots=late_slots, selected_late=values[8])

    cmd._sample_expert_balanced = sample
    cmd._phase_installed = True
    return summary
