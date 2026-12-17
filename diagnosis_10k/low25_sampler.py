"""25% low climb ablation. Install on the training command before install_phase.

CPU check with the real motion pools: python diagnosis_10k/low25_sampler.py
"""
from pathlib import Path

import torch

from phase_reset_ab import SKILLS


PROBS = (.20, .175, .175, .25, .20)
POOL_SIZES = (212826, 76860, 79359, 98322, 75453)


def install_sampler(cmd):
    """Only the skill draw changes. Keep VisionStudent's end-filtered frame pools."""
    if getattr(cmd, '_phase_installed', False) or getattr(cmd, '_low25_installed', False):
        raise RuntimeError('Install low25 once, before phase statistics')
    if (not cmd._expert_balancing_active() or cmd._num_experts != 5
            or not callable(cmd._sample_expert_balanced)
            or tuple(cmd._expert_pool_lengths.tolist()) != POOL_SIZES
            or tuple(p.numel() for p in cmd._expert_frame_pools) != POOL_SIZES):
        raise ValueError('Expected five filtered vision45 training pools')

    # Each ticket has probability 1/40. Shift one ticket from each step skill to low climb.
    tickets = torch.tensor([i for i, p in enumerate(PROBS) for _ in range(round(40 * p))],
                           device=cmd.device, dtype=torch.long)

    @torch.no_grad()
    def sample(env_ids, n):
        expert_ids = tickets[torch.randint(0, 40, (n,), device=cmd.device)]
        # Same per-skill frame draw and full-buffer reset bounds as PhpMotionCommand.
        pool_len_for_env = cmd._expert_pool_lengths[expert_ids]
        pool_pos = (torch.rand(n, device=cmd.device) * pool_len_for_env.float()).long()
        frames = torch.empty(n, dtype=torch.long, device=cmd.device)
        for e, pool in enumerate(cmd._expert_frame_pools):
            mask = expert_ids == e
            if mask.any():
                frames[mask] = pool[pool_pos[mask]]
        cmd.time_steps[env_ids] = frames
        cmd.motion_ids[env_ids] = expert_ids
        return torch.zeros_like(frames), torch.full_like(frames, cmd.motion.time_step_total)

    cmd._sample_expert_balanced = sample
    cmd._low25_installed = True
    return dict(zip(SKILLS, PROBS))


def cpu_check():
    """Run without Isaac or a GPU. Check real reset bounds, routing, rates and within-skill coverage."""
    import numpy as np
    from types import SimpleNamespace
    from phase_reset_ab import install_phase

    torch.set_num_threads(1)
    torch.manual_seed(37)
    with np.load(Path(__file__).resolve().parent / 'vision45/motions.npz', allow_pickle=False) as f:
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
    install_sampler(cmd)
    counts = install_phase(cmd, 'raw', 'A', 37)
    ids = torch.arange(n, 0, -1)
    start, stop = cmd._sample_expert_balanced(ids, n)
    sampled, group = cmd.time_steps[ids], cmd.motion_ids[ids]
    if (start.any() or (stop != skills.numel()).any() or ends[sampled].any()
            or not torch.equal(skills[sampled], group) or (sampled < 0).any()
            or any((x[[0, -1]] != -1).any() for x in (cmd.motion_ids, cmd.time_steps))):
        raise RuntimeError('Invalid routing, reset bounds or updates outside the reset subset')
    frequencies = torch.bincount(group, minlength=5) / n
    if (frequencies - torch.tensor(PROBS)).abs().max() > .003:
        raise RuntimeError(f'Unexpected skill frequencies: {frequencies}')
    for i, pool in enumerate(pools):
        idx = torch.searchsorted(pool, sampled[group == i])
        bins = torch.bincount(idx * 10 // pool.numel(), minlength=10) / idx.numel()
        if (bins - .1).abs().max() > .007:
            raise RuntimeError(f'Biased frame draw for {SKILLS[i]}: {bins}')
    print('LOW25_CPU_OK', counts()['resets'], flush=True)


if __name__ == '__main__':
    cpu_check()
