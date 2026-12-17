"""Draw training resets from a skill mixture while retaining PHP failure weights within each skill."""
import numpy as np
import torch

class SkillSampler:
    weights = {"locomotion": .15, "low-step": .15, "high-step": .15,
               "low-climb-76": .275, "high-climb-76": .275}

    def __init__(self, cmd, manifest, rows):
        self.sampler = cmd.adaptive_timesteps_sampler
        self.ends = cmd.motion.motion_end_idx
        self.device = self.ends.device
        end = self.ends.cpu().numpy()
        total, bins = int(end[-1]), self.sampler.num_bins
        group_id = {name: i for i, name in enumerate(self.weights)}
        group = np.array([group_id.get(manifest["clips"][r["clip"]]["group"], -1) for r in rows])
        # Keep global slots intact: the height map and motion lookup both use them.
        allowed = [r for r, gid in zip(rows, group) if gid >= 0]
        counts = np.bincount(group[group >= 0], minlength=5)
        if (counts.tolist() != [6400, 3584, 3840, 2560, 2560]
                or len({r['clip'] for r in allowed}) != 296
                or len({(r['clip'], r['variant']) for r in allowed}) != 18944
                or any(r['split'] != 'train' or not 0 <= r['variant'] < 64 for r in allowed)):
            raise ValueError('Expected 296 official references with 64 training layouts each')
        print('FIVE_LAYOUTS', dict(zip(self.weights, counts.tolist())), flush=True)
        self.allowed = torch.as_tensor(group >= 0, device=self.device)
        self.target = torch.tensor(list(self.weights.values()), device=self.device)
        # PHP advances a reset on the terminal frame to the next clip. Only draw
        # frames that can start a transition within the requested skill.
        native_edges = (np.arange(bins + 1, dtype=np.int64) * total + bins - 1) // bins
        edges = np.union1d(native_edges, end)
        lo, hi = edges[:-1], edges[1:]
        slot = np.searchsorted(end, lo, side="right")
        gid = group[slot]
        hi = np.minimum(hi, end[slot] - 1)
        keep = (gid >= 0) & (lo < hi)
        gid, lo, hi = gid[keep], lo[keep], hi[keep]
        ids = np.searchsorted(native_edges, lo, side="right") - 1
        assert len(set(gid.tolist())) == len(self.weights) and np.isclose(sum(self.weights.values()), 1.)
        as_tensor = lambda v: torch.as_tensor(v, device=self.device)
        self.bin_id, self.group_id = as_tensor(ids), as_tensor(gid)
        self.lo, self.width = as_tensor(lo), as_tensor(hi-lo)
        self.bin_fraction = as_tensor(((hi-lo) / (native_edges[ids+1]-native_edges[ids])).astype(np.float32))

    def sample(self, n):
        mass = self.sampler.sampling_probabilities[self.bin_id] * self.bin_fraction
        totals = torch.zeros_like(self.target).scatter_add_(0, self.group_id, mass)
        prob = mass * (self.target / totals)[self.group_id]
        index = torch.multinomial(prob, n, replacement=True)
        offset = (torch.rand(n, device=self.device) * self.width[index]).long()
        return self.lo[index] + offset

    def initial_slots(self, n):
        return torch.searchsorted(self.ends, self.sample(n), right=True)
