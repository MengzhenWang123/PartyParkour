"""Preserve the original gain and the actual three-run lineage of the rolling window."""
import json
from pathlib import Path
from skill_dynamic import (BASE, MESH, SKILLS, TEACHER, TOTALS, NTEACH, _digest,
                           _load as load_validated, _teacher, install_sampler)
from gain20_sampling import GAIN, next_probs

MAIN = BASE / 'tail20_dual'
BRANCH = BASE / 'extend23_dual'
START = 20500
SOURCE = {
    19000: 'a7b342611b7a791271dda045e9d606dff6892a62d090ceb4468fffeefab7a2c9',
    19500: 'ec4354e9c7076f3391561e1a7976b4f70395c83bed0bc01adb350392925b8374',
    20000: '63620802c4e1c81787aaba727bec189f5942afb1f443ceebc2a2ed373b6573fc',
    20500: 'e6ada7732c56a5767161f66d6261d7511fef31448e2e47767f9c41f53d482a51',
}


def run_at(k):
    if k < 19000 or k % 500 or k > 23000:
        raise ValueError(f'Invalid evaluation index {k}')
    if k <= 20000:
        return 'gain20_dual'
    return MAIN.name if k == START else BRANCH.name


def _decision(history, previous):
    if len(history) != 3 or len(previous) != 5:
        raise ValueError('Three contiguous validations and five previous probabilities required')
    last = history[-1]['iteration']
    if type(last) is not int or last < START - 500 or last % 500:
        raise ValueError('Invalid sampling clock')
    for k, row in zip(range(last-1000, last+1, 500), history):
        if (row['iteration'] != k or row['run'] != run_at(k)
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
    state = dict(version=2, gain=GAIN, teacher=TEACHER, mesh=MESH, skills=list(SKILLS),
                 denominators=list(NTEACH), last=last, history=history, previous=list(previous),
                 gaps=gaps, target=list(target), probs=list(probs))
    state['checksum'] = _digest(state)
    return state


def restore(state):
    """Check a checkpoint or broadcast snapshot without advancing the sampling clock."""
    snapshot = json.loads(json.dumps(state, allow_nan=False))
    expected = _decision(snapshot['history'], snapshot['previous'])
    if _digest(snapshot) != _digest(expected):
        raise ValueError('Inconsistent sampling snapshot')
    return expected


def advance(state, iteration, root, *, base=BASE):
    old = restore(state)
    expected = Path(base) / run_at(iteration)
    if (iteration != old['last'] + 500 or iteration < START or Path(root) != expected
            or expected.resolve() != expected):
        raise ValueError('Unexpected sampling source or iteration')
    row = load_validated(expected, iteration, _teacher(Path(base)))
    return _decision(old['history'][1:] + [row], old['probs'])
