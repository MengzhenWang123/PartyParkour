"""Apply the stronger reset rule once to the 15,500 replay, then consume gain20 replays only."""
import json
import math
from pathlib import Path
from statistics import mean

import dyn14_sampling as parent
from skill_dynamic import (BASE, MESH, SKILLS, TEACHER, TOTALS, NTEACH, _digest,
                           _load as load_validated, _teacher, install_sampler)

MAIN = parent.BRANCH
BRANCH = BASE / 'gain20_dual'
START = 15500
GAIN = .20
PARENT_CHECKSUM = 'd6ad5b4bd1582bd875e29876eac5910d91ceca06e8b74efb79357e27443c6d0c'
SOURCE = {
    14500: 'aa3892482573b5d4db75e844e7088700adab8ac569faa81f21759262feaae2d8',
    15000: 'ed0c37eed7e1539293091659be70b494ac8fec0941ec14874e84809bcfd3def8',
    15500: '8a3e64573faf8e06bf0ca6ef7299954d52c42f8cd6cb4d5f6b5e3047ca3f13b1',
}


def next_probs(gaps, current):
    """Use the original bounds and joint slew limit with twice the unsaturated gain."""
    if (len(gaps) != 5 or len(current) != 5 or not all(0 <= g <= 1 for g in gaps)
            or not all(.15-1e-10 <= p <= .25+1e-10 for p in current)
            or not math.isclose(sum(current), 1., abs_tol=1e-10)):
        raise ValueError('Invalid paired gaps or reset probabilities')
    center = mean(gaps)
    offsets = [g-center for g in gaps]
    strength = min(GAIN, .05 / max(1.e-12, *map(abs, offsets)))
    target = tuple(.20 + strength * x for x in offsets)
    largest = max(abs(a-b) for a, b in zip(target, current))
    fraction = min(1., .025 / max(1.e-12, largest))
    moved = tuple(p + fraction * (t-p) for p, t in zip(current, target))
    return target, moved


def _load(root, k, teacher, *, verify_checkpoint=True):
    if root.name != (MAIN.name if k <= START else BRANCH.name):
        raise ValueError(f'Unexpected training branch at {k}')
    row = load_validated(root, k, teacher, verify_checkpoint=verify_checkpoint)
    if k <= START and row['digest'] != SOURCE.get(k):
        raise ValueError(f'Wrong paired evaluation at {k}')
    return row


def _decision(history, previous):
    if len(history) != 3 or len(previous) != 5:
        raise ValueError('Three contiguous validations and five previous probabilities required')
    last = history[-1]['iteration']
    if type(last) is not int or last < START or last % 500:
        raise ValueError('Invalid sampling clock')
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
    state = dict(version=2, gain=GAIN, teacher=TEACHER, mesh=MESH, skills=list(SKILLS),
                 denominators=list(NTEACH), last=last, history=history, previous=list(previous),
                 gaps=gaps, target=list(target), probs=list(probs))
    state['checksum'] = _digest(state)
    return state


def initialize(parent_state, *, base=BASE, verify_checkpoint=True):
    """The 15,500 checkpoint precedes its validation. Verify its 0.10 state before switching."""
    old = parent.restore(parent_state)
    if old['last'] != START - 500 or old['checksum'] != PARENT_CHECKSUM:
        raise ValueError('Expected the 15,000 sampling state from the 15,500 dyn14 checkpoint')
    refs = _teacher(Path(base))
    history = [_load(Path(base) / MAIN.name, k, refs, verify_checkpoint=verify_checkpoint) for k in SOURCE]
    if history[:2] != old['history'][1:]:
        raise ValueError('Parent sampling history and paired validations disagree')
    return _decision(history, old['probs'])


def restore(state):
    """Check a checkpoint or broadcast snapshot without advancing the sampling clock."""
    snapshot = json.loads(json.dumps(state, allow_nan=False))
    expected = _decision(snapshot['history'], snapshot['previous'])
    if _digest(snapshot) != _digest(expected):
        raise ValueError('Inconsistent sampling snapshot')
    return expected


def advance(state, iteration, root=BRANCH, *, base=BASE):
    """Take the next complete batch in order, including when validation ran late."""
    old = restore(state)
    if iteration != old['last'] + 500 or Path(root).resolve() != (Path(base) / BRANCH.name).resolve():
        raise ValueError('Expected the next dynamic-branch validation')
    row = _load(Path(root), iteration, _teacher(Path(base)))
    return _decision(old['history'][1:] + [row], old['probs'])
