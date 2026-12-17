"""Start the five-skill EMA-free sampling rule using only the 13k..14k mainline validations."""
import json
from pathlib import Path

from skill_dynamic import (BASE, MESH, SKILLS, TEACHER, TOTALS, UNIFORM, NTEACH, _digest,
                           _load as load_validated, _teacher, install_sampler, next_probs)

MAIN = BASE / 'main20_dual'
BRANCH = BASE / 'dyn14_dual'
START = 14000
SOURCE = {
    13000: '8ee47e796c7ea10156c615935752b5eb066821707ac63d47db6410804b8ca854',
    13500: '30f570bbad198186c37321bbd4311c9736417f00782f52b4faea9a4d44feee5a',
    14000: '2cee5e514cc5720b214e1a5164289a4b5a4c44d9a7e969f9c1c8f7e8dc2aef19',
}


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
    """Take the next complete batch in order, including when validation ran late."""
    old = restore(state)
    if iteration != old['last'] + 500 or Path(root).resolve() != (Path(base) / BRANCH.name).resolve():
        raise ValueError('Expected the next dynamic-branch validation')
    row = _load(Path(root), iteration, _teacher(Path(base)))
    return _decision(old['history'][1:] + [row], old['probs'])
