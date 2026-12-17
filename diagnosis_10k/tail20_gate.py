"""One extra validation interval only for sustained progress after takeover ends."""
from pathlib import Path
import json
import hashlib
from skill_dynamic import _teacher, _load
from skill_sampling_replay import BASE

SOURCE = BASE / 'gain20_dual'
OUT = BASE / 'tail20_dual'
STEPS = (18500, 19000, 19500, 20000)


def decision(counts, unassisted):
    if len(counts) != 4 or any(len(row) != 5 for row in counts):
        raise ValueError('Expected the four complete, ordered, five-skill replays')
    totals = [sum(row) for row in counts]
    climbs = [sum(row[3:]) for row in counts]
    delta = (sum(climbs[2:]) - sum(climbs[:2])) / 2
    guards = dict(no_takeover=unassisted, climb_gain=delta >= 5,
                  both_climbs_70pct=min(min(row[3:]) for row in counts[2:]) >= 84,
                  overall_steady=sum(totals[2:]) >= sum(totals[:2]),
                  matches_16500=totals[-1] >= 823)
    return dict(iterations=STEPS, counts=counts, totals=totals, climbs=climbs,
                delta_climb=delta, guards=guards, resume=all(guards.values()))


def rank_events(rank):
    return [json.loads(s) for s in (SOURCE / f'train/rank{rank}.jsonl').read_text().splitlines()]


def verified_sha(k):
    file = SOURCE / f'train/model_{k}.pt'
    marks = [r for r in rank_events(0) if r['tag']=='GAIN20_SAVED' and r['iteration']==k]
    report = json.loads((SOURCE / f'eval/{k}/result.json').read_text())
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    if (file.resolve() != file or len(marks) != 1 or marks[0]['path'] != str(file)
            or marks[0]['sha'] != sha or report['sha'] != sha or report['iteration'] != k):
        raise ValueError(f'Bad checkpoint or evaluation at {k}')
    return sha


def inspect_source():
    if any((SOURCE/file).read_text().strip() != '0' for file in ('train.exit','queue.exit')):
        raise RuntimeError('Parent did not finish normally')
    available = True
    for rank in (0, 1):
        rows = rank_events(rank)
        if (rows[-1]['tag'], rows[-1]['rank'], rows[-1]['iteration']) != ('GAIN20_DONE',rank,20000):
            raise ValueError('Missing rank finish')
        recent = [x for x in rows if x['tag']=='ADAPTIVE_STEP' and x['iteration']>=19500]
        if [x['iteration'] for x in recent] != list(range(19500,20001,50)):
            raise ValueError('Incomplete takeover records')
        available &= all(x['schedule']['tenths']==0 and x['takeover']['assist_prob']==0 for x in recent)
        available &= all(x['takeover']['teacher_steps']==0 for x in recent[1:])
    teacher = _teacher(BASE)
    rows = [_load(SOURCE, k, teacher) for k in STEPS]
    result = decision([row['successes'] for row in rows], bool(available))
    result['parent_sha'] = verified_sha(20000)
    result['digests'] = [row['digest'] for row in rows]
    return result
