"""Summarize the same held-out low-climb slots by maximum block yaw."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

V = Path(__file__).resolve().parent / 'vision45'
OUT = V / 'phase_ab'


def main():
    meta = json.loads((V/'eval/cache/layouts.json').read_text(encoding='utf-8'))
    assert meta['split'] == 'eval' and meta['yaw_limit_deg'] == 45
    groups = defaultdict(list)
    with (OUT/'phase_cases.csv').open(encoding='utf-8-sig') as inp:
        for r in csv.DictReader(inp):
            if r['branch'] not in ('A','F','G','main') or r['skill'] != 'low-climb-76':
                continue
            layout = meta['layouts'][int(r['slot'])]
            assert layout['clip'] == int(r['clip']) and layout['group'] == r['skill']
            yaw = max(map(abs,layout['yaw_degrees']))
            assert yaw <= 45.00001
            for key in ('all', 'max_le_20' if yaw <= 20 else 'max_gt_20'):
                groups[r['branch'], int(r['iteration']), key].append(r)
    rows = []
    for (branch,k,key), g in sorted(groups.items()):
        n = len(g)
        assert n == len({r['slot'] for r in g}) == {'all':120,'max_le_20':12,'max_gt_20':108}[key]
        row = dict(branch=branch, iteration=k, angle_subset=key, trials=n,
                   passed=sum(int(r['task_ok']) for r in g),
                   central=sum(bool(r['central_frame']) for r in g),
                   no_collapse=sum(int(r['no_collapse']) for r in g))
        for metric in ('lift_max_12_cm','forward_max_12_cm'):
            xs = [float(r[metric]) for r in g if r[metric]]
            row[metric] = round(median(xs), 3) if xs else ''
        rows.append(row)
    assert rows
    tmp = OUT / 'low_climb_yaw.csv.part'
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f,fieldnames=rows[0]); wr.writeheader(); wr.writerows(rows)
    tmp.replace(OUT / 'low_climb_yaw.csv')
    print('ANGLE_SCORE_DONE',len(rows))


if __name__ == '__main__':
    main()
