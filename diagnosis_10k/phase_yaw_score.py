"""Score the paired A/G replays at +/-20 (primary) and +/-45 degrees on CPU."""
import hashlib
import json
import os
from statistics import median
from unittest.mock import patch

import numpy as np

import phase_score as ps


STEPS = (5750, 6000)
LOW = 'low-climb-76'
BASE = ps.V / 'eval'
NARROW = ps.V / 'eval20'
DIGEST = '43045b7e1b9ac6e7550ed358f7bfabe98589f8868a20cdc8423f0fca3308d209'


def terrain(root, angle, base=None):
    meta = json.loads((root / 'cache/layouts.json').read_text(encoding='utf-8'))
    rows = meta['layouts']
    digest = meta['collision_sha256']
    if ((meta['split'], meta['seed'], meta['variants'], meta['fps'], meta['yaw_limit_deg'])
            != ('eval', 2026121202, 3, 50, angle) or len(rows) != 888
            or (digest == DIGEST) != (angle == 45)):
        raise ValueError(f'Unexpected evaluation set: {root}')
    obj = root / 'cache/collision.obj'
    if obj.exists() and hashlib.sha256(obj.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Collision digest mismatch: {root}')
    for i, row in enumerate(rows):
        if (row['slot'], row['variant'], row['clip']) != (i, *divmod(i, 296)):
            raise ValueError(f'Unexpected slot order: {i}')
        if base is not None:
            orig = base['layouts'][i]
            yaw = np.array(orig['yaw_degrees']) * (20 / 45)
            if (dict(row, yaw_degrees=orig['yaw_degrees']) != orig
                    or len(row['yaw_degrees']) != len(yaw)
                    or not np.allclose(row['yaw_degrees'], yaw, rtol=0, atol=1e-10)):
                raise ValueError(f'Unpaired yaw variant: {i}')
    # score_crossing defaults to the original 45-degree depth mesh.
    with patch.object(ps.sc, 'ROOT', root):
        meshes = ps.sc.load_mesh(meta)
    return meta, meshes


def label(key):
    arm, k, angle = key
    return f'{arm} {k:,} ±{angle}°'


def collect():
    domains = {45: terrain(BASE, 45)}
    support = ps.teacher_support(domains[45][0])
    weights, models, missing = {}, {}, []
    reference = None
    for angle in (20, 45):
        for k in STEPS:
            for arm in ('A', 'G'):
                key = (arm, k, angle)
                folder = ps.OUT / arm
                path = (folder / f'eval20_{k}' if angle == 20 else folder) / f'traces_{k}.npz'
                if not path.is_file():
                    missing.append(label(key))
                    continue
                if angle not in domains:
                    domains[20] = terrain(NARROW, 20, domains[45][0])
                meta, meshes = domains[angle]
                with np.load(path, allow_pickle=False) as data:
                    if data['seed'].item() != meta['seed'] or data['mesh'].item() != meta['collision_sha256']:
                        raise ValueError(f'Wrong terrain: {path}')
                    sha = str(data['sha'].item())
                    if weights.setdefault((arm, k), sha) != sha:
                        raise ValueError(f'Weights differ between yaw ranges: {path}')
                cases, signature = ps.evaluate(path, arm, k, meta, meshes, support)
                if reference is not None and signature != reference:
                    raise ValueError(f'Unmatched motion reference: {path}')
                reference = signature
                for case, row in zip(cases, meta['layouts']):
                    case.update(eval_yaw=angle, max_abs_yaw=max(map(abs, row['yaw_degrees']), default=None),
                                mesh=meta['collision_sha256'])
                models[key] = cases
    return models, missing


def summarize(models):
    for (_, _, angle), cases in models.items():
        for r in ps.summarize(cases):
            subset = cases if r['skill'] == 'all' else [c for c in cases if c['skill'] == r['skill']]
            r['eval_yaw'] = angle
            r['central'] = None if r['skill'] in ('locomotion', 'all') else sum(
                c['central_frame'] is not None for c in subset)
            anchors = [c for c in subset if c['teacher_support_frame'] is not None] if r['skill'] == LOW else []
            r['anchor_n'] = len(anchors)
            for metric in ('lift_09_cm', 'lift_max_12_cm', 'forward_max_12_cm'):
                r[metric] = median(c[metric] for c in anchors) if anchors else None
            yield r


def pairs(models):
    for k in STEPS:
        contrasts = [((arm, k, 20), (arm, k, 45)) for arm in ('A', 'G')]
        for left, right in [(('A', k, a), ('G', k, a)) for a in (20, 45)] + contrasts:
            if left not in models or right not in models:
                continue
            for skill in ps.GROUPS:
                group = [(x['task_ok'], y['task_ok']) for x, y in zip(models[left], models[right])
                         if skill == 'all' or x['skill'] == skill]
                gains, losses = group.count((0, 1)), group.count((1, 0))
                yield dict(left=label(left), right=label(right), skill=skill, n=len(group),
                           both=group.count((1, 1)), gain=gains, loss=losses, neither=group.count((0, 0)),
                           delta_pp=100*(gains-losses)/len(group))


def report(stats, contrasts, missing):
    def name(r):
        return label((r['branch'], r['iteration'], r['eval_yaw']))

    def cm(v):
        return f'{v:.1f}' if v is not None else '缺测'

    lines = ['# 视觉学生：±20° 主测与 ±45° 复测', '',
             'A 续训角度 ±45°，G 续训角度 ±20°。先在同一套 ±20° 留出地形比较 A 与 G，再看两者在 ±45° 的差异。仅拿 G 的 ±20° 与 A 的 ±45° 比会混入考题难度。', '',
             '每套 296 段动作各配 3 个布局。留出种子 2026121202 与训练种子 2026121201 不同；两套评估按相同动作与布局编号配对，仅缩放箱体偏航扰动。动作本身并非未见动作。', '']
    if missing:
        lines += ['缺少回放（不计为失败）：' + '、'.join(missing) + '。', '']
    lines += ['## 低速攀爬', '',
              '中段、落稳和整段未倒均按全部场景统计。抬升和前移取同一场景 ±45° 教师成功时首次支撑起 1.2 秒内骨盆最大位移的中位数，单位厘米。这个固定计时点不代表 ±20° 实际触箱时刻。', '']
    ps.table(lines, ['模型与考题', '场景数', '到中段', '越过并落稳', '整段未倒', '计时样本', '抬升', '前移'],
             ([name(r), r['n'], r['central'], r['task_ok'], r['no_collapse'], r['anchor_n'],
               cm(r['lift_max_12_cm']), cm(r['forward_max_12_cm'])] for r in stats if r['skill'] == LOW))
    lines += ['## 配对变化', '', '转好指前者失败、后者成功，转差反之。净变化用后者成功率减前者成功率。', '']
    if contrasts:
        ps.table(lines, ['比较', '技能', '场景数', '均成功', '转好', '转差', '均失败', '净变化（百分点）'],
                 ([f"{r['left']} → {r['right']}", ps.GROUPS[r['skill']], r['n'], r['both'], r['gain'],
                   r['loss'], r['neither'], f"{r['delta_pp']:+.2f}"] for r in contrasts))
    else:
        lines += ['暂无可配对回放。', '']
    lines += ['## 五项表现', '', '步行看整段未倒，其他任务看穿过平台中段、越过远沿并落稳。严格和宽松跟踪另算，均采用整段未超门槛的次数。', '']
    ps.table(lines, ['模型与考题', '技能', '成功 / 场景数', '成功率', '整段未倒', '严格跟踪', '宽松跟踪'],
             ([name(r), ps.GROUPS[r['skill']], f"{r['task_ok']}/{r['n']}", f"{r['task_ok']/r['n']:.1%}",
               r['no_collapse'], r['strict_ok'], r['loose_ok']] for r in stats))
    return '\n'.join(lines)


def main():
    models, missing = collect()
    stats, contrasts = list(summarize(models)), list(pairs(models))
    if models:
        ps.write_csv(ps.OUT / 'yaw_cases.csv', [c for group in models.values() for c in group])
        ps.write_csv(ps.OUT / 'yaw_summary.csv', stats)
    if contrasts:
        ps.write_csv(ps.OUT / 'yaw_pairs.csv', contrasts)
    tmp = ps.OUT / f'yaw_score.md.{os.getpid()}.part'
    tmp.write_text(report(stats, contrasts, missing), encoding='utf-8')
    tmp.replace(ps.OUT / 'yaw_score.md')
    print('YAW_SCORE_DONE', len(models), 'of 8 replays;', len(contrasts), 'paired summaries', flush=True)


if __name__ == '__main__':
    main()
