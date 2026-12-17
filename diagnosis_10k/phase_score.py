"""Re-score uninterrupted Isaac vision45 rollouts on CPU. Run: python phase_score.py"""
import csv
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

import score_crossing as sc
from pair_summary import SKILLS


V = Path(__file__).resolve().parent / 'vision45'
OUT = V / 'phase_ab'
BRANCHES = ('main', 'A', 'B', 'C', 'D', 'E', 'F', 'G')
PAIRS = (('A','B'), ('A','C'), ('A','D'), ('C','D'), ('A','E'), ('A','F'), ('A','G'))
FIXED = (4000, 5000, 5500)
KEYS = ('strict', 'k4000', 'k5000', 'k5500', 'at_ckpt', 'loose')
FIELDS = ('torso_position', 'gravity_z', 'left_ankle_roll_link', 'right_ankle_roll_link',
          'left_wrist_yaw_link', 'right_wrist_yaw_link')
GROUPS = {**SKILLS, 'all': '五项合计'}


def discover():
    files = {}
    for branch in BRANCHES:
        for path in (OUT / branch).glob('traces_*.npz'):
            match = re.fullmatch(r'traces_(\d+)\.npz', path.name)
            if match:
                files[branch, int(match[1])] = path
    for k, path in ((4000, V / 'eval/traces_4000.npz'), (5000, V / 'paired5/eval/student.npz')):
        if path.is_file():
            # Keep old and fresh replays separate if a checkpoint was rerun for rewards.
            files['archive' if ('main', k) in files else 'main', k] = path
    return sorted(files.items(), key=lambda item: (item[0][1], ('archive', *BRANCHES).index(item[0][0])))


def factor(k):
    return 1 + np.clip((k - 1000) / 9000, 0, 1)


def counterfactual(errors, limits, duration, k, rewards=None, fps=50):
    """errors[0] is initialization. The first action leads to errors[1], rewards[0]."""
    t, n = len(errors)-1, len(duration)
    if (errors.shape != (t+1, n, len(limits)) or np.any(duration < 2*fps)
            or np.any(duration > t)):
        raise ValueError('Invalid durations or trajectory shape')
    valid = np.arange(t)[:, None] < duration
    if not np.isfinite(errors[1:][valid]).all():
        raise ValueError('Non-finite tracking errors on a valid frame')
    prefix = None
    if rewards is not None:
        if rewards.shape != (t, n) or not np.isfinite(rewards[valid]).all():
            raise ValueError('Expected one finite reward for each valid action')
        prefix = np.where(valid, rewards, 0).cumsum(0, dtype=np.float64)
    runs = {}
    for label, scale in zip(KEYS, (1., *(factor(i) for i in FIXED), factor(k), 2.)):
        outside = (errors[1:] > np.asarray(limits, np.float32) * scale).any(2) & valid
        failure = np.where(outside.any(0), outside.argmax(0) + 1, 0)
        steps = np.where(failure == 0, duration, failure)
        total = None if prefix is None else prefix[steps-1, np.arange(n)]
        runs[label] = (failure, steps, total)
    return runs, None if prefix is None else prefix[2*fps - 1]


def teacher_support(meta):
    # The support audit can be local-only. A missing audit never changes the task score.
    path = V / 'paired5/support_eval_teacher.csv'
    if not path.is_file():
        return {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(meta['layouts']):
        raise ValueError('Teacher audit does not cover the 888 held-out layouts')
    support = {}
    for i, (row, scene) in enumerate(zip(rows, meta['layouts'])):
        if (row['split'] != 'eval' or row['role'] != 'teacher'
                or any(str(scene[key]) != row[key] for key in ('slot','group','clip','variant'))
                or int(row['duration']) != scene['end_exclusive'] - scene['start'] - 2):
            raise ValueError(f'Teacher audit mismatch at slot {i}')
        if row['group'] == 'low-climb-76' and row['geometry_status'] == 'passed':
            t = int(row['first_support'])
            if not 0 < t <= int(row['duration']) - 60:
                raise ValueError(f'Teacher support outside the clip at slot {i}')
            support[i] = t
    return support


def evaluate(path, branch, k, meta, meshes, support=None):
    rows = meta['layouts']
    with np.load(path, allow_pickle=False) as data:
        dt, sha = float(data['dt'].item()), str(data['sha'].item())
        duration, limits = data['duration'], data['limits']
        if ('mesh' in data and str(data['mesh'].item()) != meta['collision_sha256']
                or 'slots' in data and not np.array_equal(data['slots'], np.arange(len(rows)))
                or tuple(data['fields']) != FIELDS or not np.allclose(limits, [.5,.8,.5,.5,.5,.5])
                or not np.isclose(dt * meta['fps'], 1)
                or not np.array_equal(duration, [r['end_exclusive']-r['start']-2 for r in rows])):
            raise ValueError(f'Incompatible layout, timestep, order, limits or durations: {path}')
        runs, early = counterfactual(data['errors'], limits, duration, k,
                                     data['rewards'] if 'rewards' in data else None, meta['fps'])
        for key in ('strict', 'at_ckpt', 'loose'):
            if key in data and not np.array_equal(data[key], runs[key][0]):
                raise ValueError(f'{path}: stored {key} and recomputed first failures differ')
        root, ref, ankles = (data[name] for name in ('root', 'ref', 'ankles'))
    result = []
    fingerprint = hashlib.sha256()
    for i, row in enumerate(rows):
        end = int(duration[i])+1
        torso, target, feet = (a[:end, i].astype(float) for a in (root, ref, ankles))
        if (not all(np.isfinite(x).all() for x in (torso, target, feet))
                or not np.allclose(np.linalg.norm(torso[:, 3:7], axis=1), 1., atol=.001)):
            raise ValueError(f'{path}: invalid pose in slot {i}')
        fingerprint.update(target.astype('<f4').tobytes())
        central = lift_09 = lift_max = forward_max = None
        if row['group'] == 'locomotion':
            upright = 1 - 2*(torso[:, 4]**2 + torso[:, 5]**2)
            fall = sc.first(sc.run_starts((torso[:, 2] < .35) | (upright < 0), round(.2/dt)))
            status = 'no_collapse' if fall is None else 'collapse'
            stable = None
        else:
            crossing = sc.score(torso, feet, target, meshes[i], dt)
            status, fall = crossing['status'], crossing['fall']
            stable = crossing['stable']
            central = crossing['top']
            if support and i in support:
                # 50 Hz. Same teacher clock for every student; do not realign to student contact.
                h = support[i]
                delta = (torso[h:h+61, :3] - torso[h, :3]) * 100
                axis = sc.platform(target, meshes[i], dt)[2]
                lift_09, lift_max = delta[45, 2], delta[:, 2].max()
                forward_max = (delta[:, :2] @ axis).max()
        case = dict(branch=branch, iteration=k, sha=sha, source=path.relative_to(V).as_posix(),
                    slot=i, clip=row['clip'], variant=row['variant'], skill=row['group'],
                    duration=int(duration[i]), status=status, task_ok=int(status in ('passed','no_collapse')),
                    no_collapse=int(fall is None), first_fall=fall, stable=stable,
                    reward_2s=None if early is None else early[i], central_frame=central,
                    teacher_support_frame=(support or {}).get(i), lift_09_cm=lift_09,
                    lift_max_12_cm=lift_max, forward_max_12_cm=forward_max)
        for key, (failure, steps, total) in runs.items():
            case[key+'_fail'] = int(failure[i])
            case[key+'_steps'] = int(steps[i])
            case[key+'_return'] = None if total is None else total[i]
        result.append(case)
    return result, fingerprint.hexdigest()


def mean(rows, key):
    return None if rows[0][key] is None else float(np.mean([r[key] for r in rows]))


def summarize(rows):
    first = rows[0]
    for skill in GROUPS:
        subset = rows if skill == 'all' else [r for r in rows if r['skill'] == skill]
        item = dict(branch=first['branch'], iteration=first['iteration'], sha=first['sha'],
                    skill=skill, n=len(subset), task_ok=sum(r['task_ok'] for r in subset),
                    no_collapse=sum(r['no_collapse'] for r in subset), reward_2s=mean(subset, 'reward_2s'),
                    at_ckpt_factor=factor(first['iteration']))
        for key in KEYS:
            item[key+'_ok'] = sum(r[key+'_fail'] == 0 for r in subset)
            steps = item[key+'_steps'] = mean(subset, key+'_steps')
            total = item[key+'_return'] = mean(subset, key+'_return')
            item[key+'_per_step'] = None if total is None else total / steps
        yield item


def name(key):
    branch, k = key
    return f'{dict(main="主线", archive="旧回放").get(branch, branch)} {k:,}'


def paired(models):
    pairs = []
    for branch in BRANCHES:
        keys = [key for key in models if key[0] == branch]
        pairs.extend(zip(keys, keys[1:]))
    for k in sorted({k for _, k in models}):
        pairs.extend(((a, k), (b, k)) for a, b in PAIRS if (a, k) in models and (b, k) in models)
    for a, b in pairs:
        for skill in GROUPS:
            matched = [(i['task_ok'], j['task_ok']) for i, j in zip(models[a], models[b])
                       if skill == 'all' or i['skill'] == skill]
            yield (f'{name(a)} → {name(b)}', GROUPS[skill], matched.count((1, 1)), matched.count((1, 0)),
                   matched.count((0, 1)), matched.count((0, 0)), matched.count((0, 1))-matched.count((1, 0)))


def table(lines, headings, rows):
    lines.extend(['| '+' | '.join(headings)+' |', '|'+'---|'*len(headings)])
    for row in rows:
        lines.append('| '+' | '.join(map(str, row))+' |')
    lines.append('')


def render(models, stats):
    lines = ['# 视觉学生：固定门槛和实际完成对照', '',
             'Isaac 留出地形，296 条原动作各配 3 套新布局（偏航范围 ±45°），共 888 个组合。各次回放使用相同的参考轨迹。一个动作有多个布局，888 个组合不等于 888 个独立动作。', '',
             '[汇总表](phase_summary.csv) · [逐场景明细](phase_cases.csv)', '',
             '## 动作有没有完成', '',
             '步行看整段未倒；台阶与攀爬看身体通过平台中段、双脚越过远沿、至少一脚落地并站稳 0.4 秒。越障后不要求跟踪到片段末尾。按原有本地诊断计分，不代表论文官方测试。', '']
    def ratio(r):
        return f"{r['task_ok']}/{r['n']}（{r['task_ok']/r['n']:.1%}）"
    table(lines, ['模型', *GROUPS.values()], ([name(key), *(ratio(r) for r in group)] for key, group in stats.items()))
    lines += ['## 低速攀爬：起撑到落地', '',
              '通过中段和站稳都按全体低速场景统计。位移只取统一教师站稳的同一批场景，按教师第一次手撑对齐。单位为厘米，先逐条计算，再取中位数。学生的触箱时间可能不同；缺少教师接触记录时用横线表示。', '']
    def low_climbs():
        for key, cases in models.items():
            low = [r for r in cases if r['skill'] == 'low-climb-76']
            matched = [r for r in low if r['teacher_support_frame'] is not None]
            middle = sum(r['central_frame'] is not None for r in low)
            stable = sum(r['task_ok'] for r in low)
            med = [f'{np.median([r[field] for r in matched]):.2f}' if matched else '—'
                   for field in ('lift_09_cm', 'lift_max_12_cm', 'forward_max_12_cm')]
            yield name(key), f'{middle}/{len(low)}', f'{stable}/{len(low)}', len(matched), *med
    table(lines, ['模型','通过中段','落地站稳','位移样本数','0.9 秒抬升','1.2 秒最大抬升','1.2 秒最大前移'], low_climbs())
    def early_stops():
        for key, cases in models.items():
            for skill in [*list(SKILLS)[1:], 'obstacles']:
                done = [x for x in cases if x['stable'] is not None and (skill == 'obstacles' or x['skill'] == skill)]
                def before(x, t):
                    return 0 < x[t+'_fail'] < x['stable']
                stops = [sum(before(x, t) for x in done) for t in ('strict', 'k4000', 'at_ckpt', 'loose')]
                yield (name(key), GROUPS.get(skill, '越障合计'), len(done), *stops, stops[0] - stops[2])
    lines.extend(['## 提前结束会漏掉多少次成功', '',
        '只在回放中最终越障并站稳的样本里数：若第一次超限严格早于站稳的那一步，该口径会提前截断成功过程。最后一列为严格超限、但按该模型训练门槛能保留至站稳的次数。没有实际成功的项目不能据此推断放宽后能否学会。', ''])
    table(lines, ['模型', '技能', '实际成功', '严格提前停', '固定 4,000 提前停', '当时提前停', '最宽提前停', '当时相对严格保留'], early_stops())
    changes = list(paired(models))
    if changes:
        lines.extend(['同一个动作、同一套布局逐一配对。净变化等于由失败转成功的数量，减去由成功转失败的数量。少量变化可能受仿真波动影响。', ''])
        table(lines, ['配对', '技能', '均成功', '成功转失败', '失败转成功', '均失败', '净变化'], changes)
    lines += ['## 放宽门槛能多算多少次完成', '',
              '严格门槛：躯干和腕踝的位置误差各不超过 0.5 米，重力投影 Z 分量之差不超过 0.8。按 PHP 配置，每次更新对应 24 个控制步，三类门槛从第 1,000 次至第 10,000 次线性放大到 2 倍。第 4,000、5,000、5,500 次的位置门槛分别约为 0.667、0.722、0.750 米。', '',
              '这里按检查点编号换算课程进度。整段跟踪完成要求所有控制步均未超限，和实际越障分开统计。各列在同一次不停机回放上重算，换门槛不会改变这条轨迹本身。', '']
    if ('main', 4000) in stats and ('main', 5000) in stats:
        a, b = (stats['main', k][-1] for k in (4000, 5000))
        lines += [f"主线 4,000 → 5,000：都用第 4,000 次门槛，整段完成由 {a['k4000_ok']} 变为 {b['k4000_ok']}；仅将第 5,000 次的同一批轨迹改用当时门槛，完成数变为 {b['k5000_ok']}（增加 {b['k5000_ok']-b['k4000_ok']}）。这一步平均多计 {b['k5000_steps']-b['k4000_steps']:.2f} 个控制步。", '']
    flat = [(name(key), r) for key, group in stats.items() for r in group]
    cols = ['严格', '固定 4,000', '固定 5,000', '固定 5,500', '各自当时', '最终宽松']
    table(lines, ['模型','技能','总数',*cols],
          ([label, GROUPS[r['skill']], r['n'], *(r[t+'_ok'] for t in KEYS)] for label, r in flat))
    lines += ['## 同一轨迹换门槛后，步数和回报怎么变', '',
              '每格是 **平均控制步数 / 平均累计回报**。从第一步累加到首次超限，包含超限当步；未超限就累加到片段末尾。每条轨迹权重相同。前 2 秒固定累加 100 步，即使中途超限也计满，便于排除时长变化。', '',
              '回报是回放记录的逐步原始奖励之和，不打折。缺少逐步奖励时显示“缺失”，不会补零。训练会随机选起点并在超限后重置，因此此处的回放回报不能直接替代训练日志，也不能判断训练曲线中门槛贡献的精确比例。', '']
    def num(v):
        return '缺失' if v is None else f'{v:.4f}'
    def cell(r, t):
        return f"{r[t+'_steps']:.1f} / {num(r[t+'_return'])}"
    table(lines, ['模型','技能',*cols,'前 2 秒回报'],
          ([label, GROUPS[r['skill']], *(cell(r,t) for t in KEYS), num(r['reward_2s'])] for label, r in flat))
    lines += ['## 回放来源', '',
              '逐场景表中 `*_fail` 为首次超限的控制步，0 表示整段均未超限。`*_steps` 为计入的步数，`*_return` 为相应累计回报。汇总表 `*_per_step` 等于总回报除以总步数。', '']
    table(lines, ['模型', '相对 vision45 的文件路径', '权重摘要', '逐步奖励'],
          ([name(key), rows[0]['source'], rows[0]['sha'][:12], '有' if rows[0]['reward_2s'] is not None else '缺失']
           for key, rows in models.items()))
    return '\n'.join(lines)


def write_csv(path, rows):
    temp = path.with_suffix(f'.csv.{os.getpid()}.part')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    meta = json.loads((V/'eval/cache/layouts.json').read_text(encoding='utf8'))
    rows = meta['layouts']
    if ((meta['split'], meta['seed'], meta['variants'], meta['fps'], meta['yaw_limit_deg']) != ('eval', 2026121202, 3, 50, 45)
            or len(rows) != 888 or any((r['slot'], r['variant'], r['clip']) != (i, *divmod(i, 296))
                                      or r['group'] not in SKILLS for i, r in enumerate(rows))):
        raise ValueError('Expected the vision45 held-out 888-slot evaluation set')
    meshes = sc.load_mesh(meta)
    support = teacher_support(meta)
    models, stats = {}, {}
    reference = None
    for key, path in discover():
        cases, signature = evaluate(path, *key, meta, meshes, support)
        if reference is not None and signature != reference:
            raise ValueError(f'Reference positions do not match across replays: {path}')
        reference = signature
        models[key] = cases
        stats[key] = list(summarize(cases))
        print(*key, 'task successes', [r['task_ok'] for r in stats[key]], 'rewards', cases[0]['reward_2s'] is not None, flush=True)
    if not models:
        raise FileNotFoundError('No completed student traces found')
    text = render(models, stats)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'phase_summary.csv', [r for group in stats.values() for r in group])
    write_csv(OUT/'phase_cases.csv', [r for group in models.values() for r in group])
    temp = OUT/f'phase_score.md.{os.getpid()}.part'
    temp.write_text(text, encoding='utf8')
    temp.replace(OUT/'phase_score.md')
    return stats


if __name__ == '__main__':
    main()
