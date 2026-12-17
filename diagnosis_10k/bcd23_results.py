"""Build a same-layout student comparison. No simulator, GPU or checkpoint deserialization."""
import argparse
import hashlib
import math
import os
import tempfile
from pathlib import Path

from skill_sampling_replay import BASE, NAMES, SKILLS, TOTALS, validated_student, validated_teacher

STEP = 23000
RUNS = {'A': 'extend23_dual', 'B': 'bcd23_B', 'C': 'bcd23_C', 'D': 'bcd23_D'}
LOW_REF = dict(support50=93, advance20=94, over_top=117, mid=114, passed=110)
WEIGHTS = dict(support50=.15, advance20=.20, over_top=.20, mid=.20, passed=.25)


def read_result(root, teacher, step=STEP, *, preview=False):
    """Only the explicit historical preview can omit a checkpoint. Pending reports return None."""
    root = Path(root)
    folder = root / 'eval' / str(step)
    if not all((folder / name).is_file() for name in ('result.json', 'cases.json')):
        return None
    cases, report = validated_student(folder, step, teacher)
    if preview:
        if step != 22500 or root.name != RUNS['A']:
            raise ValueError('仅允许试算主线第 22,500 次报告')
    else:
        checkpoint = root / 'train' / f'model_{step}.pt'
        digest = hashlib.sha256()
        with checkpoint.open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != report['sha']:
            raise ValueError(f'{root.name} 的权重与评估报告 SHA-256 不一致')
    low = [c for c in cases if c['group'] == SKILLS[3]]
    if (len(low) != TOTALS[3] or sum(c['advance20'] is not None for c in low) != 110
            or any(c[k] not in (0, 1) for c in low for k in WEIGHTS
                   if k != 'advance20' or c[k] is not None)):
        raise ValueError(f'{root.name} 的低攀阶段记录不完整')
    counts = {k: sum(c[k] or 0 for c in low) for k in WEIGHTS}
    score = sum(w * min(1., counts[k] / LOW_REF[k]) for k, w in WEIGHTS.items())
    if (report['teacher'] != LOW_REF or report['weights'] != WEIGHTS or report['low'] != counts
            or not math.isclose(score, report['score'], rel_tol=0, abs_tol=1e-10)):
        raise ValueError(f'{root.name} 的低攀过程分与明细不符')
    return [c['passed'] for c in cases], report


def table(lines, title, headers, rows):
    lines.extend([f'## {title}', '', '| ' + ' | '.join(headers) + ' |', '|---' + '|---:' * (len(headers)-1) + '|'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def render(teacher, pools, results, *, preview=False):
    """All comparisons use identical ordered clip / variant pairs, including teacher failures."""
    groups = [[j for j, row in enumerate(teacher) if row['group'] == name] for name in SKILLS]
    walk = [[j for j in groups[0] if (int(teacher[j]['pieces']) > 0) == obstacle] for obstacle in (False, True)]
    if tuple(map(len, groups)) != TOTALS or list(map(len, walk)) != [150, 150]:
        raise ValueError('任务或步行场景数量有变')
    all_ids = list(range(len(teacher)))
    sections = groups + [all_ids] + walk
    headers = ['模型', *NAMES, '合计', '空地步行', '有障碍步行']
    taught = {j for pool in pools for j in pool}
    teacher_pass = [int(j in taught) for j in all_ids]
    if preview:
        lines = ['# 第 22,500 次主线报告试算', '', '仅复核历史报告，未校验模型文件。', '']
    else:
        waiting = '、'.join(k for k in RUNS if k not in results) or '无'
        lines = ['# PHP 视觉学生第 23,000 次同场对照', '', f'待评估或报告尚未写完的组别为 {waiting}。', '',
                 'A 为连续训练主线。B、C、D 从第 22,500 次重启，分别加强低攀起撑前、高攀助跑阶段、有障碍步行的重置采样。', '',
                 '四组均在第 22,681 次采纳第 22,500 次的验证成绩。B、C、D 在重启时会重建仿真状态。'
                 '比较时应考虑仿真重启和随机波动，单次结果不足以把差距全部归因于采样。', '']
    lines.extend(['296 段动作各 3 个布局，偏航范围 ±45°，种子 2026121202，学生自主执行。步行按未持续跌倒计，越障须过中段、双脚越过远沿并落稳 0.4 秒。'
                  '空地与有障碍步行按场景中的箱体数量拆分，已包含在步行和总计中。该验证集参与调度。', ''])

    def rate(passed, ids):
        n = sum(passed[j] for j in ids)
        return f'{n}/{len(ids)}（{n/len(ids):.2%}）'

    passes = {'教师 19,000': teacher_pass, **{key: passed for key, (passed, _) in results.items()}}
    table(lines, '自主通过场数和通过率', headers,
          ([key, *(rate(passed, ids) for ids in sections)] for key, passed in passes.items()))
    if not results:
        return '\n'.join(lines)
    table(lines, '低速攀爬的过程指标', ['模型', '双手持续支撑 /120', '抬升且前移 20 cm /110', '骨盆上箱 /120', '过中段 /120', '通过 /120', '过程分'],
          [['教师 19,000', *LOW_REF.values(), '1.0000']] +
          [[key, *(r['low'][k] for k in WEIGHTS), f"{r['score']:.4f}"] for key, (_, r) in results.items()])
    table(lines, '教师通过、学生失败的场数', headers,
          ([key, *(sum(teacher_pass[j] and not passed[j] for j in ids) for ids in sections)]
           for key, (passed, _) in results.items()))
    if not preview and 'A' in results and len(results) > 1:
        baseline = results['A'][0]

        def flip(passed, ids):
            gained = sum(passed[j] > baseline[j] for j in ids)
            lost = sum(passed[j] < baseline[j] for j in ids)
            return f'+{gained} / −{lost}'

        table(lines, '相对 A 组由失败转为通过（+）和由通过转为失败（−）的场数', headers,
              ([key, *(flip(passed, ids) for ids in sections)] for key, (passed, _) in results.items() if key != 'A'))
    elif not preview:
        lines.extend(['待主线与至少一个分支均有有效结果后，再按场次比较变化。', ''])
    lines.extend(['## 模型 SHA-256', ''])
    lines.extend(f"- {key} 组 `{report['sha']}`" for key, (_, report) in results.items())
    return '\n'.join(lines) + '\n'


def write_summary(base, dest):
    """Verify all complete 23k reports, atomically replace the Markdown file, return ready arm names."""
    base, dest = Path(base), Path(dest)
    teacher, pools = validated_teacher(base)
    results = {}
    for key, name in RUNS.items():
        result = read_result(base / name, teacher)
        if result is not None:
            results[key] = result
    text = render(teacher, pools, results)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=dest.parent, prefix=f'.{dest.name}.', delete=False)
    try:
        with tmp:
            tmp.write(text)
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return tuple(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dest', type=Path, help='第 23,000 次报告的 Markdown 输出路径')
    mode.add_argument('--preview-22500', action='store_true', help='仅在终端试算第 22,500 次历史报告，无需权重')
    args = parser.parse_args()
    if args.preview_22500:
        teacher, pools = validated_teacher(args.base)
        data = read_result(args.base / RUNS['A'], teacher, 22500, preview=True)
        if data is None:
            parser.error('缺少第 22,500 次历史报告')
        print(render(teacher, pools, {'A': data}, preview=True))
    else:
        print('已校验组别', write_summary(args.base, args.dest))


if __name__ == '__main__':
    main()
