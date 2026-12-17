"""Isaac replay and paired report: bash isaac.sh diagnosis_10k/skill_dynamic_eval.py 11500
CPU-only report: bash isaac.sh diagnosis_10k/skill_dynamic_eval.py --compare 12000
Only --compare returns 75 when the same-step main evaluation is not ready yet.
"""
import json
import os
import sys
import traceback
from unittest.mock import patch

import adaptive_eval as ev
import low25_eval as paired
from pair_summary import SKILLS


OUT = paired.BASE / 'skill_dynamic_dual'
STEPS = (11500, 12000)


def check_paths(step):
    if step not in STEPS or OUT.resolve() != OUT:
        raise ValueError('Unexpected dynamic branch or checkpoint')
    with patch.multiple(paired, BRANCH=OUT, STEP=step):
        paired.check_paths()
    for root in (paired.MAIN, paired.BRANCH, OUT):
        for path in (root / 'train' / f'model_{step}.pt', root / 'eval' / str(step) / 'result.json',
                     root / 'eval' / str(step) / 'cases.json'):
            if path.resolve() != path:
                raise ValueError(f'Unexpected checkpoint or replay path: {path}')


def section(label, control, dynamic):
    # read_run verified every slot against the exact same layout metadata and support anchors.
    pairs = list(zip(control, dynamic, strict=True))
    low = [(x, y) for x, y in pairs if x['group'] == ev.SKILLS[3]]
    header = [f'| 指标 | {label} | 动态采样 | 新增达标 | 由达标变未达标 | 净增场次 | 差值（百分点） |',
              '|---|---:|---:|---:|---:|---:|---:|']
    lines = [f'## 与{label}对比', '', *header]
    for group in ev.SKILLS:
        lines.append(paired.paired_row(SKILLS[group], [(x, y) for x, y in pairs if x['group'] == group]))
    lines += [paired.paired_row('五项合计', pairs), '', '### 低速攀爬过程及分布局表现', '', *header]
    for key, name in paired.METRICS.items():
        lines.append(paired.paired_row(name, low, key))
    for v in range(3):
        group = [(x, y) for x, y in low if x['variant'] == v]
        for key in ('support50', 'mid', 'passed'):
            lines.append(paired.paired_row(f'布局 {v} · {paired.METRICS[key]}', group, key))
    return [*lines, '']


def publish(report, main_text, extra):
    # Allow a later --compare to add the fixed 25% arm only to an identical main comparison.
    content = (main_text + extra).encode('utf8')
    tmp = report.with_name(f'.{report.name}.{os.getpid()}.part')
    with tmp.open('xb') as stream:
        stream.write(content)
    try:
        try:
            os.link(tmp, report)
        except FileExistsError:
            current = report.read_bytes()
            if current == content:
                return
            if not extra or current != main_text.encode('utf8'):
                raise ValueError(f'Conflicting report at {report}')
            os.replace(tmp, report)
    finally:
        tmp.unlink(missing_ok=True)


def compare(step):
    check_paths(step)
    meta = json.loads((paired.BASE / 'eval/cache/layouts.json').read_text(encoding='utf8'))
    layouts, _, anchors = ev.validation_data(meta)
    with patch.object(paired, 'STEP', step):
        dynamic_sha, dynamic = paired.read_run(OUT, layouts, anchors)
        if not (paired.MAIN / 'eval' / str(step) / 'result.json').is_file():
            print('WAIT_MAIN_VALIDATION', step, flush=True)
            return paired.WAIT_MAIN
        main_sha, main = paired.read_run(paired.MAIN, layouts, anchors)
        if main_sha == dynamic_sha:
            raise ValueError('Identical main and dynamic checkpoints')
        lines = [f'# 五技能动态采样与同期学生对照 · 第 {step:,} 次', '',
                 '学生全程自主执行。296 段动作各配 3 套固定验证布局，共 888 场，偏航角范围 ±45°。'
                 '步行要求没有持续跌倒。越障须通过平台中段、双脚越过远沿并落稳 0.4 秒。', '',
                 '同一动作、同一布局逐场配对，差值为动态采样减去对应对照。百分比组名指重置时低攀的抽取概率。'
                 '抬升并前移只统计教师完成的 110 场，以教师首次支撑为起点，要求在 1.2 秒内同一帧达到两项目标。'
                 '其余低攀指标分别统计全部 120 场。', '',
                 '同一动作的多个布局有关联，训练重启后环境状态和随机顺序可能改变。'
                 '本组验证结果参与训练调度，最终泛化能力需另用未参与调参的布局检验。', '',
                 f'验证地形种子 {meta["seed"]}，网格 SHA-256 `{ev.MESH}`', '',
                 f'动态采样模型 SHA-256 `{dynamic_sha}`', '', f'主线模型 SHA-256 `{main_sha}`', '',
                 *section('主线 20%', main, dynamic)]
        extra = ''
        if step == 11500 and (paired.BRANCH / 'eval/11500/result.json').is_file():
            fixed_sha, fixed = paired.read_run(paired.BRANCH, layouts, anchors)
            if fixed_sha in (main_sha, dynamic_sha):
                raise ValueError('Repeated fixed-rate checkpoint')
            extra = '\n'.join(['', f'固定 25% 模型 SHA-256 `{fixed_sha}`', '',
                               *section('固定 25%', fixed, dynamic)])
    report = OUT / f'comparison_{step}.md'
    publish(report, '\n'.join(lines), extra)
    print('SKILL_DYNAMIC_COMPARISON', report, flush=True)
    return 0


def main(args):
    only_compare = args[:1] == ['--compare']
    if only_compare:
        args = args[1:]
    if len(args) != 1 or args[0] not in tuple(map(str, STEPS)):
        raise SystemExit(__doc__)
    step = int(args[0])
    sys.argv = sys.argv[:1]
    if only_compare:
        return compare(step)
    check_paths(step)
    with patch.object(ev, 'ROOT', OUT):
        ev.run_validation(step)
    # A missing control must not turn an already published autonomous replay into a failed run.
    compare(step)
    return 0


if __name__ == '__main__':
    try:
        code = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.exit(code)
