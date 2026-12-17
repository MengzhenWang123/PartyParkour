"""Isaac replay: bash isaac.sh diagnosis_10k/low25_eval.py 11500
CPU comparison: bash isaac.sh diagnosis_10k/low25_eval.py --compare
Exit 75 means that the main validation has not yet published its result.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import adaptive_eval as ev
from pair_summary import SKILLS


BASE = Path(__file__).resolve().parent / 'vision45'
MAIN = BASE / 'adaptive_dual'
BRANCH = BASE / 'low25_dual'
STEP = 11500
WAIT_MAIN = 75
METRICS = {'support50': '双手有效支撑', 'advance20': '同时抬升并前移 20 cm',
           'over_top': '骨盆上箱', 'mid': '到达平台中段', 'passed': '完成并落稳'}


def check_paths():
    # A symlink left over from a staging copy must never redirect writes into the main run.
    for path in (MAIN, BRANCH, BRANCH / 'evaluation.lock', BRANCH / 'train' / f'model_{STEP}.pt',
                 BRANCH / 'eval' / str(STEP) / 'kit', BRANCH / f'comparison_{STEP}.md'):
        if path.resolve() != BASE.resolve() / path.relative_to(BASE):
            raise ValueError(f'Unexpected run path: {path}')


def read_run(root, layouts, anchors):
    directory = root / 'eval' / str(STEP)
    result = json.loads((directory / 'result.json').read_text(encoding='utf8'))
    cases = json.loads((directory / 'cases.json').read_text(encoding='utf8'))
    digest = hashlib.sha256((root / 'train' / f'model_{STEP}.pt').read_bytes()).hexdigest()
    if len(cases) != len(layouts):
        raise ValueError(f'Incomplete replay at {directory}')
    for i, (case, ref) in enumerate(zip(cases, layouts)):
        if (any(case[key] != ref[key] for key in ('slot', 'clip', 'variant', 'group'))
                or type(case['passed']) is not int or case['passed'] not in (0, 1)):
            raise ValueError(f'Invalid slot {i} at {directory}')
        if case['group'] != ev.SKILLS[0]:
            status = case['status']
            if status not in ('passed', 'before_approach', 'no_central_crossing', 'feet_not_clear',
                              'no_landing', 'unstable_or_short') or case['passed'] != int(status == 'passed'):
                raise ValueError(f'Invalid outcome at slot {i} in {directory}')
        if case['group'] == ev.SKILLS[3]:
            for key in METRICS:
                value = case[key]
                if key == 'advance20' and i not in anchors:
                    if value is not None:
                        raise ValueError(f'Unexpected anchor at slot {i}')
                elif type(value) is not int or value not in (0, 1):
                    raise ValueError(f'Invalid {key} at slot {i}')
            if case['mid'] != int(case['status'] not in ('before_approach', 'no_central_crossing')):
                raise ValueError(f'Invalid mid-platform count at slot {i}')
    # Recompute the complete report including SHA, iteration, validation seed and per-layout counts.
    expected = ev.summarize(cases, STEP, digest)
    if json.dumps(result, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError(f'Report, checkpoint and cases disagree at {directory}')
    return digest, cases


def paired_row(label, pairs, key='passed'):
    # The 110 teacher anchors, including their exact slot IDs, were checked in read_run.
    outcomes = [(a[key], b[key]) for a, b in pairs if a[key] is not None]
    n = len(outcomes)
    a, b = (sum(col) for col in zip(*outcomes))
    gain, loss = outcomes.count((0, 1)), outcomes.count((1, 0))
    return (f'| {label} | {a}/{n}（{a/n:.1%}） | {b}/{n}（{b/n:.1%}） | '
            f'{gain} | {loss} | {b-a:+d} | {100*(b-a)/n:+.1f} |')


def compare():
    if not (MAIN / 'eval' / str(STEP) / 'result.json').is_file():
        print('WAIT_MAIN_VALIDATION', STEP, flush=True)
        return WAIT_MAIN
    meta = json.loads((BASE / 'eval/cache/layouts.json').read_text(encoding='utf8'))
    layouts, _, anchors = ev.validation_data(meta)
    sha_a, a = read_run(MAIN, layouts, anchors)
    sha_b, b = read_run(BRANCH, layouts, anchors)
    if sha_a == sha_b:
        raise ValueError('Identical main and branch checkpoints')
    pairs = list(zip(a, b))
    low = [(x, y) for x, y in pairs if x['group'] == ev.SKILLS[3]]
    header = ['| 指标 | 主线 20% | 分支 25% | 新增达标 | 由达标变未达标 | 净增场次 | 差值（百分点） |',
              '|---|---:|---:|---:|---:|---:|---:|']
    lines = [f'# 低速攀爬采样对照 · 第 {STEP:,} 次', '',
             '两组均为学生独立执行。296 段动作各用 3 套留出布局，偏航范围 ±45°，共 888 场。'
             '步行要求全程未倒，越障要求通过平台中段、越过远沿并落稳 0.4 秒。', '',
             '每一行按相同动作和布局配对，差值为分支减主线。20% 和 25% 指低攀技能的目标抽取概率。', '', *header]
    for skill in ev.SKILLS:
        lines.append(paired_row(SKILLS[skill], [(x, y) for x, y in pairs if x['group'] == skill]))
    lines += [paired_row('五项合计', pairs), '', '## 低速攀爬过程和分布局结果', '', *header]
    lines += [paired_row(name, low, key) for key, name in METRICS.items()]
    for v in range(3):
        lines.append(paired_row(f'布局 {v} 完成并落稳', [(x, y) for x, y in low if x['variant'] == v]))
    lines += ['', '抬升前移只统计教师成功的 110 场，以教师首次支撑为起点，在随后 1.2 秒内同一帧同时达到两项目标。'
              '其他低攀过程指标覆盖 120 场，各项独立计数。', '',
              '同一动作的 3 个布局存在关联。这里只比较本轮两份模型，训练分支从存档重启，'
              '环境状态与采样顺序可能不同，不能将差异全部归因于采样概率。', '',
              f'主线模型 SHA-256 `{sha_a}`', '', f'分支模型 SHA-256 `{sha_b}`', '',
              f'验证地形种子 {meta["seed"]}，网格 SHA-256 `{ev.MESH}`', '']
    report = BRANCH / f'comparison_{STEP}.md'
    content = '\n'.join(lines).encode('utf8')
    tmp = report.with_name(f'.{report.name}.{os.getpid()}.part')
    try:
        tmp.write_bytes(content)
        try:
            os.link(tmp, report)
        except FileExistsError:
            if report.read_bytes() != content:
                raise ValueError(f'Conflicting report at {report}')
    finally:
        tmp.unlink(missing_ok=True)
    print('LOW25_COMPARISON', report, flush=True)
    return 0


if __name__ == '__main__':
    check_paths()
    if sys.argv[1:] == ['--compare']:
        sys.exit(compare())
    if sys.argv[1:] != [str(STEP)]:
        raise SystemExit(__doc__)
    sys.argv = sys.argv[:1]
    try:
        # Only the output and checkpoint root change. Reuse the same Isaac rollout and scoring.
        with patch.object(ev, 'ROOT', BRANCH):
            ev.run_validation(STEP)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
