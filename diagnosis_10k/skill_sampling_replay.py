"""离线试算 PHP 五技能的重置概率。只读自主评估，无需加载模型、Isaac 或 GPU。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / 'vision45'
SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')
NAMES = ('步行', '低速台阶', '高速台阶', '低速攀爬', '高速攀爬')
TOTALS = (300, 168, 180, 120, 120)
TEACHER = 'bda9ac3bf135ab9aede0c817fb86541545c75492c04e3fd2e201da3f282b71ec'
MESH = '43045b7e1b9ac6e7550ed358f7bfabe98589f8868a20cdc8423f0fca3308d209'
UNIFORM = (.20,) * 5


def next_probs(gaps, current):
    """先围绕等概率按差距分配，再整体缩放以同时限制各项占比和变动。"""
    if (len(gaps) != 5 or len(current) != 5 or not all(0 <= g <= 1 for g in gaps)
            or not all(.15-1e-10 <= p <= .25+1e-10 for p in current)
            or not math.isclose(sum(current), 1., abs_tol=1e-10)):
        raise ValueError('五项差距或原概率不合法')
    center = mean(gaps)
    offsets = [g-center for g in gaps]
    # 差距比平均值高 10 个百分点，默认增加 1 个百分点。单项偏离 20% 最多 5 个百分点。
    strength = min(.10, .05 / max(1.e-12, *map(abs, offsets)))
    target = tuple(.20 + strength * x for x in offsets)
    # 对所有项使用同一个变化比例，保持总和为 1。
    largest = max(abs(a-b) for a, b in zip(target, current))
    fraction = min(1., .025 / max(1.e-12, largest))
    moved = tuple(p + fraction * (t-p) for p, t in zip(current, target))
    return target, moved


def validated_teacher(base):
    path = base / 'paired5/eval/teacher_results.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != sum(TOTALS):
        raise ValueError('教师评估不完整')
    slots = {k: [] for k in SKILLS}
    for j, row in enumerate(rows):
        group = row['group']
        success = row['no_collapse' if group == SKILLS[0] else 'passed']
        if ((row['role'], row['split'], row['hash'], row['mesh']) != ('teacher', 'eval', TEACHER, MESH)
                or (int(row['slot']), int(row['variant']), int(row['clip'])) != (j, *divmod(j, 296))
                or group != rows[j % 296]['group'] or success not in ('0', '1')):
            raise ValueError(f'教师评估与场景不匹配，编号 {j}')
        if success == '1':
            slots[group].append(j)
    pools = tuple(slots[k] for k in SKILLS)
    if tuple(map(len, pools)) != (297, 165, 176, 110, 104):
        raise ValueError('教师通过场次数有变')
    return rows, pools


def validated_student(directory, step, teacher):
    report = json.loads((directory / 'result.json').read_text(encoding='utf8'))
    cases = json.loads((directory / 'cases.json').read_text(encoding='utf8'))
    if (report['iteration'] != step or report['autonomous'] is not True
            or report['split'] != 'validation' or report['seed'] != 2026121202
            or report['mesh'] != MESH or report['yaw_limit_deg'] != 45
            or tuple(report['totals']) != TOTALS or tuple(report['skills']) != SKILLS
            or len(cases) != sum(TOTALS)):
        raise ValueError(f'学生第 {step} 次的验证条件有变')
    counts = [[0]*3 for _ in SKILLS]
    for i, (record, ref) in enumerate(zip(cases, teacher)):
        if (any(str(record[key]) != ref[key] for key in ('slot', 'variant', 'clip', 'group'))
                or type(record['passed']) is not int or record['passed'] not in (0, 1)
                or (record['group'] != SKILLS[0] and record['passed'] != int(record['status'] == 'passed'))):
            raise ValueError(f'学生第 {step} 次场景错位或成绩不一致，编号 {i}')
        counts[SKILLS.index(record['group'])][record['variant']] += record['passed']
    if counts != report['successes_by_variant'] or list(map(sum, counts)) != report['successes']:
        raise ValueError(f'第 {step} 次明细和汇总不符')
    return cases, report


def replay(base, first=6000, last=11500, current=UNIFORM):
    """按模型迭代顺序试算，整点评估缺失即报错，避免混入其他分支或跳过未完成的评估。"""
    if first > last or first % 500 or last % 500:
        raise ValueError('请选择 500 的正整数倍且末次不早于首次')
    teacher, pools = validated_teacher(base)
    recent = []
    for k in range(first, last+1, 500):
        folder = base / 'adaptive_dual/eval' / str(k)
        cases, report = validated_student(folder, k, teacher)
        recent = (recent + [cases])[-3:]
        credits = [[sum(batch[j]['passed'] for batch in recent) for j in ids] for ids in pools]
        gaps = [1-mean(vals)/len(recent) for vals in credits]
        target, moved = next_probs(gaps, current)
        for i, ids in enumerate(pools):
            yield [k, NAMES[i], report['successes'][i], TOTALS[i], len(ids),
                   sum(cases[j]['passed'] for j in ids), len(recent), credits[i].count(0),
                   sum(0 < w < len(recent) for w in credits[i]), credits[i].count(len(recent)),
                   *(f'{v:.4%}' for v in (gaps[i], target[i], moved[i])), report['sha']]
        current = moved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first', type=int, default=6000)
    parser.add_argument('--last', type=int, default=11500)
    args = parser.parse_args()
    rows = list(replay(BASE, args.first, args.last))
    with args.out.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['学生迭代','技能','自主通过','全部场次','教师通过','师生均通过','统计窗口节点数',
                         '教师能过且窗口内学生从未通过','教师能过且学生有成有败','教师能过且学生每次都过',
                         '教师通过场景中的学生平均失败率','目标抽取比例','模拟下一阶段比例','学生模型SHA256'])
        writer.writerows(rows)
    print('试算结束', len(rows)//5, '个节点', hashlib.sha256(args.out.read_bytes()).hexdigest())
