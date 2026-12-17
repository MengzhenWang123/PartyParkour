'''Join paired Isaac results and predeclared geometry screens. No simulation.'''
import csv
import json
from pathlib import Path


BASE=Path(__file__).resolve().parent/'vision45/paired5'
SPLITS={'raw':'重建原配地形','original':'固定候选 0','train':'学生训练 ±45°','eval':'独立评估 ±45°','official':'开源采样 ±180°'}
SKILLS={'locomotion':'步行','low-step':'低速台阶','high-step':'高速台阶',
        'low-climb-76':'低速攀爬','high-climb-76':'高速攀爬'}
ROLES={'teacher':'教师','student':'学生'}
STATUS={'walk':'步行','before_approach':'未到平台近沿','no_central_crossing':'未满足平台中段通过条件',
        'feet_not_clear':'双踝未越过远沿','no_landing':'未检测到落地','unstable_or_short':'落地后未站稳或余时不足',
        'passed':'越障并站稳','invalid_reference_geometry':'参考未经过箱顶，无法判分'}
REASONS={'torso_position':'躯干位置','gravity_z':'姿态（重力方向）','left_ankle_roll_link':'左踝',
         'right_ankle_roll_link':'右踝','left_wrist_yaw_link':'左腕','right_wrist_yaw_link':'右腕'}
DETAIL='师生配对明细.csv'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def table(lines,title,labels,rows):
    lines.extend([title,'','| '+' | '.join(labels)+' |','|'+'---|'*len(labels)])
    for row in rows:
        assert len(row)==len(labels)
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def ratio(a,b):
    return f'{a}/{b}（{a/b:.1%}）' if b else '暂无'


def rate(rows,role,field):
    vals=[int(r[role][field]) for r in rows if r.get(role,{}).get(field,'')!='']
    return ratio(sum(vals),len(vals))


def paired(rows,field):
    cases=[(r['teacher'][field],r['student'][field]) for r in rows
           if all(r.get(role,{}).get(field,'')!='' for role in ROLES)]
    return [cases.count(x) for x in [('1','1'),('1','0'),('0','1'),('0','0')]]


def check_key(r,row):
    assert all(str(row[k])==r[k] for k in ('slot','clip','variant','group'))


def load():
    splits={}
    hashes={k:set() for k in ROLES}
    for split in SPLITS:
        src=BASE/split
        if not (src/'cache/layouts.json').exists():
            continue
        meta=json.loads((src/'cache/layouts.json').read_text(encoding='utf-8'))
        entries=[{**r,'split':split,'geo':{}} for r in meta['layouts']]
        assert all(row['slot']==i and row['group'] in SKILLS for i,row in enumerate(entries))
        for role in ROLES:
            f=src/f'{role}_results.csv'
            if not f.exists():
                continue
            results=read(f)
            assert len(results)==len(entries),f
            for row,r in zip(entries,results):
                check_key(r,row)
                assert r['role']==role and r['split']==split and r['mesh']==meta['collision_sha256']
                assert int(r['strict'])<=int(r['at_ckpt'])<=int(r['loose'])
                assert int(r.get('exit_150') or 0)<=int(r.get('passed') or 0)
                if role=='student' and 'teacher' in row:
                    assert all(r[k]==row['teacher'][k] for k in ('duration_s','mesh','yaw_deg','pieces'))
                hashes[role].add(r['hash'])
                row[role]=r
        splits[split]=entries
    assert all(len(s)<=1 for s in hashes.values())
    for filename in ['clearance.csv','clearance_official.csv','clearance_raw.csv']:
        if not (BASE/filename).exists():
            continue
        for r in read(BASE/filename):
            row=splits[r['split']][int(r['slot'])]
            check_key(r,row)
            assert not row['geo'] and int(r['boxes'])==len(row['yaw_degrees'])
            row['geo']=r
    return splits,hashes


def reason(text):
    return '、'.join(REASONS.get(k,k) for k in text.split(';') if k)


def outcome(row):
    return 'no_collapse' if row['group']=='locomotion' else 'passed'


def detail(row):
    geo=row['geo']
    result={'地形':SPLITS[row['split']],'地形代码':row['split'],'场景编号':row['slot'],'动作编号':row['clip'],
            '布局序号（从1开始）':row['variant']+1,'技能':SKILLS[row['group']],'箱体数':len(row['yaw_degrees']),
            '各箱偏航扰动角（度）':';'.join(f'{x:.2f}' for x in row['yaw_degrees'])}
    for k,label in [('hand_cm','参考手掌深入cm'),('foot_cm','参考脚底深入cm'),('max_cm','参考最大深入cm'),
                    ('severe','参考手脚超过5cm'),('abcd_over10','原ABCD手脚超过10cm'),('joint_over10','腕踝中心超过10cm')]:
        result[label]=round(float(geo[k]),4) if geo and k.endswith('_cm') else geo.get(k,'')
    field=outcome(row)
    for role,title in ROLES.items():
        d=row.get(role,{})
        result[title+'实测结果']=STATUS.get(d.get('status'),'待测') if field=='passed' or not d else ('整段未倒' if d['no_collapse']=='1' else '跌倒')
        for k,label in [('strict','严格跟踪'),('at_ckpt','当前跟踪'),('loose','宽松跟踪'),('passed','越障站稳'),
                        ('exit_150','越过远沿1.5m'),('no_collapse','整段未倒'),('strict_fail_s','首次严格超限秒'),
                        ('at_ckpt_fail_s','首次当前超限秒'),('loose_fail_s','首次宽松超限秒'),('collapse_s','跌倒秒'),
                        ('top_s','通过中段秒'),('feet_clear_s','双踝过远沿秒'),('landing_s','落地秒'),('stable_s','站稳秒'),
                        ('plus_1p5_s','达到1.5m秒'),('mean_xy_error_m','平均水平偏差m'),('duration_s','动作时长秒')]:
            result[title+label]=d.get(k,'')
        result[title+'首次严格超限部位']=reason(d.get('strict_reason',''))
    for k,label in [(field,'任务'),('strict','严格跟踪'),('at_ckpt','当前跟踪'),('loose','宽松跟踪'),('exit_150','远沿1.5m')]:
        both=[row.get(role,{}).get(k,'') for role in ROLES]
        result[label+'教师过学生未过']='' if '' in both else int(both==['1','0'])
    return result


def save_csv(splits):
    path=BASE/DETAIL
    records=[detail(row) for rows in splits.values() for row in rows]
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


def group_rows(rows):
    for group,title in SKILLS.items():
        selected=[r for r in rows if r['group']==group]
        if selected:
            yield title,selected


def task_rows(rows):
    for key,title in [('step','台阶'),('climb','攀爬')]:
        selected=[r for r in rows if key in r['group']]
        if selected:
            yield title,selected


def headline(lines,splits):
    pending=[f'{title}：{SPLITS[key]}' for role,title in ROLES.items() for key,rows in splits.items() if role not in rows[0]]
    lines.extend(['# PHP 五技能师生对照评估'+('（中期）' if pending else ''),'',
                  '**教师 19,000 次，视觉学生 5,000 次。** 先看能不能完成任务，再看动作像不像参考。步行看整段未倒，台阶和攀爬看越过平台后能否站稳。',''])
    if pending:
        lines.extend(['尚未纳入：'+'；'.join(pending)+'。待测项目不计作失败。',''])
    lines.extend([f'[下载逐例配对明细]({DETAIL})。每行是同一动作在同一布局下的一对轨迹；1 表示达到条件，0 表示未达到，空白表示待测或不适用。',''])
    if (BASE/'ankle_height.png').exists():
        lines.extend(['[落脚统计](攀爬落脚诊断.md) · [两段场景的师生踝高度对照](ankle_height.png) · [逐次脚踝高度](ankle_details.csv)',''])
    rows=[]
    for split,cases in splits.items():
        for task,selected in task_rows(cases):
            missing=not all(role in cases[0] for role in ROLES)
            counts=paired(selected,'passed')
            rows.append([SPLITS[split],task,*[rate(selected,role,'passed') for role in ROLES],
                         *(['待测']*2 if missing else counts[1:3])])
    table(lines,'## 越过平台并站稳',['地形','动作','教师通过','学生通过','仅教师过','仅学生过'],rows)
    if 'raw' in splits:
        raw=splits['raw']
        counts='、'.join(f'{label} {len(g)} 条' for label,g in group_rows(raw))
        lines.extend([f'**重建原配地形**：{counts}，共 {len(raw)} 条。使用 PHP 发布的动作匹配代码和数据库恢复地形，逐帧核验根部、29 个关节、速度指令和帧数，并检查箱体几何。指生成动作时配套的虚拟场景，非真人动捕场地的实测还原。所用数据包没有附原始 OBJ，无法校验原文件字节。只计入核验通过的场景。','',
            '不计入本组的仅有步行 61、62：重建根部最大位置偏差分别约 0.580、0.611 毫米，超过本次逐帧核验的 0.01 毫米限值。步行 61 带路边障碍；62 是空地。其余四组均保留这两条。[步行与台阶核验](../../regen_step/verified.csv) · [攀爬核验](../../original_regen/audit.csv)',''])
    lines.extend(['**固定候选 0**：每个箱体取 `_terrain.npy` 里的第一个候选，不额外旋转或加顶点噪声。候选生成时已随机改变箱体边界，不能视为原配。此组内部目录名为 `original`，重建原配目录名为 `raw`。', '',
                  '学生训练 ±45°：学生训练时使用的布局。独立评估 ±45°：参考动作相同，地形随机种子不同。开源采样 ±180°：使用 PHP 公开代码的转角范围，与独立评估组逐例匹配随机种子、箱体位置和高度。这不是论文的测试协议。','',
                  '同一动作有多个布局，样本数是动作与布局的组合数。训练组指能被抽到的固定布局池，不能证明每个组合在训练时都实际抽中过。评估组换了地形，没有换动作。多块网格可拼成一个平台，不能据此推算连续越过多个独立障碍的能力。','',
                  '![两段参考动作对应的四种箱顶轮廓](pair_geometry.png)',''])


def skills(lines,splits):
    lines.extend(['## 五项技能逐一对照','',
                  '前三列跟踪成绩看整段是否一直没超限。机器人越过误差阈值后继续运行，因此跟踪失败的机器人仍可能越障成功。表中“未倒”要求直至动作结束。',''])
    differences=[]
    for split,rows in splits.items():
        out=[]
        for skill,group in group_rows(rows):
            metric=outcome(group[0])
            for role,label in ROLES.items():
                if role not in group[0]:
                    continue
                measures=[rate(group,role,k) for k in ('strict','at_ckpt','loose','no_collapse')]
                task=['不适用']*2 if metric=='no_collapse' else [rate(group,role,k) for k in ('passed','exit_150')]
                out.append([skill,label,*measures,*task])
            if all(role in group[0] for role in ROLES):
                differences.append([SPLITS[split],skill,*paired(group,metric),paired(group,'strict')[1]])
        if out:
            table(lines,'### '+SPLITS[split],['技能','模型','严格','当前','宽松','整段未倒','越障站稳','远沿外 1.5 m'],out)
    if differences:
        table(lines,'### 相同场景下，谁完成了任务？',['地形','技能','都过','仅教师过','仅学生过','都未过','仅教师严格跟踪通过'],differences)
        lines.extend(['前四列任务结果互斥；最后一列只比较严格跟踪，不与前面相加。仅教师通过说明该场景存在师生差距，单凭这一项无法区分感知、控制与蒸馏误差。',''])


def yaw_comparison(lines,splits):
    pairs=list(zip(splits['eval'],splits['official'],strict=True))
    assert all(all(a[k]==b[k] for k in ('clip','slot','group','variant','start','end_exclusive')) for a,b in pairs)
    assert all(abs(u*4-v)<1e-7 for a,b in pairs for u,v in zip(a['yaw_degrees'],b['yaw_degrees'],strict=True))
    cases=[]
    for key in ('low-step','high-step','low-climb-76','high-climb-76'):
        for role,name in ROLES.items():
            if not all(role in row for row in pairs[0]):continue
            sample=[(a[role]['passed'],b[role]['passed']) for a,b in pairs if a['group']==key]
            cases.append([SKILLS[key],name,len(sample),*[sample.count(k) for k in [('1','1'),('1','0'),('0','1'),('0','0')]]])
    table(lines,'## 放宽旋转范围后，同一动作的结果如何变化？',
          ['技能','模型','配对数','都过','仅 ±45° 过','仅 ±180° 过','都未过'],cases)
    lines.extend(['两组复用同一个随机种子、箱体候选和顶点噪声。对全部箱体逐个检查，开源组的附加转角是独立评估组的四倍。表中通过指越过平台并站稳。每个布局只跑一次，个别样本的变化也可能来自物理仿真差异。',''])


def stages(lines,splits):
    result=[]
    support_fields=('first_support','first_two_hands','first_foot_top')
    for split,rows in splits.items():
        for role,label in ROLES.items():
            path=BASE/f'support_{split}_{role}.csv'
            if not path.exists() or (split in ('original','train') and role=='teacher'):
                continue
            contacts=read(path)
            assert len(contacts)==len(rows)
            for r,c in zip(rows,contacts):
                check_key(c,r)
                assert c['role']==role and c['split']==split
                if 'climb' in r['group']:
                    assert r[role]['status']==c['geometry_status']
            for key in ('low-climb-76','high-climb-76'):
                trials=[(r[role],c) for r,c in zip(rows,contacts) if r['group']==key]
                if not trials: continue
                result.append([SPLITS[split],SKILLS[key],label,len(trials),
                     *[sum(c[k]!='' for d,c in trials) for k in support_fields],
                     *[sum(d[k]!='' for d,c in trials) for k in ('top_s','feet_clear_s','stable_s')],
                     sum(c['force_pass']=='1' for d,c in trials)])
    if not result:return
    table(lines,'## 攀爬时手、脚和落地的实测情况',
          ['地形','动作','模型','例数','至少一手撑','双手同时撑','脚踩上','到中段','双踝过远沿','站稳','站稳且落地有力'],result)
    lines.extend(['各列独立计数，同一时刻双手有支撑不代表持续撑稳。手掌中心距箱顶不超过 8 cm、向上接触力至少 10 N 时计支撑；踝距顶面不超过 16 cm、向上接触力至少 20 N 时计踩上。最后一列还要求落地的同一脚有至少 20 N 的向上力。力传感器报告合力，无法仅凭它断定碰到哪块箱体。', '',
        '固定候选和训练组的首轮教师记录未包含完整手掌传感器，故这两组的教师只列在前面的主表。补录结果单独存放，避免将第二次仿真当作同一次。',''])


def geometry(lines,splits):
    out=[]
    for split,rows in splits.items():
        for name,group in task_rows(rows):
            sample=[r for r in group if r['geo']]
            if not sample:
                continue
            subsets=[[r for r in sample if r['geo']['severe']==flag] for flag in ('0','1')]
            old=sum(int(r['geo']['abcd_over10']) for r in sample)
            out.append([SPLITS[split],name,ratio(len(subsets[1]),len(sample)),ratio(old,len(sample)),
                        *[rate(sub,role,'passed') for role in ROLES for sub in subsets]])
    table(lines,'## 参考手脚与地形匹配程度',['地形','动作','穿入 >5 cm','旧标准 >10 cm',
          '教师 ≤5 cm 站稳','教师 >5 cm 站稳','学生 ≤5 cm 站稳','学生 >5 cm 站稳'],out)
    lines.extend(['先把参考姿态放到对应地形上，测量手掌、脚底碰撞体的采样点进入箱体后的最短表面距离，取整段最深值。它反映参考与箱体的几何冲突，不是机器人实际穿入的深度。','',
                  '5 cm 是本次预设的分组阈值，没有按成绩剔除样本。原 ABCD 采用较稀的手脚采样且以 10 cm 为界；腕踝中心超过 10 cm 是另一个指标。不同动作本身的难度也会影响分组成绩，不能仅凭此表断言穿入导致失败。',''])


def examples(lines,splits):
    examples=[]
    for slot in (217,855):
        row=splits['eval'][slot]
        geo=row['geo']
        for role,label in ROLES.items():
            r=row.get(role,{})
            desc='待测' if not r else ('通过' if r['strict']=='1' else r['strict_fail_s']+' 秒，'+reason(r['strict_reason']))
            examples.append([slot,SKILLS[row['group']],str(row['clip'])+' / 第 '+str(row['variant']+1)+' 套',
                             format(float(geo['max_cm']),'.2f') if geo else '暂无',label,desc,
                             STATUS.get(r.get('status'),'待测'),(r['collapse_s']+' 秒' if r.get('collapse_s') else '未倒') if r else '待测'])
    table(lines,'## 独立评估组的两个录像场景',['场景','动作','编号 / 布局','参考最大穿入 cm','模型','严格跟踪','越障','跌倒时间'],examples)
    lines.extend(['场景编号沿用独立评估组的行号，从 0 开始。录像是学生第 4,000 次的表现，这张表对照的是同场景下的教师和第 5,000 次学生。',''])
    if 'student' in splits['eval'][0]:
        old=read(BASE.parent/'eval/crossing_4000.csv')
        assert len(old)==len(splits['eval'])
        deltas=[]
        for key in list(SKILLS)[1:]:
            cases=[]
            for a,b in zip(old,splits['eval']):
                check_key(a,b)
                if b['group']==key:cases.append((a['status']=='passed',b['student']['passed']=='1'))
            deltas.append([SKILLS[key],len(cases),sum(a for a,b in cases),sum(b for a,b in cases),cases.count((True,False)),cases.count((False,True))])
        table(lines,'### 同一批新布局的学生变化',['技能','例数','4,000 站稳','5,000 站稳','通过转失败','失败转通过'],deltas)
        lines.extend(['第 4,000 次和第 5,000 次均使用实际越障站稳的判据。单次仿真存在波动，尚不能由两个节点判定收敛。','',
            '低速 217：4,000 次录像第 3.56 秒，学生骨盆比参考离箱沿远 7.07 厘米；右掌最远只伸过边沿 0.06 厘米，参考为 15.42 厘米。5,000 次的首次有效手撑为 3.28 秒，参考手掌接近箱顶为 3.30 秒；未见双手同时支撑、脚踩顶面或通过平台中段。','',
            '高速 855：动作 263 的第 3 套布局。第 4,000 次录像第 6.20 秒，参考右脚碰撞几何深入约 6.65 厘米，学生右脚没有同样的穿入。第 5,000 次学生在 4.32 秒首次有效手撑，5.34 秒触发严格躯干位置超限，6.58 秒跌倒。教师在这两套录像布局均通过。',''])


def main():
    splits,hashes=load()
    lines=[]
    headline(lines,splits)
    skills(lines,splits)
    yaw_comparison(lines,splits)
    stages(lines,splits)
    geometry(lines,splits)
    examples(lines,splits)
    lines.extend(['## 一对动作与地形是怎么生成的？','',
        '1. 动作匹配：拼接运动时，按进入技能的相对姿态摆放对应障碍。步行特例：平地或在路径旁增加干扰物。PHP 的 `motion_matching/motion_matching/run.py` 第 1437 至 1444 行保存 `*_motion.npz` 和 `*_terrain.obj`。',
        '2. 候选：随后第 1446 至 1463 行另存 `*_terrain.npy`。所用五个发布包共 296 个动作 NPZ、296 个地形 NPY、0 个同名地形 OBJ。台阶和攀爬在 `utils/data_utils.py` 的 `randomize_box_x_numpy` 内从第 0 个候选起随机扩宽。每块箱体存 10 个候选，每个候选有 10 个数：中心 3、旋转四元数 4、尺寸 3。步行路边箱用另一套独立采样规则。',
        '3. 布局：训练或测试预处理再采样候选、旋转、扰动顶点，参考动作不会因此重新生成。例：动作 217 中间一块箱体沿局部 X 方向原宽 50.00 cm，候选 0 宽 78.82 cm，中心移动 12.70 cm，高度均为 76.38 cm。',
        '4. 官方脚本与论文：PHP c7c9ce3 的 `wbt_training/training_runs/eval_teacher.sh` 默认 1 套，`eval_student.sh` 默认 3 套；`wbt_training/utils/obstacle_helpers.py` 第 313 行设定附加旋转范围 ±180°。本报告的开源组使用该地形生成规则，另行逐例评估。论文 §IV-B 单障碍测试为随机起跑距离、20° 偏航随机化、100 个实例各 5 次，越过后再进 1.5 m，不能与本报告直接排名。',''])
    lines.extend(['## 怎么判定','',
        '1. **整段跟踪**：每 0.02 秒检查一次躯干位置、姿态和双腕、双踝误差。任一超过阈值即记这一档未通过，同时继续记录后续动作。严格位置阈值为 0.50 m，当前按学生第 5,000 次统一使用 0.50 × (1 + 4,000/9,000) ≈ 0.72 m，宽松为 1.00 m。姿态项采用重力方向分量差，分别为 0.80、约 1.16、1.60，无长度单位。',
        '2. **整段未倒**：若骨盆高度低于 0.35 m 或骨盆朝上方向翻到水平线以下，持续 10 帧就记为跌倒。步行单看未倒并不能说明方向、速度符合指令。',
        '3. **越障站稳**：骨盆经过平台中段、至少高出箱顶 20 cm，至少一踝不低于箱顶下方 12 cm；之后骨盆和双踝跨过最远沿，至少一踝降到离地 16 cm 以内；随后 0.4 秒骨盆留在远沿外、高度至少 0.50 m，朝上方向与竖直方向夹角的余弦至少为 0.60。这里用姿态近似判断落地，不能替代接触力测量。',
        '4. **远沿外 1.5 m**：满足越障站稳并在落地后、跌倒前，骨盆沿参考前进方向到过远沿外 1.5 m。参考动作过短也可能达不到，不能把所有未达到者都称为摔倒。',
        '5. 这些是本轮诊断指标。没有通过箱顶的参考轨迹不计入越障分母；未测项和无可用样本的分组显示为“暂无”。','',
        '复核入口：[对照判分](../../pair_metrics.py) · [越障几何](../../score_crossing.py) · [参考筛查](../../pair_clearance.py) · [汇总脚本](../../pair_summary.py)',''])
    for role,values in hashes.items():
        if values:
            lines.extend([ROLES[role]+'权重 SHA-256：`'+next(iter(values))+'`。',''])
    save_csv(splits)
    summary=BASE/'对照评估.md'
    temp=summary.with_suffix('.part')
    temp.write_text('\n'.join(lines),encoding='utf-8')
    temp.replace(summary)
    print('Paired rows',sum(map(len,splits.values())),{s:[k for k in ROLES if k in r[0]] for s,r in splits.items()})


if __name__=='__main__':
    main()
