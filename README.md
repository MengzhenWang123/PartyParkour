# PartyParkour

在 Isaac 中训练一位 G1 统一教师，再将五项技能蒸馏给一个深度视觉学生。后续实验考察连续越障能否改善，以及单项技能是否同时退化。

| 阶段 | 关键代码 | 可核查结果 |
| --- | --- | --- |
| 统一教师 | [训练器](train_isaac.py) · [Isaac 采集](worker.py) · [技能采样](focus_sampler.py) | 五技能自主完成 852/888，严格跟踪 851/888 |
| 视觉学生 | [视觉输入](diagnosis_10k/vision_student.py) · [教师查询](student_query.py) · [自适应调度](diagnosis_10k/adaptive_schedule.py) | 16,500 次学生自主完成 823/888 |
| 双障碍初版 | [任务](diagnosis_10k/link2_1216/link_task.py) · [学生](diagnosis_10k/link2_1216/link_student.py) | 18,500 次时单项完成降到 746/888，高速四障碍通过数从 2 增至 8，样本共 24 条 |
| 落地恢复 B | [冻结参照](diagnosis_10k/link2_recover_1217/keep.py) · [奖励](diagnosis_10k/link2_recover_1217/link_task.py) | 从同一份 16,500 次学生另开分支。第 21,500 次五技能 812/888，Isaac 高速四障 23/48。 |
| 三障衔接 D | [课程布局](diagnosis_10k/link3_D_1220/link_assets.py) · [分段任务](diagnosis_10k/link3_D_1220/link_task.py) | 第 22,500 次高速四障在 Isaac 通过 35/48，在 MuJoCo 通过 22/48。第 26,000 次低速分别通过 20/24 和 15/24。 |
| 四障与落地复练 TSI | [落地状态恢复](diagnosis_10k/link4_TSI_1221/transition.py) · [复练检查](diagnosis_10k/link4_TSI_1221/check_tsi.py) | 从 D 第 26,000 次续训至 29,000。第 27,500 次高速四障分别通过 34/48 和 20/48。 |

## 从实验问题开始

- [跨仿真结果与选模](docs/Continuous.md) 分别列出固定五技能、单箱和连续四障结果。五技能主线与三障分支有两份不同的第 22,500 次权重。
- [教师训练成本](docs/Experiments.md) 按产生蒸馏权重的两段训练重算 GPU 小时，附原始分段时长。
- [采样消融](docs/Sampling.md) 比较同一批 888 场上的四组自主表现，包含支撑、前移、通过等过程指标。
- [双障碍实验](docs/Recovery.md) 对比单项退化和串联收益，列出下一版验证口径。
- [版本索引](docs/Versions.md) 记录每个标签对应的源码和实际模型分叉关系。
- [运行条件](docs/Setup.md) 列出依赖、数据目录、预检和训练入口。上游来源见 [NOTICE](NOTICE.md)。

本仓库保存实验代码和汇总统计。训练集、模型、机器人资产及服务器环境需要单独准备。统计均来自仿真。
