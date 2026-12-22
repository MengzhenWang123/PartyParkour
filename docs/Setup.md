# 环境与入口

## 运行前准备

使用 Linux 和可运行 PHP 的 Isaac Sim、Isaac Lab、Holosoma 环境。把 PHP 的代码版本固定为 `c7c9ce3fc75a8754a7e403c58de3b6933254d01b`，按上游说明准备机器人资产、运动数据和配套地形。教师还使用 PyTorch、Warp、Triton、MuJoCo、mjlab、NumPy、SciPy 和 trimesh。教师训练器通过进程间通信调用 Isaac 采集，训练进程和仿真进程可使用不同的 Python 环境。

- `PHP_ROOT` 指向 PHP 仓库，含 wbt_training 和 thirdparty/holosoma。
- `PM_PYTHON` 与 `ISAAC_PYTHON` 分别指向训练和仿真解释器。两者默认用 python3，需提前装好对应依赖。
- `PHP_PARTYMIMIC_ROBOT_XML` 指向与训练匹配的 G1 PHP 碰撞模型 XML。标准 G1 资产不保证等价。
- 将 `CUDA_VISIBLE_DEVICES` 设为实际分配的卡。双卡学生入口要求两个不同设备。建议使用独立的、无空格的工作目录。

## 教师数据与模型

原始五技能素材置于 `original/<技能名>`，按上游发布清单提供 `source_pinned/release-assets.json`。扩展动作按 `additional_skill_scenarios.json` 配置生成并存放于 motions 目录。地形准备脚本先依据 533 段建立 layouts，再用 `--without-94` 生成 layouts_no94，复用已配套的布局。预处理依赖完整原始输入，包括随后排除的 94 cm 组。训练阶段实际使用 498 段。

十组动作阶段请检出 teacher-10groups。随后在 teacher-five 或 main 设置 PHP_FOCUS_INIT 指向第 45,000 次权重再进行五技能训练。两段分别指定新的 PM_LOG_DIR、PM_TRAIN_ENVS=4096 和 PHP_TOTAL_UPDATES。五技能阶段上限为 20,000 次，给学生的是第 19,000 次的导出权重。run.sh 保留训练参数，未包含机器专用环境和资源调度。

## 视觉学生

在仓库根目录执行。先将冻结的统一教师置于 `training/teacher_019000.ts`。基础数据生成使用 296 段动作，训练和评估各 3 套布局，分别使用两个种子。复用缓存时跳过生成命令。

~~~bash
bash isaac.sh diagnosis_10k/vision_data.py
bash isaac.sh diagnosis_10k/launch_vision_ddp.py --probe
~~~

方案 B 还需要匹配的 `diagnosis_10k/vision45/gain20_dual/train/model_16500.pt` 及原始缓存。预检和训练使用不同的输出目录。

~~~bash
bash isaac.sh diagnosis_10k/link2_recover_1217/train_link.py link2_probe --preflight
bash isaac.sh diagnosis_10k/link2_recover_1217/train_link.py link2_recovery_B
~~~

[资源检查](../diagnosis_10k/link2_recover_1217/link_assets.py)核验权重、地形摘要、轨迹文件大小和网格一致性。更换数据或自主训练权重时需按实际数据重新建立配套清单。训练入口拒绝覆盖已有存档。手动评估时，先将存档按同名链接到输出目录的 train 子目录，再用单卡运行 `bash isaac.sh diagnosis_10k/link2_recover_1217/eval_recovery.py 17000`。

## 验证范围

部署环境已完成方案 B 的预检和首轮双卡更新。仓库将机器路径改为环境变量，忽略内部队列、模型和数据。发布版已做静态检查，尚未在全新环境从原始数据跑完整条训练流程。历史实验中准备输入、检查点命名和 SHA-256 校验均与当时的实验绑定。

## 连续越障存档

D、四障初版和 TSI 的代码分别保留在 `diagnosis_10k/link3_D_1220`、`diagnosis_10k/link4_DE_1221`、`diagnosis_10k/link4_TSI_1221`。四障初版仅留作历史参考。下列预检依赖原训练缓存、冻结教师和学生权重，须从仓库根目录执行。D 的 `LINK_SOURCE` 指向 B 21,500，TSI 的 `LINK_SOURCE` 必须切换到 D 26,000。默认位置和校验值见各目录的 `link_assets.py`。

```bash
bash isaac.sh diagnosis_10k/link3_D_1220/train_link.py link3_D_probe --preflight
```

TSI 预检使用全新的输出目录。E 表示四障布局，检查点仍取自 D。两种预检均不提交训练。

```bash
export LINK_VARIANT=E
export LINK_OUT="$PWD/diagnosis_10k/vision45/link4_TSI_1221_verify/E"
mkdir -p "$LINK_OUT"
bash isaac.sh diagnosis_10k/link4_TSI_1221/train_link.py --preflight
```

完整四障评估还依赖外部赛道模块 `cross_lane`、布局模板、配套的 MuJoCo 工具和 ONNX 导出模板。这些依赖与训练权重未收录。已有逐场文件可直接核对，见[评估结果](Continuous.md)。
