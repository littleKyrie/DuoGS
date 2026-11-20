# DualRep_Dual 实验使用说明

2026-11-20：实验包、计划目录和输出根目录已统一命名为 `DualRep_Dual`。后续使用 `python -m DualRep_Dual.train`；本地已有输出及检查点已作一次性显式迁移，运行时只接受新的格式标识。历史备份保持原始字节，迁移详情见实现文档 C025。

DualRep_Dual 在 DuoGS 项目内实现两阶段实验：先训练完整 joints 序列，将结果归档为冻结轨迹，再训练由该轨迹驱动的时域 skins。当前空间策略为 `local_anchor`，在 joints 驱动结果上学习有界的位置、旋转和尺度修正。

原版安装与使用见[根 README](../README.md)；设计、变更历史及验证边界见[实现文档](../plans/DualRep_Dual/implementation_v1.md)和[方案文档](../plans/DualRep_Dual/plan_train_v1.md)。以下命令均从**仓库根目录**执行。

## 1. 环境与入口

复用根 README 的 Python 环境及本仓库 CUDA 扩展，不需单独安装 DualRep_Dual 包。joints、skins 正式训练均要求可用的 CUDA 环境；诊断和 PLY 导出支持 CPU。真实训练及效果验证由用户执行。

以下 `python` 指已安装依赖的解释器。未激活环境时，Windows 可替换为 `.\.venv\Scripts\python.exe`，Linux 可替换为 `.venv/bin/python`。

```shell
python -m DualRep_Dual.train --help
python -m DualRep_Dual.evaluate --help
```

根目录 `python train.py` 仍是原版 DuoGS 入口。DualRep_Dual joints 通过子进程执行本地训练副本，skins 在当前进程执行。不要混用两种入口的 CLI 参数。

## 2. 输入数据格式

输入总体沿用 DuoGS：**按帧号组织的多视角图像、跨帧共享的相机标定、首帧初始化点云**。`-s` 指向下面的 `dataset/`，不是单帧或标定子目录。

### COLMAP 标定

```text
dataset/
├── 0/
│   ├── 001.png
│   └── 002.png
├── 1/
│   ├── 001.png
│   └── 002.png
├── ...
└── colmap/sparse/0/       # 也支持 dataset/sparse/0/
    ├── cameras.bin
    ├── images.bin
    ├── points3D.bin       # 可用于转换初始点云
    └── points3d.ply       # 首帧初始化 PLY；注意大小写
```

- 相机标定也支持对应的 `cameras.txt`、`images.txt`；初始点云转换支持 `points3D.txt`。
- 标定中图像名称的文件名应与每个帧目录内的视角文件对应。全部选定帧需有匹配图像，尺寸与标定一致。
- 当前仅支持去畸变的 `PINHOLE` / `SIMPLE_PINHOLE` 相机，主点须位于图像中心附近。
- `data.eval: true` 时，COLMAP 视角按排序后每 8 个留出一个评估视角；否则全部用于训练。
- joints 仍使用原版 `Scene`。COLMAP 输入根目录不能同时包含 `transforms.json`，否则会因原版 reader 的优先级产生歧义并被拒绝。

### transforms 标定

```text
dataset/
├── 0/
│   ├── 001.png
│   └── 002.png
├── 1/
│   ├── 001.png
│   └── 002.png
├── transforms.json
└── points3d.ply
```

`transforms.json` 使用原 DuoGS 支持的格式：顶层 `frames` 数组中，每项包含 `file_path`（帧目录内相对图像路径，包含扩展名）、`fl_x`、`fl_y`、4×4 `transform_matrix`。矩阵沿用原 reader 的 camera-to-world 坐标约定；如提供 `cx`、`cy`，须与图像中心一致。不能假定任意 NeRF JSON 变体都可读取。当前此格式要求 `data.eval: false`。

### 初始化与时间

`data.ply_path` 可指定初始化 PLY 文件或包含 `points3d.ply` 的目录。未指定时，COLMAP 从标定目录查找，transforms 从数据集根目录查找。准备顺序为：已有有效 PLY → COLMAP 点云转换 → 允许时生成随机点云。随机初始化由 `data.allow_random_init`、`random_points`、`random_extent` 控制；已有无效 PLY 会报错，不会被随机结果静默替换。

初始 PLY 是用于创建高斯的点云，训练结果 `point_cloud_<frame>.ply` 则包含高斯属性。抽帧不会自动生成有效标定和初始点云；预处理见根 README 的 Dataset 部分。相机和点云须处于一致的场景坐标系。当前 joints CLI 要求 `data.white_background: true`，应准备与白背景设置一致的图像。

帧范围为 `range(data.frame_st, data.frame_ed, data.frame_step)`，**不包含结束帧**。`data.fps` 是原始帧号对应的帧率；归档时间为 `(frame - first_frame) / fps`。使用跳帧时保留原始帧号和原始 FPS，不再额外除以 `frame_step`。

## 3. 配置

YAML 支持 `extends`，父配置路径相对于当前 YAML 文件。现有 [actor4_bass.yaml](configs/actor4_bass.yaml) 继承 `local_anchor.yaml → base.yaml`，并将 `data.frame_ed` 设为 50。

例如创建 `DualRep_Dual/configs/my_run.yaml`：

```yaml
extends: local_anchor.yaml
data:
  source_path: E:/datasets/actor4_bass
  format: colmap
  frame_st: 0
  frame_ed: 50
  frame_step: 1
  fps: 30.0
  resolution: 2
  eval: false
  white_background: true
  allow_random_init: false
joints:
  iterations: 30000
  subseq_iters: 6000
  checkpoint_every: 1000
train:
  device: cuda:0
  iterations: 30000
  checkpoint_every: 1000
memory:
  joint_cache_frames: 2
  mapping_cache_frames: 1
  image_cache_views: 0
```

| 配置 | 含义 |
| --- | --- |
| `joints.iterations` / `subseq_iters` | joints 首帧 / 后续每帧迭代数 |
| `joints.joint_gs_num` | 首帧抽稀所用的数量目标，不保证精确等于该值 |
| `joints.extra_args` | joints CLI 的额外字符串参数，不能覆盖配置已管理的选项 |
| `skins.budget` | 全序列共享的 skins 预算 |
| `skins.position` | 邻居及位置、旋转、尺度修正策略配置 |
| `train.iterations` | skins 全序列总迭代数，不是每帧迭代数 |
| `joints.checkpoint_every` / `train.checkpoint_every` | 两阶段分别保存检查点的间隔 |
| `memory.joint_cache_frames` | 按需读取 joints 时，CPU 缓存保留的最大帧数，不限制训练帧数 |
| `memory.mapping_cache_frames` / `image_cache_views` | 映射帧 / 单视角图像的 CPU 缓存容量；0 表示不缓存 |

完整字段和校验见 [utils/config.py](utils/config.py)。`-s` 覆盖 `data.source_path`；帧范围、分辨率、训练预算等写入 YAML，不直接照搬原版 CLI 的选项。

## 4. 训练命令

示例使用现有 `actor4_bass.yaml`；按实际数据修改配置或改用自己的 YAML。`-s/--source_path/--source` 是输入别名，`-m/--model_path/--run` 是输出别名。示例路径须替换为实际路径。

### 预览与完整训练

```shell
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --dry-run
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --stage all
```

`--dry-run` 读取并校验配置，打印阶段、归档路径和 joints 命令，不加载训练数据或创建输出。带 `--resume` 时仍需读取检查点识别阶段，它不等于完整的恢复校验。stage2 无 joints 子进程命令，预览中的 `joint_training_command` 为 null。

`all` 顺序为：完整 joints 序列 → 冻结归档 → 新的 skins 训练，与原版 `training_mode=0` 的逐帧 joints/skins 调度不同。

### 分阶段及使用已有归档

```shell
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --stage stage1
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --stage stage2
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/skins_experiment --stage stage2 --joints output/DualRep_Dual/actor4_bass_new/stage1/joints
```

`stage1` 训练并归档；`stage2` 默认读取同一 run 的 `stage1/joints/`。第三条命令使用已有归档创建新的 skins 实验，**无需 `--resume`**。`--joints` 指向含 `index.json` 的目录，仅用于 stage2，不能传 `track/ckt/`；帧范围、FPS、SH 布局等须与归档匹配。

### 从已有 DuoGS joints PLY 构建归档

```shell
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -m output/DualRep_Dual/imported --stage prepare --motion-folder output/original_duogs/track/ckt
```

`prepare` 不训练，只校验 PLY 并构建 `output/DualRep_Dual/imported/stage1/joints/`。也可传上一级 `track/`；省略 `--motion-folder` 时读取当前 run 的 `stage1/track/ckt/`。配置需与原结果的帧范围、FPS、SH 度数一致。要求各帧点数、行身份和冻结属性一致，不能传入任意重排序或增删点的点云序列。

## 5. 中断恢复

`--resume` 指向**完整训练状态检查点**，不是 PLY 或 joints 归档。它恢复模型、优化器、进度及相应采样/随机数状态；最近一次检查点之后尚未保存的迭代进度会丢失。

恢复 joints：

```shell
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --stage stage1 --resume output/DualRep_Dual/actor4_bass_new/stage1/checkpoints/latest.pt
```

改为 `--stage all`，则恢复完整 joints 序列并归档后启动新的 skins。目标 run 已有 stage2 结果时，joints 恢复会拒绝，应改用新的 `-m` 目录，并保留检查点依赖的原文件。

恢复 skins（假设已有第 1000 步检查点）：

```shell
python -m DualRep_Dual.train --config DualRep_Dual/configs/actor4_bass.yaml -s E:/datasets/actor4_bass -m output/DualRep_Dual/actor4_bass_new --stage stage2 --resume output/DualRep_Dual/actor4_bass_new/stage2/checkpoints/step_001000.pt
```

跨 run 使用归档时仍须提供对应 `--joints`。`--stage all` 配合 skins 检查点只恢复 skins，不重跑 joints。`prepare` 不接受训练恢复；指定阶段与检查点阶段冲突会报错。

当前训练格式为 `DualRep_Dual-stage1-joints` / `DualRep_Dual-stage2-skins`，version=1。joints 严格校验代码签名、参数、输入、初始点云、已完成 PLY 和 PyTorch 等；skins 校验配置、策略及 joints 来源。修改源码、配置或归档后不能假定旧检查点可续训，不能通过改格式标识绕过校验。PLY 不含完整优化器和采样状态，不能替代检查点。

## 6. 输出目录及格式

```text
run/
├── config.json                    # 生效配置
├── resume_config.json             # 恢复时记录的配置（按需出现）
├── stage1/
│   ├── manifest.json              # 命令、输入和初始化来源
│   ├── resume_manifest.json       # 恢复启动记录（按需出现）
│   ├── initialization/            # 转换/随机/恢复复制的点云（按需出现）
│   ├── checkpoints/latest.pt      # 最新 joints 完整训练状态
│   ├── track/
│   │   ├── ckt/point_cloud_<frame>.ply
│   │   ├── cameras.json
│   │   ├── cfg_args
│   │   └── input.ply
│   └── joints/
│       ├── index.json             # 冻结轨迹索引、时间及分片 hash
│       └── frames/frame_<frame>.pt # 冻结 CPU joints 数据
└── stage2/
    ├── init_skins.pt              # 迭代前完整状态
    ├── train_log.jsonl
    └── checkpoints/step_<六位步数>.pt
```

上图列出主要文件，实际内容取决于运行阶段；joints 输出还保存训练源码副本等追溯文件。

- `track/ckt/*.ply`：joints 逐帧高斯结果。
- `stage1/joints/`：格式为 `DualRep_Dual-joints`、version=1 的冻结归档；每帧分片含位置、wxyz 四元数、log-scale、opacity logits、SH 特征及持久 ID。它是 stage2 输入，不是 joints 的完整续训状态。
- `stage2/checkpoints/*.pt`：时域 skins 模型及训练状态，不是逐帧 PLY。最终编号由 `train.iterations` 决定，例如 30000 对应 `step_030000.pt`。
- `train_log.jsonl` 为逐条 JSON 日志；配置、manifest 和索引为 JSON；模型及归档分片为 PyTorch 序列化文件。归档索引与分片须整体保留。

### 已有目录保护的边界

未开启 resume 时：joints 检查 `stage1/track/ckt/` 非空即停止；skins 检查整个 `stage2/` 非空即停止；默认归档构建要求目标目录为空。**当前没有整个 run 目录的统一防覆盖检查**：其他文件未必阻止启动，入口还会在训练器检查前写入 `config.json`。新的实验应使用新的 `-m` 路径。

## 7. 评估、渲染与导出

以下假设 `train.iterations=30000` 且训练已结束。CPU 诊断及逐帧 PLY 导出：

```shell
python -m DualRep_Dual.evaluate --checkpoint output/DualRep_Dual/actor4_bass_new/stage2/checkpoints/step_030000.pt --joints output/DualRep_Dual/actor4_bass_new/stage1/joints --output output/DualRep_Dual/actor4_bass_eval --device cpu --export-ply
```

输出 `metrics.json` 和 `ply/point_cloud_<frame>.ply`。不加 `--export-ply` 则不输出 PLY；可用 `--frames 0 10 20` 限定已有帧。无真值诊断不等于独立几何准确率。

CUDA 图像渲染与指标：

```shell
python -m DualRep_Dual.evaluate --checkpoint output/DualRep_Dual/actor4_bass_new/stage2/checkpoints/step_030000.pt --joints output/DualRep_Dual/actor4_bass_new/stage1/joints --output output/DualRep_Dual/actor4_bass_render --device cuda:0 --render --split train
```

输出 `rgb/<frame>/<camera>.png` 和 `metrics.json`。COLMAP 启用留出视角时可用 `--split eval`；无评估视角时 eval 会报错。`--split all` 使用全部相机；可选 `--lpips` 需配合 `--render` 并准备依赖及权重。移动数据后可用 `--source` 指定新图像根目录。

兼容原版工具的烘焙导出：

```shell
python -m DualRep_Dual.evaluate --checkpoint output/DualRep_Dual/actor4_bass_new/stage2/checkpoints/step_030000.pt --joints output/DualRep_Dual/actor4_bass_new/stage1/joints --output output/DualRep_Dual/actor4_bass_legacy --device cpu --export-legacy
```

输出 `ckt/` 逐帧 PLY、`cfg_args`、`cameras.json`、`sequence.json` 及 viewer 启动 PLY。此导出要求所选帧递增、唯一且间隔一致；详细使用方式见[实现文档](../plans/DualRep_Dual/implementation_v1.md)第 5 节。不要直接将 skins `.pt` 传给原版 renderer/viewer。

评估/导出可能重写同名结果，建议每次使用独立 `--output`。独立轨迹与表面参考的参数见 `python -m DualRep_Dual.evaluate --help`。

## 8. 代码与本地验证

入口为 [train.py](train.py)；joints 调度和优化位于 [joints/trainer.py](joints/trainer.py)、[joints/training_loop.py](joints/training_loop.py)；skins 训练位于 [skins/trainer.py](skins/trainer.py)；恢复实现位于 `training_resume/`。

本地合成测试统一使用 `tests/`。本地测试包存在时可执行 `python -m DualRep_Dual.tests`；按项目约定，该目录由 `.gitignore` 忽略，不是发布训练所需文件，生产代码不依赖它。合成检查不替代真实训练、中断恢复和渲染验证。
