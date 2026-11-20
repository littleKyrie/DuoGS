# DualRep_Dual v1 代码 review（重点：训练流程与各阶段训练逻辑）

日期：2026-11-18（2026-11-19 补充实证确认）
范围：`DualRep_Dual/` 下全部 Python 代码、YAML 配置、`joints/training_provenance.json` 与策略 manifest，重点为训练流程。
方法：静态阅读 + 本地实测（57 项合成测试通过、CLI dry-run 核对、合成基准，详见第 8 节）。**未运行真实训练**；CUDA 渲染、显存与收敛质量仍未验证。
配套文档：[implementation_v1.md](implementation_v1.md)、[plan_train_v1.md](plan_train_v1.md)、[DualRep_Dual/README.md](../../DualRep_Dual/README.md)；基准脚本 [bench_mapping.py](../../DualRep_Dual/tests/bench_mapping.py)。

---

## 0. 总体结论

- 整体结构清晰：**两阶段 + 一个显式交接产物**（joints → 冻结归档 → skins），入口 `train.py` 只做编排，两阶段各自有独立 `trainer.py`，恢复逻辑集中在 `training_resume/`，空间策略通过 `positions/base.py` 抽象、`factory.py` 构造。分层与「原 DuoGS 源码不改」的约定执行得比较彻底。
- 可复现性与防误用做得比一般研究代码强：原子写入、PLY/分片 sha256、`argument/code/data` 三重签名、RNG 精确恢复、相机顺序与采样栈恢复、冻结属性 `allclose` 校验、归档只许提交已验证分片。
- 训练逻辑本身基本是「原 DuoGS joints + FTGS++ 风格时域 skins」的忠实组合，没有发现会让训练跑不起来的明显错误；**主要风险集中在(1) 阶段一逐帧继承链的静默回落、(2) 阶段二每步的 CPU 重算与磁盘 I/O、(3) 若干隐式耦合和监控缺失**。
- **实证补充（2026-11-19）**：`python -m DualRep_Dual.tests` 的 **57 项合成测试全部通过**；dry-run 确认了 CLI 阶段矩阵与 `--sh_degree` 的真实来源；合成基准把 I-2 量化为「阶段二每步约 1.4 s 的映射重算」（30k 步 ≈ 11.8 小时）。据此 I-2 从「推测的性能风险」变成**已量化、影响最大的一项**。
- 问题清单见第 9 节，最高优先级 2 项（I-1、I-2），其余为中等/低风险与设计确认项。

---

## 1. 模块职责速览

| 目录/文件 | 职责 |
| --- | --- |
| `train.py` | CLI 编排：阶段选择、恢复检查点分派、写配置、调 stage1/归档/stage2 |
| `joints/trainer.py` | 阶段一输入校验、初始 PLY 准备、拼装子进程命令、manifest、子进程执行、帧产物检查 |
| `joints/stage1.py` | 薄 wrapper：解析恢复参数，用 `runpy` 执行本地训练副本，注入 checkpoint 工厂 |
| `joints/training_loop.py` | 原 DuoGS joints 训练副本（逐帧训练 + 恢复 hook） |
| `joints/joint_archive.py` / `joint_trajectory.py` | PLY 序列 → 冻结 CPU 分片归档；只读访问 + 参考图 + 有界缓存 |
| `joints/sequence.py`、`storage.py`、`resume.py` | 旧名称兼容适配（转发到现行实现） |
| `skins/trainer.py` | 阶段二训练循环、损失组合、优化器/日程、检查点 |
| `skins/initialization.py` | 多时刻播种（预算、owner、spacing、球内采样、属性继承） |
| `skins/temporal.py` | 共享 SH + 时间 opacity/duration/gate；`SkinSystem` 组合 |
| `skins/positions/local_anchor/` | 参考候选池 → 逐帧映射 → 有界 offset/rotation/scale 修正 + 正则 |
| `training_resume/` | 基类、格式识别、stage1/stage2 快照与恢复、RNG/CPU 状态工具 |
| `utils/` | 配置校验、原子 IO、数据/相机读取、几何、缓存、旧版导出 |
| `evaluation/` | 纯 CPU 诊断、轨迹/点云误差 |
| `evaluate.py` | 检查点加载、诊断/渲染/PLY/legacy 导出、指标 |

---

## 2. 端到端训练流程

```
python -m DualRep_Dual.train --config ... -s <dataset> -m <run> [--stage all|stage1|stage2|prepare] [--resume <ckpt>]
```

1. `load_config`：YAML `extends` 继承 + CLI 覆盖 + `Config.validate()`（跨字段约束）。
2. 若有 `--resume`：`read_resume` 只读头部识别 `format/version → stage`，用于决定跑哪些阶段（不在此做完整校验）。
3. 阶段矩阵：
   - `all`：joints → 归档 → **全新** skins（无 stage1 检查点时）；`all + stage1 检查点`：恢复 joints →（重建/复用）归档 → 全新 skins；`all + stage2 检查点`：只恢复 skins。
   - `stage1`：joints + 归档；`stage2`：加载归档 + skins；`prepare`：只用已有 joints PLY 目录建归档，不训练。
4. 写 `config.json` / `resume_config.json`（在训练器输出检查之前写入，见 README 已说明无统一防覆盖）。
5. 阶段一（子进程）→ 归档 `stage1/joints/` → 阶段二（当前进程，`load_joint_trajectory`）。

产物：`stage1/{manifest.json, checkpoints/latest.pt, track/ckt/point_cloud_<f>.ply, joints/{index.json, frames/frame_<f>.pt}}`、`stage2/{init_skins.pt, train_log.jsonl, checkpoints/step_XXXXXX.pt}`。

**成本量级（默认配置，F 帧）**：阶段一 ≈ `30000 + (F-1)×6000` 次迭代（`actor4_bass` 的 50 帧 ≈ 32.4 万次迭代，其中首帧 3 万）；阶段二固定 `train.iterations = 30000` 次迭代，每次渲染全部 ~12 万 skins。阶段一成本随帧数线性主导，这是理解整体耗时的关键。

---

## 3. 阶段一：joints 训练逻辑

### 3.1 启动与输入校验（`joints/trainer.py`）

- 已有 `stage1/track/ckt/` 非空且非 resume → 直接拒绝（防覆盖）。
- 标定格式判定：`calibration_format` 拒绝「同时有 `transforms.json` 与 COLMAP」的歧义；COLMAP 源若还带 `transforms.json` 直接报错（原版 reader 优先级问题）。
- `StreamingDataset(...).validate_images()`：所有帧 × 所有视角的图像存在性与尺寸校验。
- 初始 PLY 三级回退：`data.ply_path`/`points3d.ply` → COLMAP `points3D.bin/txt` 转换（写到 `stage1/initialization/`）→ 随机点（`allow_random_init`）；已有但非法的 PLY 直接报错，不静默替换。**这是好设计**。
- manifest 记录完整命令行、初始化来源与 sha256、`data` 配置、seed，并在阶段一启动前原子写入。
- 子进程隔离 + `CUDA_VISIBLE_DEVICES` 重映射；device 非 cuda 时显式报错（原版 joints 只能 CUDA）。
- 训练结束后逐帧检查 `point_cloud_<frame>.ply` 存在，再返回 `track/ckt`。

### 3.2 逐帧训练循环（`joints/training_loop.py:284-295`）

```
for frame_idx in range(frame_st, frame_ed, frame_step):
    if checkpoint and checkpoint.skip_frame(frame_idx): continue
    args.model_path = args.motion_folder
    train_joint_frame(..., is_start_frame=(frame_idx == frame_st), frame_idx, ...)
```

每帧内部（`train_joint_frame`）：

1. `GaussianModel(sh_degree)` → `Scene(..., dynamic_training=True, load_frame_id=frame, ply_path=初始PLY, stage=1, warpDQB)` → `training_setup_t1(opt)`（Adam + xyz 指数 LR）。
2. 非首帧把 `opt.iterations` 改为 `subseq_iters`（默认 6000）。
3. 若为恢复，`begin_frame` 恢复模型/优化器/相机栈/RNG 并返回续训 iteration。
4. 迭代循环：
   - `update_learning_rate`；每 1000 次 `oneupSHdegree()`；
   - 随机抽一个训练视角（无放回抽完再重填，即每个视角一轮内均匀），`render` 出 canonical 图；
   - **loss**：首帧 `(1-λ)·L1 + λ·(1-SSIM)`（λ=0.2）；后续帧仅 `L1`。再加 `joint_graph.compute_loss(...)`：`scaling`(权重 1.0, 阈值 5)、`isotropic`(0.002) 两帧都开；后续帧额外 `rigid`(0.05)；`regular`(保上一帧外观) 默认关闭（`LossParamsS1.regular_term=False`）。
   - 反传 → 无梯度区做日志/校验渲染/**首帧增密**/**首帧目标点数抽稀**/参数更新。
5. 帧末 `save_ply(ckt/point_cloud_<frame>.ply)`；首帧再 `graph_init(k=8)`；然后 `regular_term_setup(velocity_option=True)` 缓存本帧快照与速度供下一帧用；最后 `complete_frame` 写检查点。

### 3.3 首帧 vs 后续帧（关键差异）

| 行为 | 首帧 | 后续帧 |
| --- | --- | --- |
| 初始化 | 初始点云（PLY/COLMAP/随机） | **上一帧 PLY + 上一帧末端速度外推** |
| 迭代数 | `joints.iterations`（3 万） | `joints.subseq_iters`（6 千） |
| 图像损失 | L1 + DSSIM | 仅 L1 |
| 增密/剪枝 | 开（500→15000），4000 一次 opacity reset | 全关 |
| 目标点数控制 | 在 `iteration == 15000` 按 `points_num // joint_gs_num` 等步长抽稀 | 无（点数固定） |
| 可训练参数 | 全部 | 仅 xyz + rotation（opacity/scaling/features 梯度被 `lock_gradient` 清零） |
| 图结构 | 帧末 `graph_init` 建参考图与权重 | 沿用首帧图，只更新 `regular_*` 快照 |

这套「首帧建全量、后续帧只动几何」的设计，是后面归档「跨帧点数与属性恒定」契约成立的前提，逻辑是自洽的。

### 3.4 逐帧继承链（重要）

`scene/__init__.py:87-125`（原版代码，DualRep_Dual 未改）：stage=1 时

```
gaussians.load_ply(track/ckt/point_cloud_{frame-step}.ply)
gaussians._xyz += warpDQB.xyz_velocity      # 由 regular_term_setup 计算
```

也就是说 joints 的帧间传递是**「上一帧结果 + 上一帧运动速度」**，不是逐帧从首帧重训。速度项 `xyz_velocity` 在 `regular_term_setup(velocity_option=True)`（`utils/graph_utils.py:14-28`）里赋值为「本帧最终 xyz − 上一帧参考 xyz」。

**风险点（见 I-1）**：整段被裸 `try/except` 包住，任何异常都会打印一句日志后回落到 `create_from_pcd(初始点云)`。DualRep_Dual 侧没有对「本帧起点点数/属性是否等于上一帧」做断言，因此这类静默重置只会在最后归档时以「冻结属性/点数不一致」的形式暴露（若点数恰好相同甚至不会暴露）。

### 3.5 目标点数抽稀

`iteration == opt.densify_until_iter`（=15000）且首帧时：`prune_scale = N // joint_gs_num`，保留每第 `prune_scale` 个点 → 得到约 `ceil(N / prune_scale) ≈ joint_gs_num`。注意：

- 这是**按行号等步长采样**，不含任何几何/重要性判据（源码注释也明确说了）；对 15000 个点的空间分布影响是随机的。
- 仅在该 iteration 精确命中时执行；若把 `joints.iterations` 调到 <15000，则完全不会抽稀（点数停留在增密后的量级），这会影响阶段二 seeds 的 owner 均匀性与显存，但配置校验不会提醒。

### 3.6 检查点与恢复（`training_resume/joint_resume.py`）

- 内容：GS 全部参数 + `GaussianModel.capture()`（含 `optimizer.state_dict()`、`max_radii2D`、`xyz_gradient_accum`、`denom`、`active_sh_degree`、`spatial_lr_scale`）、`graph`/`warp` 的 `__dict__`、相机名顺序与未消费采样栈、`pipe`、`frame/phase/iteration/ema`、四路 RNG、已完成帧列表（含每帧 PLY 的 sha256）、以及 `argument/code/data/initial_ply/torch_version` 签名。
- 签名：`SIGNATURE_INPUTS` 含 `training_loop.py`、`stage1.py`、`trainer.py`、`scene/*`、`utils/*`、`gaussian_renderer` 等 20 个文件 → **任何一处源码改动都会让旧检查点不可续**（有意为之，但重构代价大，值得知晓）。
- 边界：`frame_complete` 时在「下一个 Scene 构造前」恢复 RNG（因为 Scene 构造会消耗 RNG 洗相机）；`in_frame` 时在「Scene 构造后」恢复模型/相机栈/RNG。这个顺序是对的，测试也专门覆盖了（`test_stage1_resume.py`）。
- 每个帧起点会额外写一次 `iteration=0` 的 `in_frame` 快照；`latest.pt` 单文件、原子替换，无历史版本。

---

## 4. 阶段交接：冻结归档

`build_joint_archive`（`joint_archive.py`）：

- 先要求所有帧 PLY 存在 → 逐帧 `read_gaussian_ply` → 强制 `ids` 完全一致、SH 布局一致、`features/log_scales/opacity_logits` 在 `atol=2e-5` 内一致（这是「冻结属性」契约的落地点）→ 逐帧原子写分片并记录 `sha256` 与源 PLY `sha256` → **最后**才提交 `index.json`。
- 目标目录已有内容时：默认 `error`；resume 用 `reuse_or_rebuild`，会先验完整性再比配置与源 PLY hash，一致则复用，否则只允许覆盖自己拥有的分片名，未知内容一律拒绝。
- 时间定义 `(frame - frames[0]) / fps`，使用原始帧号与原始 fps，跳帧不额外除 `frame_step`（README 已说明）。

这一段实现质量不错，是整条链路里最「工程化」的部分。唯一遗留：`fps` 完全来自配置，未与数据做任何交叉校验（见 I-14）。

---

## 5. 阶段二：skins 训练逻辑

### 5.1 输入校验与模型构造（`skins/trainer.py:104-152`）

1. 设备必须 CUDA（DuoGS rasterizer 依赖），`set_device` 后再惰性导入 `gaussian_renderer`。
2. `stage2/` 非空且非 resume → 拒绝。
3. `validate_joint_input`：`verify_integrity()` + 帧/fps 与配置一致 + 逐帧加载校验 SH 布局与冻结属性（等价于把整份归档读一遍）。
4. `StreamingDataset(..., image_cache_views)` + `validate_images()`（再开一遍所有图）。
5. `seed_rng(seed)` → 新建 `SkinSystem`（或从检查点重建）→ `make_optimizers` → 恢复 optimizer/scheduler → 建 `output/` → 可选 LPIPS → **最后**恢复 RNG（注释明确：避免 LPIPS 构造消耗 RNG）。
6. 全新训练额外写 `stage2/init_skins.pt`（step=0 的完整状态）。

### 5.2 初始化（`skins/initialization.py`）

先区分四个容易混淆的「帧」概念，避免把 `init_skins.pt` 当成参考帧：

| 名字 | 含义 |
| --- | --- |
| `stage2/init_skins.pt` | **训练前的 step-0 完整快照**（模型 + optimizer + scheduler + RNG），不对应任何单帧 |
| 播种帧 | `frames[::keyframe_stride]`（强制含最后一帧），seed 在这里产生 |
| `ref_frames` | 每个 seed 自己的**参考帧**（它来自哪个播种帧），映射时用它把候选搬到当前帧 |
| `sequence.graph()` 的邻居 ID | 取自带归档**首帧**的 cKDTree k 近邻，与上面两个「帧」是两回事 |

在一个共享预算上做「多时刻播种」：

- **播种帧与每帧预算**：`count_i = budget // n + [i < budget % n]`，均分、余数给前面的帧；`budget < len(frames)` 直接报错。`count` 是**每帧**的种子数，不是总量。
- **owner 采样**：`owner = concat([randperm(N) for _ in range(ceil(count/N))])[:count]`——对全部关节做 `ceil(count/N)` 次独立随机排列，拼接后取前 `count` 个。
  - `count ≤ N`：一次排列的前缀 → 该帧 owner 互不重复（随机子集）；
  - `count > N`：第一轮覆盖全部关节，再从新排列继续取 → 每个关节至少 1 个，其中 `count mod N` 个拿到 2 个（需要更多轮时依次递增）；
  - 随机性来自 `torch.Generator(cpu).manual_seed(config.train.seed)`，**与训练用的全局 RNG 相互独立**；同 seed 同输入可复现，但 generator 跨帧共享，所以第 i 帧的结果取决于前面帧已消耗的排列次数。
- **spacing（局部尺度）**：邻居 ID 来自 `sequence.graph()`（归档**首帧**上 cKDTree 的 `joints.graph_k` 近邻，且 ≤ N−1），但**距离在该 seed 自己的帧上量取**：

  `s_j = median_{i ∈ Nbr(j)} || x_j^(t) − x_i^(t) ||`（再 `clamp_min(1e-5)`）；`k=0`（单关节）时退化为 `mean(exp(log_scales))`。

  用中位数而不是均值，是为了对个别远/异常邻居稳健。这个 `s_j` 随后是**所有空间阈值的单位**：播种球半径 `seed_radius·s`、offset 上限 `offset_radius·s`、候选过滤 `support_radius·s` 与 `max_blend_drift·s`、权重带宽 `weight_radius·s`。每个 seed 继承其 owner 的 `s`。
- **位置**：`x0 = x_owner + u · r^(1/3) · seed_radius · s`（`u` 为单位随机方向、`r~U(0,1)`）；`r^(1/3)` 保证球内体积密度均匀，而不是半径均匀。
- **属性**：旋转/opacity 继承 owner；SH 继承可用的 `(sh_degree+1)²` 通道、不足补零；scale 逐轴取 `min(owner scale, s) · scale_factor`。
- **时间**：`times = t(播种帧)`（秒），与 `owners`/`ref_frames` 一起作为策略私有上下文固定下来。

seed 的这些属性在 `LocalAnchor` 里**不是可训练参数**，只是构造状态；可训练的是 offset/scale/rotation 与共享外观。

### 5.3 时域外观（`skins/temporal.py`）

- 参数：`sh_dc`、`sh_rest`、`opacity`、`times`、`durations`、`gates`（全部按 seed 一份，全序列共享）。
- `sigma()`：`max_duration` 有界时 `max_duration/6 × sigmoid(η)`（上限 ≈0.1667 s），无界时 `exp(η)`。
- `temporal_opacity(t) = g + (1-g)·exp(-0.5((t-t_i)/σ_i)²)`，`g = sigmoid(20·gate)`，初始 gate=−1 → `g≈2e-9`，即初始纯局部时间支撑，由 `gate` 正则逐步学出持久可见性。这是 FTGS++ 思路的合理复现。
- `project_parameters()` 每次 step 后把 `times` 夹到 `[0, max_time]`、`durations` 夹到安全区间（`no_grad` 原地操作，对 leaf 参数安全）。

### 5.4 空间策略 `local_anchor`（`positions/local_anchor/`）

先区分四件事，避免把「映射」误当成被优化的参数：

| 组成 | 是否可训练 | 作用 |
| --- | --- | --- |
| 映射 `mapping.py` | **否**（`@torch.no_grad()`，只由冻结 joints 决定） | 每帧给出候选、k 近邻、权重、base 位置与基旋转 |
| 修正 `offset` / `rotation` / `scale` | **是**（各 3 维/seed） | 在映射的 base 上做有界细节修正 |
| 正则 `local` / `shape` / `temporal` | — | 只约束上面三组修正参数，不作用于映射 |
| 优化 | — | Adam + 分组 lr + 指数衰减 + warmup 冻结 |

**① 映射（冻结、无参数）**

- 候选池构造时一次算好：每个 owner 在**首帧参考图**（首帧 cKDTree 的 `joints.graph_k` 近邻）上做 `candidate_hops`(=2) 跳 BFS 扩展，即取**图上距离 ≤2** 的邻域；去掉 owner 后按「首帧到 owner 的欧氏距离」排序取前 `candidate_limit−1`(=63) 个，池首固定放 owner（池 ≤64）。注意截断依据是首帧距离而非跳数，且池对同一 owner 的所有 seed 共享。
- 逐帧对每个 seed 把候选从各自的参考帧刚体搬运到当前帧：`x_i^(t) = x_i^(t_cur) + (R_cur R_ref^T)(x0 − x_i^(t_ref))`，以 **owner 的搬运结果**作为 query；过滤 `||x_i^(t) − query|| ≤ support_radius·s` 且搬运漂移 `≤ max_blend_drift·s`，owner 恒有效。
- 选 k（`k=8`，且只能从候选池里选）：`dynamic`(A) 按**到 query 的当前帧距离**取前 k；`fixed`(A0) 按**参考帧距离**取固定 ID。两种模式受同一个参考帧候选池约束，区别只在「邻居成员是否随帧变化」。
- 权重与混合：`w_i ∝ exp(−(d_i/(weight_radius·s))²)`，`d_i` **始终取当前帧距离**（fixed 模式也一样），无效候选权重置 0 后归一化；`base = Σ w_i x_i^(t)`；若 `||base − query|| > max_blend_drift·s` 则**回落为 owner 单项**并记录 fallback。
- 基旋转：`R_base = project_SO3(Σ w_i rel_i) · R_seed_ref`——先对 3×3 相对旋转做加权线性混合，再 SVD 投影回 SO(3)，避免非正交。

映射只负责「位置 + 基旋转」：`baseline` 是邻域搬运的加权平均，`q_base` 是相对旋转的加权平均（矩阵混合后投影）；**尺度不参与混合**，`scales` 的 base 是播种时继承的 `base_log_scales`（逐帧不变），只有 `κ` 修正会改变它。另外 `T` 用的是**未投影**的 `R̄`（位置修正与姿态用了略微不同的矩阵；小形变下是二阶差，大形变时可考虑让 `T` 也乘投影后的 `B`）。

**② 修正（真正被训练的空间参数）**

每组修正只有 9 个标量/seed，且**与时间无关**：`o/φ/κ` 全序列共享，时变性来自映射的 `T(t)`、`q_base(t)`、`baseline(t)`——所以参数是 O(n) 而不是 O(nT)。

- `δ = (radius/√3) · tanh(offset)`，`radius = offset_radius·s` → 逐轴 ≤ `radius/√3`、范数 ≤ `radius`；
- `residual = T · δ`，`T = (Σ w_i rel_i) · R_owner_ref`（把 owner 局部增量搬到当前世界系）；
- `xyz = baseline + residual`（`baseline` 即 ① 的混合位置）；
- `q = normalize(q_base ⊗ quat(α))`，`α = tanh(rotation) · radians(15)/√3` → 合转角 ≤ 15°（四元数由 `rotation_vector_quaternion` 构造，`sinc` 形式在 0 附近数值稳定）；
- `scales = exp(base_log_scales + max_log_scale · tanh(scale))` → 逐轴乘性因子 ∈ `[e^−0.693, e^0.693] = [0.5, 2]`；
- 同时记录 `local_residual = R_owner_ref^T · residual`：把 residual 换到 owner 参考朝向下的**固定基**，供 temporal 正则跨帧比较。
- 一致性：在 seed 自己的参考帧上 `rel_i = I`、`transported_i ≡ x0` ⇒ `baseline = x0`；且 `o = φ = κ = 0` 时 `δ = 0`、`q = q_base`、`scales` 为继承值，即**评估结果精确还原初始化**。这正是「映射负责刚性搬运、修正只做有界细节」的直接体现。

**③ 正则（约束修正参数，不约束映射）**

- `position/local = mean_j Σ_axis (tanh(offset)/√3)²`；
- `position/shape = mean(tanh(scale)²) + mean_j Σ_axis (tanh(rotation)/√3)²`；
- `position/temporal = mean_j || local_residual_j(t) − local_residual_j(t_nbr) ||²`，邻居帧取 `frames[index−1]`（首帧取 `frames[1]`）；
- 权重来自 `skins.position.loss_weights`（默认各 0.001），在策略内已乘好且 key 带 `position/` 前缀，训练器的 `weighted_loss` 不再二次加权。

**④ 优化**：三组各有 lr（offset 0.01 / rotation 0.001 / scale 0.005），`Adam(eps=1e-15)`；位置组 lr 按 `exp(log(final_lr_ratio)·step/iterations)` 衰减到初值的 1%；`warmup_steps` 内位置梯度置 None（Adam 跳过），外观/时间照常学习。

注意：映射每帧重算的代价正是 I-2 量化的那 1.4 s/步，属于数据准备开销，与本节的参数优化无关。

### 5.5 优化器与学习率（`skins/trainer.py:47-63`）

- 参数组：`position.{offset,rotation,scale}`（来自策略）+ `appearance.{sh_dc,sh_rest,opacity,times,durations,gates}`；`Adam(eps=1e-15)`。
- 日程：位置组按 `exp(log(final_lr_ratio)·min(step/iterations,1))` 指数衰减（默认末值为初值 1%），外观/时间组恒定；用 `LambdaLR` 每步推进。

单步优化的目标函数（默认权重代入；`θ` 为全序列共享参数）：

```text
L = 0.8·L1 + 0.2·(1−SSIM) + w_perc·LPIPS
  + 0.001·mean_j[σ(opacity_j)·τ_j(t)]      # τ 已 detach
  + 0.001·mean_j[S_j] + 0.001·mean_j[1−g_j]
  + 0.001·R_local + 0.001·R_shape + 0.001·R_temporal

R_local    = mean_j Σ_a (tanh(o_ja)/√3)²
R_shape    = mean_{j,a}(tanh(κ_ja)²) + mean_j Σ_a (tanh(φ_ja)/√3)²
R_temporal = mean_j ||λ_j(t) − λ_j(t_nbr)||²
```

更新规则：

```text
θ ← θ − η_g(step) · m̂/(√v̂ + ε)                    # Adam, ε=1e-15
η_g(step) = η_g,0 · exp(log(final_lr_ratio)·min(step/T,1))   # 仅 position.* 组
η_g(step) = η_g,0                                            # appearance.* 组
step ≤ warmup_steps: position.* 的梯度置 None（Adam 跳过该组）
```

梯度只沿「修正参数 → δ/q/S → 渲染」这一条路径回流：映射的 `w_ji`、`baseline`、`T_j`、`q_base` 都是 `no_grad` 产生的常量，不接收梯度。

### 5.6 单步训练循环（`skins/trainer.py:158-206`）

```
for iteration in range(start+1, iterations+1):
    随机帧 frame、随机视角 name → StreamingDataset.camera(frame, name, device)
    model.at(frame, traj, sh_degree=min((iter-1)//1000, 3)) → GaussianView → render
    loss = l1*L1 + ssim*(1-SSIM) [+ perceptual*LPIPS]
         + opacity*w(opacity)
         + position/local + position/shape + position/temporal
    backward；若 iteration <= warmup_steps → 位置参数 grad=None
    optimizer.step(); scheduler.step(); appearance.project_parameters()
    每 log_every 写 train_log.jsonl；每 checkpoint_every 先 verify_integrity 再存完整状态
```

要点：

- 监督信号是**单帧单视角**，随机均匀采样，无分层/加权；每步都重新 `evaluate` 全部 12 万 skins（`sh_degree` 按 1000 步递增）。
- warmup 内位置参数被跳过（Adam 因 grad=None 不更新、也不产生动量），外观/时间继续学。
- 检查点含：策略 ID/版本/构造状态/`state_dict`、外观 `state_dict`、优化器、调度器、RNG、`training_signature`（data+skins+train，去掉 device/log/checkpoint 间隔）、`source_index_hash`（归档 index 的 sha256）。

### 5.7 阶段二恢复

- `load_training_model` → 校验头/来源哈希/配置签名/step 范围 → 用**检查点里的 config** 重建策略与外观 → `strict=True` 加载；随后用**当前 config** 重建 optimizer/scheduler 再加载其状态（param group 顺序由 `named_parameters()` 决定，可复现）。
- 不支持「只有模型没有优化器」的续训（`require_training` 显式拒绝），`load_model` 仅用于评估。
- 没有 `latest.pt` 别名，续训需自行选择最新的 `step_XXXXXX.pt`。

### 5.8 附录：候选池为什么是「首帧 BFS 两跳」

「首帧 BFS 两跳」拆成三个词：

| 词 | 含义 |
| --- | --- |
| **首帧** | 邻接图建在归档的**第一帧**上。`FrozenJointTrajectory.graph()` 用 `cKDTree` 对 `frames[0]` 的关节位置求 `k = min(graph_k, N−1)` 近邻，得到 `(N, k)` 的邻接表；这份图之后不再重建 |
| **BFS** | 以 owner 为起点、沿这张邻接表**逐层向外**扩展（实现上是两层集合展开 + 集合差去重，不是带队列的通用最短路） |
| **两跳** | `candidate_hops = 2`，即扩展两层：第 1 跳 = owner 的 `k` 个近邻；第 2 跳 = 这些近邻各自的 `k` 个近邻（去掉已在池中的） |

代码（`positions/local_anchor/mapping.py:33-40`）：

```python
pool, frontier = {owner}, {owner}
for _ in range(config.candidate_hops):                      # 2 次
    frontier = set(graph[list(frontier)].reshape(-1).tolist()) - pool
    pool.update(frontier)
pool.discard(owner)
ordered = sorted(pool, key=lambda j: norm(origin[j] - origin[owner]))   # 首帧欧氏距离
self.pools[owner] = [owner] + ordered[:candidate_limit - 1]             # 63 个
```

图形化（`graph_k = 8`）：

```text
owner ──1跳──▶ 最多 8 个近邻
  │                │
  │             ──2跳──▶ 每个近邻最多 8 个 → 最多 64 个新节点
  ▼
池 = {owner} ∪ 1跳 ∪ 2跳        （去重后最多 1 + 8 + 64 = 73）
  → 去掉 owner → 按「首帧到 owner 的距离」排序 → 取前 63 → 再把 owner 放回首位
  → 最终 ≤64 个候选
```

要点：

1. **等价于「图上距离 ≤ 2」的节点集合**。图是有向的（每个点只指向自己的 `k` 近邻），严格说是沿出边 2 跳；由于 kNN 近似对称，实际效果接近无向两跳邻域。
2. **截断用的是首帧欧氏距离，不是跳数**。最终 63 个是「两跳邻域里离 owner 最近的那批」；默认参数下两跳最多 72 个，截断会真正生效（`graph_k=3` 的测试配置只有 1+3+9=13 个，不会截断）。
3. **排序/截断只在构造时做一次**，池对同一 owner 的所有 seed 共享；每帧只是在这个固定池里重新算距离、选 `k`、算权重。
4. **为什么是 2 跳**：1 跳只有 8 个候选，形变一大就没有备选；2 跳把池扩到几十个，让动态邻居有腾挪空间。而池大小直接决定每帧成本——`candidate_limit=64` 正是 I-2 里 1.7 s/帧的主要因子（近似线性），所以这是「鲁棒性 ↔ 速度」的旋钮。
5. **边界情况**：`N−1 < graph_k` 时 k 自动变小；单关节（`k=0`）时图为空，池退化为 `[owner]`，映射等价于纯 owner 驱动。

两点容易误解的地方：

- **为什么用首帧建图，而不是每帧重建**：joints 的行身份跨帧恒定（归档强制 `ids == arange(N)`），所以首帧上「谁的邻居是谁」这张关系表在整个序列都有效；每帧重建 kNN 会让候选池随帧漂移，`w_ji`/`T_j` 失去跨帧一致性，`R_temporal` 也失去意义。代价是物体发生大幅拓扑变化（如手臂从躯干旁移开）时首帧邻域可能不再「近」，由两跳宽度、`support_radius`/`max_blend_drift` 过滤和 owner 兜底共同吸收。
- **一跳/两跳与局部间距的量级对齐**：`graph_k=8` 时一跳邻域半径约为 `1×s`（局部关节间距），两跳约 `2–3×s`；而过滤阈值是 `support_radius·s = 3s`。即**两跳邻域恰好铺满允许混合的空间范围**；若只做一跳，候选数太少，动态选择几乎没有备选。

因此这几个参数是一组的，改一个就要重新检查另外两个：

```text
graph_k=8 ──决定邻域密度──▶ candidate_hops=2 ──决定池覆盖半径(≈2~3s)──▶ candidate_limit=64 ──决定每帧成本
                                          support_radius=3s ──决定过滤范围（与池覆盖对齐）
```

这也是 I-2 建议「先动 `candidate_limit` 做耗时对照」的原因：它只影响成本与备选丰富度，不改变空间语义。

---

## 6. 评估/导出（简要）

`evaluate.py` 先用归档 + `load_model` 重建模型（CPU 可跑诊断与 PLY 导出，CUDA 才渲染），逐帧输出 `time_diagnostics`（时间 alpha 统计，明确标注不是可见性/贡献量）、策略 `diagnostics`、可选 PSNR/SSIM/LPIPS、可选 legacy 导出。整体与训练解耦得好，`--source` 支持数据搬家后评估（但 train 无此能力，见 I-10）。

---

## 7. 配置与一致性

- `Config.validate()` 覆盖类型、有限性、帧范围、格式、SH 度数、sigma 与 max_duration 关系、loss 非负、`relocation` 必须 false 等，比较严格。
- 两个「隐式耦合」值得注意（详见 I-3、I-4）：joints 的 `--sh_degree` 取自 `skins.sh_degree`；`joints.graph_k` 与阶段一训练图固定的 `k=8` 不是同一个 k。
- `train.losses` / `train.lrs` 的 key 集合必须与 `TrainConfig` 默认完全一致，但不会与 `TemporalAppearance` 的实际参数名交叉校验（新增参数会变成运行时 KeyError）。
- `skins.position` 在 `load_config` 阶段不做校验（实测见 §8.5），拼写/取值错误要等阶段二构造策略时才暴露（I-18）。

---

## 8. 实证确认记录（2026-11-19 补充）

环境：`.venv`，Python 3.12.15，torch 2.7.0+cu128（`cuda_available=True`），Windows。

### 8.1 合成测试

```text
.\.venv\Scripts\python.exe -m DualRep_Dual.tests
Ran 57 tests in 6.102s
OK
```

与文档声称的「57 项 CPU 合成检查」一致。测试入口 `DualRep_Dual/tests/__main__.py` 固定把 `torch.optim.Adam.step`、`DualRep_Dual.skins.trainer.train_skins` 和阶段一子进程替换为禁止调用，所以这次运行没有执行任何参数更新或训练。

> 环境注意（不是代码问题）：在 DSH 的沙箱受限令牌下跑这套测试时，`tempfile` 在临时目录创建/清理阶段报 `WinError 5`，57 项会全部被记成 `PermissionError`（首次运行 `errors=100`）。原因在临时目录权限，与 DualRep_Dual 无关；普通终端不会出现。

### 8.2 CLI 与阶段矩阵核对

| 检查项 | 实测结果 | 对应结论 |
| --- | --- | --- |
| `--dry-run` 是否创建输出目录 | `Test-Path output\_dryrun_probe` = False | 预览无副作用 |
| joints 命令中的 `--sh_degree` | `--sh_degree 3`，而该值只存在于 `config.skins.sh_degree` | **证实 I-3**：阶段一的 SH 度数完全由阶段二配置决定 |
| `--stage stage2` 的 `joint_training_command` | `null` | 与 README 一致 |
| `--stage prepare --joints ...` | `ValueError: --joints is only used by stage2` | 入口互斥检查生效 |
| `--motion-folder` 配 `--stage all` | `ValueError: --motion-folder is only used by prepare` | 同上 |
| 默认归档路径 | `<run>/stage1/joints`，`data.frames = 0..50` | 帧语义与 README 一致 |

代码侧另核对：`joints/training_loop.py:190` 的 `graph_init(..., k=8)` 与 `joints.graph_k`（仅写入归档 index）确为两个独立参数 → 证实 I-4。

### 8.3 合成基准（[bench_mapping.py](../../DualRep_Dual/tests/bench_mapping.py)）

规模：15000 joints、120000 seeds、SH=16、`k=8`、`candidate_limit=64`、`query_chunk=4096`、3 帧；纯 CPU，不建优化器、不做参数更新。

| 指标 | 实测 |
| --- | --- |
| 单帧 mapping 冷构建 | 1.70 / 1.71 / 1.71 s（两次运行差异 <2%） |
| 随机帧 + 容量 1 缓存下的平均每步 | **1.42 s**（12 次中命中 2 次） |
| 单帧 mapping 张量占用 | 22.5 MB |
| 120k seeds 检查点（参数 + buffer + Adam 动量 + seeds 构造状态） | **113.5 MB / 份** |
| 单图解码 + LANCZOS 缩放（1600×1200） | 31.0 ms（res=1）/ 44.9 ms（res=2） |
| 归档完整性校验（10 帧 34.9 MB，折算 50 帧约 175 MB） | `verify_integrity` 0.026 s（折算 ≈0.13 s）；全量顺序读 0.052 s（折算 ≈0.26 s） |

**推论（关键）**：阶段二默认 `mapping_cache_frames=1` + 均匀随机帧，50 帧时命中率约 2%，几乎每步都要付约 1.7 s 重算；30k 步 ≈ **11.8 小时**纯 CPU 开销。相比之下图像解码只有 30–45 ms/步（30k 步合计约 15–23 分钟），是次要项。GPU 渲染未测，但按量级判断会被这 1.7 s 淹没。

顺带纠正一处：归档校验与首次全量读取都很便宜（≈0.13 s / ≈0.26 s），所以 I-5 由「中」下调为「低」——真正吃时间的是映射重算，不是完整性哈希。

由此修正最初的建议：把缓存容量提到 8 帧只有约 16% 命中率（收益不足），缓存全部 50 帧需约 1.1 GB 内存；更彻底的做法是**按帧预计算映射并落盘/预载**，或降低 `candidate_limit`（64 是主要成本因子）。

脚本按项目测试约定放在 `DualRep_Dual/tests/`（2026-11-19 迁移，见 implementation_v1.md 的 V1-C024），运行方式 `python -m DualRep_Dual.tests.bench_mapping`。

### 8.4 仍未覆盖

- 真实训练、CUDA rasterizer、显存占用、收敛质量与最终指标。
- I-1 的静默回落无法在无真实 joints 序列/GPU 的条件下复现，仍为代码阅读结论（`scene/__init__.py:121` 的裸 `except:` 与 `:125` 的 `create_from_pcd` 已逐行核对）。
- 阶段一/阶段二的端到端中断恢复（需要真实检查点与同环境重跑）。

### 8.5 配置校验边界的实测

| 用例 | 结果 |
| --- | --- |
| `joints.subseq_iters = 0` | 拒绝：`Joint/initialization counts and scales must be positive` |
| `joints.<未知字段>` | 拒绝：`Unknown configuration field` |
| `train.losses` 多出 key | 拒绝：`Unknown configuration field: foo`（在 merge 阶段就报错） |
| `train.relocation = true` | 拒绝：`v1 requires relocation=false ...` |
| `skins.position.<未知键>` | **`load_config` 接受**，直到 `LocalAnchorConfig.from_options` 才报 `Unknown configuration field` |
| `skins.position.neighbor_mode = "dynmaic"` | 同上：构造策略时才报 `neighbor_mode must be dynamic or fixed` |
| `skins.position.candidate_limit < k` | 同上：构造策略时才报 `Candidate pool must contain at least k entries` |

前四条证实了 I-12（`subseq_iters` 不允许为 0，故 `training_loop` 的 else 分支不可达）与 §7 的「key 集合精确匹配」。后三条说明：**策略私有配置的拼写/取值错误不会在入口或 `--dry-run` 阶段暴露**，要等阶段二 `build_system` 构造策略时（即阶段一训练结束之后）才报错 → 新增 I-18。

---

## 9. 问题与风险清单

> 等级：高＝会静默影响结果或显著浪费机时；中＝影响效率/可维护性/实验可信度；低＝整洁性或健壮性；「确认」＝设计意图待你判断。

| 编号 | 等级 | 位置 | 问题 | 影响 / 建议 |
| --- | --- | --- | --- | --- |
| I-1 | 高 | `scene/__init__.py:87-125`（DualRep_Dual 调用点 `joints/training_loop.py:71`） | 阶段一逐帧继承被裸 `try/except` 包裹，PLY 缺失/点数不符/SH 断言失败等都会**静默回落到初始点云**重训该帧 | 错误最迟在归档阶段才以「冻结属性/点数不一致」暴露（点数恰好相同则完全不暴露），可能白跑数小时；建议在 DualRep_Dual 侧加「本帧起点点数 == 上一帧点数、起点属性 == 上一帧属性」的显式断言或日志，别依赖原版 fallback |
| I-2 | 高 | `skins/trainer.py:160-162`、`memory.mapping_cache_frames=1`、`image_cache_views=0` | 每步随机帧 + 映射缓存只有 1 帧 → 几乎每步都要为 12 万 seeds × ≤64 候选**重算整帧映射**（chunked numpy）；`image_cache_views=0` 使每步重新解码一张图 | **已实测（§8.3）**：单帧映射 ≈1.7 s，随机帧命中 2/12，平均 1.42 s/步 → 30k 步 ≈11.8 小时；图像解码仅 31–45 ms/步，属次要项。建议按帧预计算映射并持久化（或容量=帧数，22.5 MB/帧），并单独评估把 `candidate_limit` 从 64 下调 |
| I-3 | 中 | `joints/trainer.py:41` | joints 的 `--sh_degree` 取自 `config.skins.sh_degree`（dry-run 实测命令里为 `--sh_degree 3`，见 §8.2） | 改阶段二 SH 度数会改变阶段一结果；且 `gaussian_model.load_ply` 有 `assert len(extra_f_names)==3*(max_sh_degree+1)²-3`，改配置后旧 PLY 会断言失败（中断恢复/复用归档易踩）。建议给 joints/数据侧独立的 sh_degree 或在配置里显式注明耦合 |
| I-4 | 中 | `joints/training_loop.py:190` vs `utils/config.py:36` | 阶段一训练图 `graph_init(..., k=8)` **硬编码**；`joints.graph_k` 只写入归档 index 并供阶段二 cKDTree 参考图使用 | 两个 k 同名不同义：调 `joints.graph_k` 不会改变阶段一的 rigid/regular 约束图，做 A/B 时容易误判变量已生效。建议或统一、或改名（如 `skins.graph_k`） |
| I-5 | 低 | `skins/trainer.py:211`（`FrozenJointTrajectory.verify_integrity`） | 每个阶段二检查点前都对**整份归档**（index + 所有帧分片）重新 sha256；启动时 `validate_joint_input` 又全量读一遍 | **已实测（§8.3）**：50 帧归档约 175 MB，`verify_integrity` ≈0.13 s/次（30 次共约 4 s），全量读 ≈0.26 s —— 开销可忽略，原「中」的判断下调为「低」。只有归档规模数量级增长时才需要改成只验 index |
| I-6 | 中 | `skins/trainer.py:194-206` | 阶段二没有任何训练中验证：不采样 PSNR/SSIM、不存渲染快照，日志只有随机单视角 loss 与显存 | 随机单视角 loss 噪声大、无法判断收敛与过拟合；阶段一至少还有 `test_iterations` 渲染。建议复用 `evaluate.py` 的渲染路径做每隔 N 步的 holdout 抽样 |
| I-7 | 中 | `skins/trainer.py:55-63` + `186-191` | warmup 期间位置参数被跳过，但 `scheduler.step()` 每步照常推进 → 位置组 LR 在 warmup 期间已经衰减 | 默认 500/30000 只损失约 7%，但把 `warmup_steps` 调大（如 5000）时位置组会带着 ~0.63 倍的 LR 才开始更新，与「warmup 后按初始 LR 起步」的直觉不符。建议位置组 lambda 改为 `max(0, (step-warmup)/(iterations-warmup))` |
| I-8 | 确认 | `skins/trainer.py:90-92` | `terms["scale"] = state.scales.mean()` 惩罚的是**绝对尺度**（不是相对 seeds 的偏差）；`terms["opacity"]` 直接压 opacity | 两者都会单向压缩高斯/透明度，可能与重建质量（细节/模糊）冲突；`position/shape` 已单独惩罚相对偏差。需确认是否就是 FTGS++ 的原始意图 |
| I-9 | 中 | `joints/training_loop.py:102-103` | 每帧新建 `GaussianModel`，`active_sh_degree` 从 0 开始 → **后续帧前 1000 次左右迭代只用 DC 渲染**，每帧重新 ramp | 继承自原版；副作用是每帧最初的几何优化在一个「低 SH」的损失景观里进行。若认为影响收敛，可对后续帧直接设 `active_sh_degree = max` |
| I-10 | 中 | `joint_resume.py:44-62`、`skin_resume.py:37-41` | `dataset_stamp` 用图片的 `size + mtime_ns`；`training_signature` 含 `data.source_path` | 数据搬家、重新拷贝、甚至 touch 文件后旧检查点都无法续训（`evaluate` 有 `--source`，train 没有）。建议对图片用内容 hash（或可选宽松模式）+ 给 train 增加 `--source` 覆盖 |
| I-11 | 低 | `train.py:56-57` | `--stage all --resume <stage1>` 时 `run_skins` 恒为真，即使 `stage2/` 已有结果也会先把 joints 跑完再抛 `FileExistsError` | 浪费机时；建议入口处先做 stage2 目录检查 |
| I-12 | 低 | `joints/training_loop.py:86` | `subseq_iters if subseq_iters else (opt.iterations // 2)` 的 else 分支不可达（`Config.validate` 要求 `subseq_iters > 0`） | 死代码，建议删掉或允许 0 表示「一半」并写入校验 |
| I-13 | 已确认 | `skins/positions/local_anchor/checks.py` | 生产包内放 `unittest` 文件并 `import DualRep_Dual.tests.support` | 用户确认为**有意设计**：策略私有检查随策略目录走，`tests/test_local_anchor.py` 只做转发，策略 manifest 的 `owned_paths` 同此定义；无生产导入，不影响运行。若以后要迁到 `tests/`，需同时调整 manifest 与 `.gitignore` 跟踪策略 |
| I-14 | 低 | `joint_archive.py:11`、`utils/config.py:16` | `fps` 完全由配置提供，未与数据/标定做任何交叉校验，但它是两阶段**时间语义（秒）**的唯一来源 | 若数据集实际 fps 与配置不符，`times/sigma` 全错但不会报错；建议在 README/配置里强调，或从抽取清单里读 fps |
| I-15 | 低 | `joint_resume.py:230`、`skin_resume.py:47-66` | 阶段一每帧起点都写一次 `in_frame` 快照（I/O）；阶段二检查点把 seeds 构造状态（12 万×61 floats）也存进去 | 阶段二单个检查点**实测 113.5 MB**（§8.3），每 1000 步一份 → 30k 步约 3.4 GB。建议确认磁盘预算，或把握手时不变的 seeds 构造状态改为只存一次（另存 `seeds.pt` 并在检查点里引用） |
| I-16 | 低 | `joints/training_loop.py:93-95` | `tqdm(range(first_iter, iterations), initial=first_iter, total=iterations)` 与实际 `range(first_iter, iterations+1)` 差一 | 纯显示偏差 |
| I-17 | 低 | `joints/training_loop.py:241` | 校验渲染迭代默认 `[15000, 30000]`；后续帧只有 6000 次迭代 → 实际只有首帧末触发一次验证 | 与 I-6 呼应：两阶段的训练中监控都偏弱 |
| I-18 | 低 | `utils/config.py:134-135`、`train.py`、`skins/positions/factory.py` | `skins.position` 被当作不透明字典，只在阶段二 `build_system` 时由策略校验；入口和 `--dry-run` 都不实例化策略（§8.5 实测） | 配置拼写/取值错误（`neighbor_mode` 拼错、`candidate_limit < k` 等）要等**阶段一训练跑完**才报错，代价可能是数小时；建议入口在 `--dry-run` 与 stage2 启动前各做一次 `from_options` 级别的策略配置校验（不构造模型） |
| I-19 | 中 | `skins/initialization.py:14-16`、`skins/temporal.py:48-53` | `times` 只在播种帧取值；非播种帧的 skins 靠映射驱动、时间上靠 `temporal_opacity` 的局部支撑覆盖，`keyframe_stride > 1` 时两播种帧之间可能出现时间覆盖空洞 | 默认 `keyframe_stride=1`（每帧都播种）不触发。30fps、`sigma_init=0.1s` 时中点衰减为 `exp(−0.5(Δt/σ)²)`，`stride ≥ 8`（Δt≈0.117 s）中点已掉到 ≈0.5 以下，训练早期会偏暗/漏细节；`gates` 可部分补偿但需要时间。建议 stride 保持 ≤4，或同步增大 `sigma_init`/`max_duration` |

---

## 10. 建议的优先处理顺序

1. **I-1**：给阶段一加帧起点一致性断言（低成本、避免长时间静默错误）。
2. **I-2**：基准已给出结论（§8.3）——映射重算是阶段二的主要开销，优先做「按帧预计算 + 载入」，其次才调 `image_cache_views`；`candidate_limit` 值得单独做一次对照实验。
3. **I-3 / I-4**：把两个隐式耦合显式化（独立 sh_degree、统一/改名 graph k），否则后续 A/B 与恢复都容易踩坑。
4. **I-10**：调整数据签名粒度（mtime → 内容 hash）并给 train 增加 `--source`；I-5 实测只占 ≈0.13 s/次，可顺带优化但不必优先。
5. **I-6 / I-7 / I-8**：属于「训练可信度」层面的改进，可以等你确认真实训练表现后再动。

---

## 11. 待你确认的问题（细节可以逐条展开）

1. `train.losses.scale` 惩罚绝对尺度、`train.losses.opacity` 直接压 opacity，是否符合你想要的 FTGS++ 行为？（I-8）
2. 阶段二是否计划加入 holdout 评估/可视化，还是靠最终 `evaluate.py` 一次性看？（I-6）
3. 帧/视角采样是均匀随机即可，还是希望按帧时长、相机覆盖或 loss 做加权？
4. `skins.budget` 按 seed 帧均分（余数给前几帧）是否是想要的分配？如果帧数多（如 200 帧），预算会摊薄到每帧 600 个 seed。
5. 阶段一总迭代量 `30000 + (F-1)×6000` 是刻意的（保证每帧运动都单独优化）还是当时的默认值？这直接决定整套实验的耗时。
6. 阶段一源码签名把 `trainer.py`、`stage1.py` 等纳入，意味着任何重构都会使旧检查点失效——是否接受这个代价？
7. 阶段二映射是否接受「预计算落盘 + 按需载入」（约 22.5 MB/帧、50 帧≈1.1 GB 磁盘/内存）？还是先试把 `candidate_limit` 从 64 降到 16/32，对比质量与耗时再决定？

---

## 12. 本次 review 的验证边界

- **已执行**：57 项 CPU 合成测试（通过）、`--dry-run` CLI 与阶段矩阵核对、[bench_mapping.py](../../DualRep_Dual/tests/bench_mapping.py) 合成基准。全部纯 CPU，无参数更新、无训练迭代。
- **未执行**：真实 joints/skins 训练、CUDA rasterizer、显存与吞吐基准、真实数据与收敛质量、端到端中断恢复。
- 首次运行测试时，DSH 沙箱的受限令牌使 `tempfile` 报 `WinError 5`，57 项全部记错；改用非受限方式后为 `OK`。该现象属于沙箱环境，普通终端不受影响。
- 未逐条比对 `implementation_v1.md` 与当前代码的措辞一致性；若需要，我可以再做一次「文档 vs 代码」的差异核对。
