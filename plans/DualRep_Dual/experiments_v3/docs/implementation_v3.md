# DualRep_Dual V3 实现蓝图、编码契约与出发前验收单

## 0. 改动索引与恢复入口

最新入口见 [V3-C009 · Linux 复用本机 V2 数据](#v3-c009) 和 [V3-C008 · 5090D 直接运行 RoMa](#v3-c008)。

| 编号 | 日期 | 范围 | 影响、证据与恢复 |
|---|---|---|---|
| V3-C009 | 2026-12-29 | [Linux 三卡启动](linux_launch_v3.md) | 本机 V2 输入转为 V3 Bass42，固定首卡生成父项。验证与恢复见[记录](#v3-c009)。 |
| V3-D001 | 2026-12-28 | 新建本目录 [实验总览](overview_v3.md)、[研究计划](plan_v3.md)、[方法说明](method_v3.md)、[实验方案](experiments_v3.md)、本文及 [priority_v3.csv](priority_v3.csv) / [matrix_v3.csv](matrix_v3.csv)；同步更新 [研究总纲](../../plan.md) | 仅文档立项与工程契约定义。未修改任何训练或评测源码、配置、损失、梯度及 checkpoint；保留 V1 与 V2（截至 `V2-C014` / `V2-D011`）全部历史归档只读不动。源码参照当前分支 `HEAD`，回退只需移除 `experiments_v3/` 并还原 `plan.md` 导航段。 |

> **给后续编码代理（Coding Agent）的执行说明**：在开始编写 `V3-C001` 代码前，请完整阅读根目录 [AGENTS.md](../../../../AGENTS.md)、[DualRep_Dual/AGENTS.md](../../../../DualRep_Dual/AGENTS.md) 及本文第 1–4 节契约。原版 DuoGS 根目录源码保持只读，所有新增逻辑与调度脚本均放入 `DualRep_Dual/` 与 `plans/DualRep_Dual/experiments_v3/scripts/`；每完成一批代码验收，在本表顶部追加 `V3-Cxxx` 记录。

---

## 1. 核心算法与配置的编码契约（`V3-C001` 待实施清单）

### 1.1 Stage-1 与 Stage-2 球谐阶数解耦（防父项污染红线）

- **现状隐患**：[DualRep_Dual/joints/trainer.py](../../../../DualRep_Dual/joints/trainer.py) 当前读取 `config.skins.sh_degree` 初始化 Stage-1 高斯模型。若为运行 `H` 组直接把全局 `skins.sh_degree` 改成 `1`，会偷换 Stage-1 父骨架或触发预热特征维度不匹配。
- **实施要求**：
  1. 保持 `config.skins.sh_degree = 3` 不变（所有分支的 `TemporalAppearance` 统一分配 `16 × 3` 球谐系数张量，保证第 500 步共同预热 checkpoint 跨全部分支形状一致）；
  2. 新增显式配置字段（如 `skins.active_sh_cap: int = 3`，合法范围 `0..3` 且 `<= skins.sh_degree`）；
  3. 在 [DualRep_Dual/skins/trainer.py](../../../../DualRep_Dual/skins/trainer.py) 训练前向中，将 `sh_degree = min((iteration - 1) // 1000, config.skins.sh_degree, config.skins.active_sh_cap)` 传入 `model.at(...)`；`H0` 组在第 500 步分叉后令 `active_sh_cap = 0`；
  4. Checkpoint 保存、断点恢复与导出评测器**必须显式持久化并校验 `active_sh_cap`**，严禁在重载或评测 `H` 模型时默认回退到 `3`；同时评测器支持对 `A / S / P / PS` 传入只读覆盖阶数 `eval_sh_degree in {3, 1, 0}` 以一次性生成 `A↓1`、`A↓0`、`S↓1`。

### 1.2 斜率匹配空间边界、门控开关与动态残差参数组

在 `DualRep_Dual/skins/positions/local_anchor/`（或 V3 扩展模块，严禁破坏 V1/V2 既有默认配置回归）中实现 [method_v3.md §2–§4](method_v3.md) 的精确算子：

1. **斜率匹配函数 $b_c(x) = c\tanh(x / c)$**：
   - `LocalAnchorConfig` 新增可选倍率 `position_bound_scale: float = 1.0`（`A` 取 `1.0`，`P / PS` 取 `4.0`）与 `scale_upper_bound_scale: float = 1.0`（`A` 取 `1.0` 即最大 `2×`，`S / HS / PS / HST2` 取 `2.0` 即最大 `4×`，负半轴保持 `c = 1.0` 即最小 `0.5×`）；
   - `local_regularizers` 传入经 $b_{c_p}(z)/\sqrt{3}$ 与 $\tilde{b}_{c_+}(u)$ 映射后的无量纲物理改变量（而非除以 $c$ 后的 $\tanh$ 值），确保相同物理偏移和相同对数尺度变化在不同硬界下承受完全相同的正则惩罚；
   - 默认参数 `1.0 / 1.0` 下，前向输出、损失与梯度必须与现行 `LocalAnchor` 逐位/容差级等价。
2. **门控撤除开关（`G`）**：
   - `config.train.losses["gate"]` 已支持非负浮点数（设为 `0.0` 即对应 `G` 组）；须核查 `training_signature` 与共同预热分叉加载器允许在第 500 步分叉时仅受控变更子臂允许覆盖的配置白名单（`active_sh_cap`、`position_bound_scale`、`scale_upper_bound_scale`、`losses.gate`、局部动态基模式），同时严格校验父骨架哈希、种子身份与第 500 步权重一致性。
3. **局部动态残差（`T2 / HST2 / T_psd` 及 `Tlin / Tstat / Tperm`）**：
   - 模式枚举：`temporal_offset_mode in ("none", "t2", "tlin", "tstat", "tperm", "psd")`（外加单测专用 `"ttie"` 恒零基）；
   - 基矩阵预计算：在模型构造阶段根据 `sequence.frames`（及 `psd` 模式下只读冻结的 `sequence` 逐帧 `xyz` 与首帧 `graph`）一次性在 CPU FP64 计算好 `[M, K]`（`t2/tstat/tperm`）或 `[M, N_skins, 2]`（`psd`，或存 `[M, N_joints, 2]` 按 `owners` 索引以节省内存！）的确定性驱动张量并注册为非持久化/可重算 buffer（同时把基摘要写入 checkpoint 以供恢复核验）；
   - 新增可训练参数（如 `temporal_coeff = nn.Parameter(torch.zeros((n, K, 3)))`）必须使用**全零初始化**，学习率与余弦/指数衰减日程对齐 `position.offset`；
   - **第 500 步热身分叉契约**：由于前 500 步空间参数梯度被清零，从共同 `A` 预热 `step_000500.pt` 分叉加载到 `T2 / T_psd` 时，为新增的零参数显式初始化空的 Adam 状态槽位（不重置已有外观与时间门参数的 Adam 一二阶动量与采样 RNG 流！），验证第 500 步静态渲染输出与 `H` 差值为 `0`，第 501 步 `temporal_coeff.grad` 非零且有限。

### 1.3 剥离 V2 方向场包袱并直通原生三缓存

- V3 全部分支均不使用 V2 的方向矩阵 $B = W_J F_S W_J$，**禁止挂载 `BindingRuntime` 读取 960 MB 冻结场 NPZ 或执行每步 12 万次 `np.linalg.eigh`**。
- 直接通过 `Config.memory` 开启原生内存缓存（注意：`DUALREP_BINDING_*` 环境变量不作用于原生 `SkinTrainer`）：
  - Actor4 `Bass42`（42 帧 × 4 训练机 = 168 图）：建议起始值 `joint_cache_frames = 42`、`mapping_cache_frames = 42`、`image_cache_views = 168`（单进程 FP32 图像约 `4.14 GiB` + 映射约 `0.93 GiB` + 骨架与运行态，下界约 `5.2 GiB` RAM，Linux 三进程并发约 `16–20 GiB` RAM；若主机可用 RAM 余量不足 20%，优先保留 `mapping_cache_frames = 42`，按实测下调 `image_cache_views`）。
  - N3DV `Cook50 / Flame50`（50 帧 × 4 训练机 = 200 图，半分辨率 `1352 × 1014`）：建议起始值 `joint_cache_frames = 50`、`mapping_cache_frames = 50`、`image_cache_views = 200`（图像约 `3.06 GiB` RAM）。
  - 全部启动脚本显式设置 `OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=2`，防止多卡多进程 BLAS 线程争抢。

### 1.4 N3DV 非白底通用数据与训练链路

- 检查并解除旧 V2 实验脚本中硬编码的 `white_background == True` 或 Actor4 专属机位名断言，建立干净的通用多视角序列规格（支持 `white_background = False`，渲染背景色固定为 `[0, 0, 0]`，全图不透明 RGB 监督）。
- N3DV 预处理脚本须输出一份经 SHA-256 签名的准备清单：包含全量 `camXX.mp4` 到 `poses_bounds.npy` 行号的一一映射表、抽帧时间戳核对、LLFF 到 COLMAP/项目相机内外参转换矩阵、一次半分辨率缩放记录、仅含 `1/10/13/20` 四机的训练白名单（测试机 RGB 物理隔离到仅评测可读清单）及四机第 0 帧 RoMa 三角化点云质检报告。

---

## 2. 实验工作区、输出目录与多卡无人值守调度契约

严格遵循根目录 [跨版本实验工程准则](../../../../AGENTS.md#experiment-workflow) 与 [正式实验输出约定](../../../../AGENTS.md#experiment-output)：

1. **隔离工作区与共享环境**：`V3-C001` 验收提交后，三台主机均在固定同一 Git commit 的干净 detached worktree 中运行实验，直接调用各机主仓库既有的 `.venv` Python 解释器，不新建虚拟环境。
2. **统一输出目录结构**（所有正式产物写入各机主仓库 `./output/DualRep_Dual/v3/`，手动回传包放入本地 5080 的 `./output/DualRep_Dual/v3/incoming/<host>/<batch>/`）：

   ```text
   output/DualRep_Dual/v3/
   ├── <scene_id>/                      # bass074_115 | cook000_049 | flame000_049
   │   ├── prepare/                     # 训练/评测隔离清单、标定与首帧四机 RoMa 点云证据
   │   ├── seed_<seed>/                 # seed_17 | seed_41
   │   │   ├── joints/                  # Stage-1 持久骨架归档与逐帧索引
   │   │   ├── warmup/                  # 共同 500 步预热 checkpoint 与签名
   │   │   └── skins/<arm>/             # A | H | S | HS | G | T2 | HST2 | T_psd | ...
   │   │       ├── config_resolved.yaml # 展开继承后的完整冻结配置与复跑命令
   │   │       ├── run_manifest.json    # 提交号、父哈希、GPU UUID、后端与状态
   │   │       ├── stage2/checkpoints/  # 滚动 latest.pt/prev.pt + 永久 step_015000.pt, step_030000.pt
   │   │       ├── stage2/train_log.jsonl
   │   │       └── logs/                # 历次启动/恢复的分次控制台日志与异常记录
   ├── external/<scene_id>/<method>/    # FTGS 同划分外部靶标
   ├── incoming/<host>/                 # 第五天回传归档包
   └── eval_summary/                    # 5080 统一评分 CSV、窄带/几何报表与 results_v3.md
   ```

3. **滚动双缓冲 Checkpoint 与磁盘防爆策略**：
   - 为支持高频断点恢复同时避免每臂写满 7 GB 磁盘，训练期每 `1,000` 步采用原子写入滚动更新 `latest_resume.pt`（保留上一次成功的 `prev_resume.pt` 防写盘中途断电损坏），**仅永久保留 `step_015000.pt` 与 `step_030000.pt`**（单臂磁盘占用控制在 `< 500 MB`）。
4. **单机单租约、按物理 GPU UUID 分卡的自动续训调度器**：
   - 修复 V2 通用调度器“整机单 GPU 锁导致 Linux 三卡串行”与旧 `linux_binding.py`“无自动恢复”的两难：每台主机仅启动 **1 个主机队列管理进程**（持有主机级租约锁），内部按配置绑定的物理 GPU UUID 为每张卡维护独立顺序工作队列（对应 [matrix_v3.csv](matrix_v3.csv) 的 `host + gpu + order`）；
   - 单项 Python 训练入口支持脱离调度器按 `config_resolved.yaml` 独立命令行运行与 `--resume` 原地恢复；
   - 异常分级处理：仅对可恢复的子进程异常退出（如 Windows 原生访问冲突）从最近完整检查点原地自动重试（同一断点最多 **3 次**，无进展即暂停该任务）；遇到 `NaN/Inf`、检查点哈希损坏、父项错配、磁盘空间告警或显存 OOM 立即停止该支并记录原因，**仅跳过依赖它的子任务，同卡后续独立任务与其他 GPU 卡不受影响**；日志暂时无输出不杀进程；运行满 `96–108 h` 后不再开启无法成对完成的新候补组。

---

## 3. 出发前一天必过验收单（Checklist）

> **执行纪律**：以下检查项在代码完成后由测试与冒烟实测逐项核销；未通过项对应的分支或主机不得进入五天无人值守队列，严禁将“未测”视作“通过”。

### A. 分时段准备节奏（建议 24 小时窗口）

| 时段 | 核心验收目标 | 超时或受阻时的刚性裁剪动作 |
|---|---|---|
| `0–4 h` | `V3-C001` CPU 合成单测全过；`5080` 跑通 N3DV 四机视频映射与首帧 RoMa 三角化质检 | 暂停一切 `extra / off` 扩展功能开发 |
| `4–10 h` | 三机同步固定提交 detached worktree；准备 `seed 17` 真实父骨架与第 500 步共同预热；跑通 `A / H / S` 50 步冒烟 | 若 N3DV 仅一场就绪则只排该场；若非白底链路受阻，准备 `W_ALT / B_ALT` |
| `10–16 h` | 验收 `HS / G / T2 / HST2 / T_psd` 分叉前向连续性、梯度与真机强制中断原地恢复；`5080` 跑离线 12 帧对 RoMa 留一验证与 `FTGS++` 短段导出核验 | 任一新动态分支恢复不过关则连同其对照整组移出队列；`FTGS++` 导出未过则 `B` 机首轮直跑 `Flame50 A/H` |
| `16–20 h` | 三机目标并发下跑 ≥500 热步稳态吞吐与内存/显存核测；传 1 个真实微型归档包至 `5080` 完成解包与重渲染闭环 | 按实测 `sec/step` × 1.2 余量裁剪队尾 `extra` 任务；Linux 三卡内存不足则调小图像缓存或降双卡 |
| `20–24 h` | 冻结各机准入任务列表与配置快照，核对磁盘余量与终端断连保活，由负责人确认后手动发车 | 冻结后禁止临时改代码、升级驱动或手工插入未验分支 |

### B. 逐项工程门禁核查表

- [ ] **CPU 合成单元测试（`python -m DualRep_Dual.tests`）**：覆盖 `active_sh_cap` 梯度屏蔽与重载持久化、$b_c(x)$ 零点导数与上下界、物理正则尺度不变性、`Ttie` 恒零基与 `H` 逐位等价、`T2` 基正交单位 RMS、`T_psd` 截尾应变对单边异常值的鲁棒性与零方差回退、分叉优化器状态扩展不扰动 RNG。
- [ ] **跨阶日程边界短测**：在临时目录覆盖 `step 500→501`、`1000→1001`、`2000→2001`，确认 `A` 与 `H` 在 2000 步前一致、2001 步起 `H` 的高阶 SH 梯度严格为 0 且重载后 `active_sh_cap == 1` 不丢失。
- [ ] **N3DV 数据与隔离审计**：确认 `Cook50`、`Flame50` 各 `4 × 50 = 200` 训练键无掉帧错位；训练四机留一重投影中位误差 `≤ 2 px`、P90 `≤ 5 px`；断网且移走测试相机 RGB 目录后训练仍可完整启动（物理防泄漏证明）。
- [ ] **外部基线防刷分核查**：若启用 `B` 机 `FTGS++`（或候补 `4C4D`），确认测试集图像不参与点云初始化、颜色校正与最佳步选模（关闭 `exhaust_test` / `test_iterations`，仅保存并评测固定末步）。
- [ ] **真机中断恢复双轨核对**：在 `L / W / B` 三台设备上对已准入代码路径执行“连续跑至 N 步 vs 中途强杀从断点续跑至 N 步”，核对采样帧/相机序列、学习率、Adam `step` 计数完全一致，渲染与损失在预冻结 GPU 浮点底噪容差内；验证滚动双缓冲检查点与 `15k/30k` 永久归档均完好可读。
- [ ] **跨机微型包回传演练**：从 `L` 与 `W` 各打一个微型完成包拷入 `5080`，离线完成 SHA-256 校验、父骨架关联核查与 `A / A↓1 / H` 渲染计分。

---

## 4. 第五天回收合并与归档流程

1. 各机导出增量归档包（含 `run_manifest.json`、`config_resolved.yaml`、父骨架索引与帧文件、共同 500 步预热、`step_015000.pt`、`step_030000.pt`、`train_log.jsonl`、失败记录及 `SHA256SUMS.txt`；共享父项每机只打一份），原机现场保留至本地合并验收完毕。
2. 手动拷入 `5080` 的 `output/DualRep_Dual/v3/incoming/<host>/` 后，先执行完整性与父项签名校验脚本，清点 [matrix_v3.csv](matrix_v3.csv) 中全部任务的真实终态（`completed` / `stopped_15k` / `failed` / `not_admitted`）。
3. 在 `5080` 统一运行评测脚本（不触发任何重训），生成逐图明细 CSV、同机同父配对差分表、轮廓 5px 四区 MSE 表、3D 共识几何表与离线容量/冲突统计表，按 [plan_v3.md §5](plan_v3.md) 撰写 `results_v3.md` 并同步更新 [overview_v3.md](overview_v3.md) 与 [研究总纲](../../plan.md)。

---

## V3-C001 实施候选（2026-12-28，未提交，未准入正式训练）

**工程状态**：已经写入隔离工作树的实现和本地回归，等待同指纹独立复核；不是 H7a–H7d 的实验结果。不修改原始 DuoGS 训练代码、V2 已归档输出或两份既有矩阵。基线为 `8c00722db211a118e3c835cc67ea8ebc5c3169c6`，回滚单位是本候选 diff；未提交、未合并、未推送。

| 入口/文件 | 本轮改变 |
|---|---|
| `DualRep_Dual/{skins,training_resume,utils,core}`，`v3/{basis,recovery}.py` | Stage-1 始终 SH3；Stage-2 存储 16×3、按训练步与独立 cap 读取。物理位移/正尺度边界、门权重、时间多项式/乱序/静态/零基/骨架截尾应变在真实渲染链路生效。动态系数零初始化，继承 offset 学习率；恢复校验基摘要，分叉只接收共同 A 第 500 步，通过命名参数组映射保留旧 Adam 状态。保存双缓冲及固定 500/15k/30k 边界。未改变 V1/V2 的默认损失或旧 checkpoint 字段签名。 |
| `v3/{dataset,roma,stage1}.py` | Actor4 原已隔离的四机首帧初始化；N3DV 将 21 个视频名与标定行绑定，只从选定分支解码，训练与开发分开写。真实时间戳、LLFF 转换、唯一一次半分辨率、RoMa 四机留一与点云、训练树内容指纹；不读全相机融合点云。独立 Stage-1 工作者在子进程内传入真实根种子和黑/白背景，保留旧阶段一来源文件。 |
| `v3/{single,operations,queue,preflight}.py`，`scripts/run_v3.{py,ps1}` | 直接按冻结配置单跑或续训；队列默认仅预览，正式模式按固定提交创建/复用独立工作树，并调用主仓库 .venv。每物理 UUID 各一条队列；按实测成本、成组选择与互斥表准入。证据不足或对应设备未接入时不自动认为通过。 |
| `v3/{scoring,decision,terminal,summary,external,archive}.py` | 只读开发机、SH 读出、RGB/前景/窄带/运动 ROI/帧差、双密集参考共同可见交集、终点贡献和前后段冲突；同机同父任一指标缺失不补零。FTGS++ 的训练树独立重编号和隔离，不读取开发图选模。归档带 SHA256SUMS，导入拒绝覆写；只读汇总不触发补训。 |

### 操作：先预览，再决定是否准入

Windows 的开发复查，所有命令从当前工作树执行。下列前三行不会创建正式队列、启动训练或写入正式输出：

```powershell
$py = 'E:\3dgs-exp\DuoGS\.venv\Scripts\python.exe'
& .\plans\DualRep_Dual\experiments_v3\scripts\run_v3.ps1 -Machine L
& $py -B .\plans\DualRep_Dual\experiments_v3\scripts\candidate.py
& $py -B -m DualRep_Dual.tests
```

Linux 同一批处理入口：`/path/to/DuoGS/.venv/bin/python plans/DualRep_Dual/experiments_v3/scripts/run_v3.py --host L`。正式执行另需显式 `--execute --revision <经评审的实现提交> --host L --gpus GPU-... --units L_AH L_S --admission <本机锁定清单.json>`；当前只有计划提交，**不能**用其 SHA 正式发车。`W/B` 若 N3DV 不可用，由负责人选显式互斥替补单元；队列不会自行变更科研路线。Linux 降卡时以所给 UUID 重映射队列，明示新拓扑。

**准备、独立执行、迁移**（下方 Python 指令统一以 `& $py -B -m` 为首；参数是操作说明，不是已运行记录）：

1. 用 `DualRep_Dual.v3.dataset Bass42 train <历史四机RoMa输入目录> <主仓库v3/bass074_115/prepare>`；另以 `Bass42 dev <含开发四机的已标定输入目录> <同prepare>` 导出仅四台开发机，不读封存十机 RGB。N3DV：`DualRep_Dual.v3.dataset Cook50 train F:\datasets\Neural_3D\cook_spinach <cook_prepare>`，随后执行 `DualRep_Dual.v3.roma initialize <cook_prepare> E:\3dgs-exp\FreeTimeGSPlusPlus`。该匹配模块要求 Python 可导入本机 FTGS++ 和 RoMa、已缓存审计权重；网络禁用，缺失或质检不通过即不准入。开发树单独以 `dev` 生成；Flame50 同理。Actor4 的 12 对跨帧诊断为 `DualRep_Dual.v3.roma crossframe <bass_prepare> <FTGS_checkout> --joints <parent> --output <new_json>`。
2. 队列为每一项写 `config_resolved.yaml`。可独立执行 `DualRep_Dual.v3.single --stage joints --config <yaml> --output <parent_run>`；再以 `--stage warmup --config <A_yaml> --joints <parent_run>/stage1/joints --output <warmup_run>` 预热；最后 `--stage skins --config <arm_yaml> --joints <archive> --warmup <warmup_run>/stage2/checkpoints/step_000500.pt --warm-sha256 <实际SHA> --output <arm_run>`。独立启动任务中断时重复**原命令**并加 `--resume`，不需要队列收据或 Git。可先给同一命令加 `--dry-run`；临时工程调试另用 `--stage skins --smoke-steps 5 --config <小规模yaml> --joints <只读archive>`，不能指定正式输出。`DualRep_Dual.v3.operations <scene> <stage> --arm <arm> --host <host> --revision <sha>` 默认只打印配方，不写正式目录。
3. `DualRep_Dual.v3.preflight <scene> <arm> <prepare> <joints> <warmup> <new_profile.json> --warm-sha256 <sha> --host <host> --revision <sha>` 默认只预览；明确 `--measure` 才执行 500 预热 + 500 热步校准。准入 JSON 有 `revision,host,tasks`，每个 task 指向 `receipt,sha256`；该收据绑定 `prepare,train_seal,scene,arm,gpu,host,revision,hot_steps,sec_per_step,parent_hours,warmup_hours,startup_hours`，以及各自含 `path,sha256` 的 `profile_ref,resume_ref,roundtrip_ref`。三项实测资料必须对应同配置、设备与训练数据；没有真实强制中断与回传资料，不生成或伪填准入。
4. `DualRep_Dual.v3.archive pack <主仓库v3> Bass42 17 <new_bundle.zip> --arms A H --host L`；在 5080 用 `archive import <bundle> <新的incoming子目录> --sha256 <发送方输出SHA>`。训练数据不随包外传，评分读取本地对应已签名开发树。归档和评分不要对同名目录覆写。
5. `DualRep_Dual.v3.scoring <prepare> <new_scores_dir> --checkpoint <step_pt> --joints <parent> --degree 1`；Bass42 还需 `--baseline <同父baseline_step> --baseline-degree 1 --duogs-ref <密集逐帧PLY> --ftgs-ref <第二密集逐帧PLY>`。N3DV 外部可用 `--external <带签名FTGS导出目录>` 替代 checkpoint。终点评估 `DualRep_Dual.v3.terminal <checkpoint> <joints> <prepare> <new_json>`，只读四个训练视角；配对与判断见 `DualRep_Dual.v3.decision --help`。全表汇总 `DualRep_Dual.v3.summary <44项状态清单.json> <新汇总目录>`，只有实际评分完备才接受 completed；本机归档只作几何代理，非独立真值。

### 本机实测与明确的未通过项

- **CPU**：主仓库被忽略的 30 个历史 `tests/*.py` 已逐字节复制校验，未加入 Git；原有 199 项 + 新增 9 项 = **208/208**（36.013 s）。测试检查边界及原点导数、SH 上限、应变和零方差、正交/控组、500 分叉 Adam/RNG、LLFF/DLT、分区指标与矩阵。三机用户入口均仅 DryRun，默认 L/W/B 分别预览 8/4/2 项。
- **四机原始数据**：Bass42 临时训练树实读核验 171 个文件（168 张 RGB、两份标定与首帧 PLY），签名 `d9d3f8e69a7fdf75f4fb126b7a85921d6f76bc1eec6d9f9a9100255e1af22ef1`。Cook/Flame 均实读四个训练视频前 50 帧时间戳：行号 1/10/13/20，2704×2028，30/1 fps，累计 0.000000–1.633333 s，同帧时间戳最大差 0 秒。**未进行**两场完整解码、RoMa 三角化、留下机重投影质检或跨机验收。
- **5080 CUDA**：真实 Actor4 图像及冻结骨架、1024 槽 T2，独立配置入口 5 步成功。另做全 6 步、3+3 步同目录恢复、全 6 步复跑。第 3 步恢复的模型/构造状态/基摘要/Adam 一二阶和 step/LR/采样 RNG 逐项相等，同相机同状态渲染及 L1 差为 0。恢复后采样序列一致、动态系数最大绝对值 0.0178273；峰值分配 673,599,488 B。**参数严格容差未通过**：末次直跑与恢复的旋转原参最大绝对差 0.0006222745，独立直跑对照自身达 0.0006222758；事前容差 `atol=2e-5, rtol=2e-4` 未改。本次是进程内重建优化器/模型，不是三机操作系统强杀。CUDA JIT 缓存临时写入警告不等同计算失败。
- **未验证/未发车**：真实共同 500 预热与完整分叉、三机 500 热步、异机双缓冲强杀/续训与小包回传、N3DV/RoMa/UFM、FTGS++ 同划分训练导出、正式 15k/30k 检查点评分和五天队列。未授予任何科学结论或正式准入。未把历史 V2 骨架冒充 V3 seed17/41。准备/归档/汇总代码并非一次全链路验收。

---

### V3-C001-R2：同候选独立审查返修记录（2026-12-28）

R1 的 208 项回归不构成全部工程验收。R2 保留原数学实验变量与未通过的真实恢复容差，专门纠正复核中的反例。以下为实现候选状态，未正式提交或训练。

| 返修主题 | 实现与复核边界 |
|---|---|
| 队列 | 修复二任务局部变量遮蔽；同父失败存入共享路径 failure.json，各 lane 共同检查，不跨其他父项传播。POSIX SIGKILL/137、人工中断等不再盲目自动重启；原生访存异常须有可读提交边界，初始 fork/init、latest/prev 均可检查。原阶段日志尾部超出提交边界时保留原字节副本，再去掉未提交行。96h 后禁止首次开启候补单元；已有单元可完成配对。只选择具备实际证据的成对单元，失败场景不扩大授权；替补须显式列入预授权单位。 |
| 数据和模型 | 训练实际源根与初始化 PLY 必须等于 sealed train，训练树图像相机/帧/校准文件白名单在任一 RGB 哈希前检查；不允许训练入口指向 sibling dev。Stage-1 检查真实 seed/预算；保留训练数据来源路径和独立内容指纹，两者用途不同。PSD 每 joint 去时均值、方差 <1e-8 置零，再按每通道全场有效 RMS 缩放，保留幅度差。 |
| 评分与归档 | 每个永久 checkpoint 原地生成 arm/step/parent/warm/config/code/实际文件 SHA 清单，交换 15k 或替换读取阶数不会仅凭共同父签名通过。评分清单签署表格、后端、解码、ROI、参考逐帧字节与具体基线阶数；同目录/同字节密集参照拒绝。Actor4 仅 168 指名键、N3DV 仅 850 指名键。跨机数据必须局部归档重新校验内容指纹，非无条件忽略源路径。分开记录域内保护线、主信号、对照与跨域继续投资资格；缺反控/另一域不自动结论。终点保留逐槽 Tα、零贡献最长窗、两半有效帧数和冲突 ID，以实际 owner-local 物理梯度与相互正点积机对比较，未冻结活跃阈值仅透明输出探索分母。V3 导出低阶系数尾部补零至 SH3 且记录 cap，V1/V2 原始导出布局不改。 |
| RoMa | 新增 `roma weak-marks` 从当前冻结 Joint/四训练机实际渲染按 V2 F_M 有效最弱响应 <0.3 生成固定标签，`crossframe --weak-file <json>` 只使用对应父/数据/机位/帧的选点；拟合和留一机均查正深度；保留同点正向/反向原始误差与数值筛选，不冒充统计显著。初始化额外输出每训练机 8×8 网格和近远深度分位。权重缺失时拒绝联网。权重和完整 RoMa 质检本次未执行。 |
| 真准入 | `replay probe` 真实短控制与两次 OS 子进程强杀在临时目录，原始 checkpoint/日志/渲染直接参与容差比较。独立 `replay render` 为带哈希的局部微包输出渲染数组，`archive evidence` 支持微包和独立外部/失败/部分产物；`admission` 绑定实际 profile 原始 log、父项完成耗时、断点和回传内容，不接受自陈 true 替代这些原始证据。未实测三机强杀、500 热步、微包交接，不生成有效正式准入清单。汇总 `inventory` 派生自队列每项真实终态及永久 checkpoint receipt，不以任意手填 completed 当作原始证据。 |
| FTGS++ | 递归展开本机两级模板为完整 TOML；实际 native Config.load 已通过两场。原生训练日志检查四机编号/帧/有限损失、固定末步和无训练期评测；1000 更新的 opt-in 预检包含原生逐步计时和 50 帧 PLY 导出再读，独立 `admission external` 验证其实际 checkpoint、配置、时序日志、50 PLY 字节、固定 native checkout 与 V3 code fingerprint，按500稳态步实测估算30k时窗。外部 native **没有已验证的完整 Adam 原地恢复**：只有在负责人明确批准外部异常即停止、不自动从头重训的策略且实际门禁齐备时可准入；否则保底。未执行1000步、UFM/RoMa初始化或导出。 |

增补操作（均为未来执行命令说明，**不代表已执行**）：

- `python -m DualRep_Dual.v3.roma weak-marks <prepare> <FTGS_checkout> --joints <archive> --output <weak.json>`；随后从本机可导入 RoMa/FTGS 的原生环境执行 `python -m DualRep_Dual.v3.roma crossframe <prepare> <FTGS_checkout> --joints <archive> --output <report.json> --weak-file <weak.json>`。工作目录须为 V3 worktree。
- `python -m DualRep_Dual.v3.replay probe <prepare> <joints> <warmup> <new_probe_path> --arm <arm> --seed 17 --host L --revision <reviewed_sha> --execute`。该 probe 在 OS 临时目录跑 501–509 的 9 个更新并两次强杀真实暂停子进程；保存完整和恢复终点 raw checkpoint、log、同视图渲染数组。不要把 R1 的同进程恢复冒充强杀验证。
- 微包：对同一诊断 checkpoint 使用 `replay render <prepare> <joints> <checkpoint> <new_render_dir> --arm T2 --relative-checkpoint <bundle相对路径> --relative-parent <index.json相对路径>`；用 `archive evidence <common_root> <new.zip> --host L --scene Bass42 --seed 17 --files <精确列表>` 打包父 shards/index、warmup 和该 checkpoint/image/receipt，回传 5080 后 `archive import` 校验 SHA，再用本地同内容 prepared train 重渲染。可通过 `admission roundtrip --help`、`admission receipt --help`、`admission matrix --help` 生成绑定实际原始证据的收据；无实测数据不允许构造占位收据。独立正式单项新增 `--host L/W/B`（及 UUID / `--revision`），其输出与集中 scorer 的 receipt 兼容；诊断模式仍不能指定正式输出。
- FTGS++ 原生短段验收：`python -m DualRep_Dual.v3.external Cook50 <repo> <prepare> <new_probe_dir> --probe --revision <reviewed_sha>`（1000 步，非 30k；本次未运行）。`python -m DualRep_Dual.v3.admission external <probe> <repo> <main_v3_root> Cook50 <gpu_UUID> <reviewed_sha> <new_receipt.json> --allow-native-stop-on-failure` 仅在负责人接受该恢复边界后才可使用。匹配实际原始日志与导出才解锁；`admission matrix` 汇总其收据。未通过时不可拿合成数据作为外部基线，按已授权 `--fallback-units` 选择可用组。
- `python -m DualRep_Dual.v3.inventory <new_inventory.json> --L <L_received_root> --W <W_received_root> --B <B_received_root>` 从实际队列状态和冻结终点生成汇总输入。正式域内门槛与跨域联合判断参照 `decision --help`，全局需真实同机制两个公开场景与 Actor4 证据及反控。

R2 本机复验：额外 5080 真数据 T_psd 1024 槽 5 步独立入口成功，严格物理训练树内容指纹 `f14bebac5ce1ff0072486f84067949d62a80f1047ee6277c28d478cbaac3ed87`；未用于正式 seed17/41 父项。真实 raster SH0/SH1/SH3 的未激活高阶梯度非零数均为 0；SH1/SH3 活跃项最大绝对梯度分别 9.7383e-6 / 1.1980e-5（不更新模型）。两场 FTGS++ 原生 Config.load 均成功，计时注入脚本语法通过；没有启动外部训练。保留 R1 的旋转严格容差失败与未放行状态。
R2 最终全量 CPU 回归 **220/220**（38.154 s，原199 + R1 9 + R2 12）。R2 新反例覆盖二卡两任务准入与共享父失败、根路径泄漏/禁机 RGB 打开前拒绝、近刚体方差和应变量级、机对真实一致性、重复密集参考、端点互换、矩阵键/比较边、完整模板展开/原生时序和禁机检查、微包 SHA 读回。R2 用户队列 dry-run 仍为 8/4/2。此为代码工程回归，不是正式筛选实验或独立审查签发。

---

### V3-C001-R3：R2 独立验收后的限定返修（2026-12-29）

本轮只纠正第二轮复核确认的端点、归档与科学比较完整性缺陷，不扩展实验矩阵，也不运行正式训练。

1. **跨域裁决与反控**：冻结唯一可跨两场 N3DV 晋级的主比较边 `H1−A3`、`HS1−H1`、`T2_1−H1`。相应 Actor4 主边为 H1−A1（另需同 A 模型 A3/A1 两个真实对照）、HS1−H1（另需 S1−A1）及 T2_1−H1（另需 Tstat/Tperm）。HST2 与 T_psd 在当前公开矩阵中不是两场完整的全局主张；T_psd 局部裁决须补同父 T2_1 对照，不能用其他机制的反控收益代替主边。比较保留各自然域的不同数据、父模型与生产机，不跨域伪造同一父；锁定实际中心 scorer、后端、度数、规则版本、Pillow/ROI/LPIPS、原始评分表和相应的固定密集参照/共视交集。复用另一域裁决时重新从实际 score_manifest 与 CSV 算配对；只有真实定义完整的主比较通过才授予下一步确认资格，不作最终科研结论。不同 baseline 产生的共同深度仅按配对汇总。
2. **原始端点恢复崩溃窗**：500/15000/30000 的固定文件和其身份 receipt 若未完全写入，重启只从确实持久化且同精确步数的 latest/prev 恢复，校验模型/优化器/RNG/真实父/配方签名，不用更晚或更早步充填。可重复恢复同一字节；当永久端点已存在但 sidecar 未完成、或端点副本丢失而正确 rolling 与 sidecar 均可校验时，幂等重建。若已经越过该步且不存在可追溯的精确端点，则拒绝完成。正式分支宣告 completed 前复核 15k/30k（共同预热则 500）及其 receipt。真实中断短测的严格容差失败仍保留，R3 合成故障窗成功不等同 L/W/B 真实强杀放行。
3. **V2 原配置兼容**：在未启用 V3 的默认配置状态中不再额外序列化 `v3_protocol=false/active_sh_cap=null`，解析仍接受新旧字段；保留 V2 整份 config JSON 的签名语义。已只读真实 5090D 旧 V2 500 步权重，重建 config 状态逐字段相等，旧与新 `object_hash(config)` 均为 `963f3d983026500f845e789829d591620f1b286ef57ba81ea3226f7aafeb79ad`；没有改写其 checkpoint。
4. **真实中央数据/参考冻结**：新增同目录 [actor4_source_manifest.json](actor4_source_manifest.json)、[actor4_reference_manifest.json](actor4_reference_manifest.json)，均从实际原始 V1 档案生成而非实例路径字符串占位。源签名 `e567c98c988b398711c648ecf21637b17c3fa021648c775eb8e0760987afa509` 由 V1 RoMa producer、历史 Stage-1 consumer、权威相机与四训练/四开发机授权图像的 336 个逐文件哈希及初始化点记录组成；封存10机只查看 metadata/inode 排除硬链接别名，不读/哈希其图像。原始双密集档案各42个 PLY，实际头部文档/训练配置/帧身份校验及逐帧 SHA 冻结签名 `f8e36679ae7e10d0677dc8ee6cb03bf54ef9c088b3aaf6f550938fcf6693c55d`；DuoGS、FTGS++ 均为实际 V1 71机密集模型，作为代理几何参照，非独立真值。更换任一路径只可在全部逐帧字节等同中央清单时读取。N3DV 训练/开发 seal 核对相同 poses_sha、21机原有行号、完整0–49帧与绝对时间戳；准入锁定 worker 真实 canonical 数据/seed/joints/warmup 根，不以另一位置的同名文件冒充本项。
5. **双端归档及集中汇总**：源机与 5080 分别生成渲染 JSON+数组，并分别打微型 ZIP。验收按两个真实 ZIP 中的 SHA 直接取回 manifest 和数组，不依赖另一台机器的绝对路径。支持整主机包或同主机多个包汇总到新目录：相同共享路径仅当相同 SHA 合并一次，冲突拒绝；各主机实际矩阵终态、失败、默认关闭、15k停止和 external 固定端点均进入实际 inventory。完成/部分端点检查完整 native 生产者身份、config、父 shards、warmup 与 sidecar；summary 对每份 score 的具体 checkpoint SHA、endpoint receipt、step、readout、host/seed/arm/config/parent/warmup 重新比较，绝不只按同组名。存在多个几何共视 baseline 的评分表分 baseline SHA 和阶数分报。

**可操作入口补充（仍须负责人另行批准正式发车）**

- 原始 V1 文件绝不改写。已冻结的两份 manifest 随评审代码固定；仅当需要重新审查历史档案、且目标清单不存在时，使用 `DualRep_Dual.v3.frozen_actor freeze-source <主DuoGS>` 与 `freeze-reference <主DuoGS>` 生成新清单。当前程序 `scoring` 自动使用中央固定 manifest，无需自己传任意参考 identity；参数 `--duogs-ref E:\3dgs-exp\DuoGS\output\DualGS\actor4_bass_v1_074_115\dense\ckt --ftgs-ref E:\3dgs-exp\FreeTimeGSPlusPlus\output\actor4_bass_v1_074_115\dense\ply` 可移至同字节的另一个目录。
- N3DV 抽帧、标定检查及原生 V3 训练使用主 DuoGS 的 `$py`（其无 pycolmap）。RoMa `initialize`、`crossframe` 使用 FTGS++ 已有 `$ft=E:\3dgs-exp\FreeTimeGSPlusPlus\.venv\Scripts\python.exe`，**从 V3 工作树作为当前目录**调用 `& $ft -B -m DualRep_Dual.v3.roma initialize <cook_prepare> E:\3dgs-exp\FreeTimeGSPlusPlus`；`weak-marks` 的原生 DuoGS raster 应用主 `$py`。若本机权重或依赖未满足，直接报错并保留未准入，不联网下载、不安装。FTGS++ 外部命令仍由 `DualRep_Dual.v3.external` 调用其已有环境，先执行 `--validate-config` 无训练验证，正式短段需独立 `--probe --revision <sha>` 及 R2 已规定的受控门禁。
- 双端微包：源渲染的 checkpoint、父 index/shards、500 warmup、`render.json`、`rgb.npy` 通过 `archive evidence` 打源 ZIP；在 5080 原地验证导入后使用本地授权同字节数据重渲染，单独将 5080 的 `render.json/rgb.npy` 打目标 ZIP。将两个 ZIP 和其已导入同字节 JSON 放在执行准入的那台主机，运行 `admission roundtrip <profile.json> <source_render.json> <dest_render.json> <source.zip> <new_roundtrip.json> --destination-bundle <dest.zip>`。若 ZIP 已移位，按实际新本地位置重新运行该命令；其内部按两个原始档案的字节 SHA 找真实数组，不编辑跨机渲染 JSON 中的原绝对路径。
- 正式完整主机打包：`archive pack-host <main_v3_root> L <new_L.zip>`，W/B 同理。回传后 `archive import <L.zip> <new_incoming_L_root> --sha256 <发送方完整SHA>`。如果该主机已经按场景/种子打出多个包，使用 `archive merge-host L <new_incoming_L_root> --bundles <a.zip> <b.zip> ... --sha256 <a_sha> <b_sha> ...`；每个真实队列状态及必要端点必须覆盖该主机全部计划行，否则拒绝发布整合根。另以 `inventory <inventory.json> --L <L_root> --W <W_root> --B <B_root>` 再接本机 5080 的实际 score 路径后执行 summary。未执行过的正式队列不能伪填结果；发生预检完全失败的真实授权启动时，调度器会按实际失败原因写 not_admitted 状态以供回传。
- `decision --help` 新增显式 `--psd-control`，全球晋级仍须两个公开场景按固定主比较及 Actor4 的原始对应 score logs。HST2/T_psd 的域内机制诊断不能代替两场当前未注册的主比较。

**R3 已本机验证**：229/229 项 CPU 回归（38.950 s，包含原199、R1/R2 21 项和 R3 9 项），三机 canonical Windows 用户入口只 DryRun，L/W/B 为8/4/2项；真实 Actor4 授权图像、V1 两套密集参照、真实旧 V2 500 config 直接复核通过。R3 真机 T_psd 1024槽、5步独立入口在 OS 临时目录通过，canonical train 内容指纹 `5596b03dded7ee795dc8391b41fc795b05e5733cff4cc95af15e22b5468c3f72`。R3 合成测试必须通过真实 pair/main 正/反例、异后端反控与跨域拒绝、精确端点副本与 sidecar 崩溃窗、两端无共享绝对路径 ZIP 校验、整主机包与冲突合并、评分与真实端点身份、绝对 PTS 变化及不同却非原版密集参照拒绝。依然没有实际正式 V3 500 预热、热步、全臂 15k/30k、真实两次强杀、三机调度、真正跨机回传、N3DV 训练、RoMa/UFM 或 FTGS++ 短段训练/导出成绩。R1 恢复旋转严格容差失败继续不准入；R3 代码与有限工程验证不是 H7 假设结论。无提交、合并、推送、正式启动。


## C002（2026-12-29）：修复项与验收口径（优先于上述 R3 旧入口说明）

**此候选不是正式训练授权。** 不改仓库根 `scene/`。Stage-1 只在 V3 私有进程内覆盖 Blender 回调：复用标定/姿态解析，按 uint8 RGB 原像素解码，绝不随机补 PLY。可在临时目录用 `python -m DualRep_Dual.v3.stage1 <config> <new_temp_run> --smoke-two-steps` 验证同一训练入口的两次真实优化器更新。诊断不产生能作为正式 parent 的归档。重启 dispatcher 时仅在 stage1/checkpoints/latest.pt 存在时给 Stage-1 传 --resume。

### N3DV：局部匹配与独立几何核对

先分别完成 Cook50/Flame50 的 train-only extract 到新目录（每场四相机、50 帧）；拒绝額外图片、评测相机与既有 seal/PLY。然后在 DuoGS 环境运行：

```powershell
& E:\3dgs-exp\DuoGS\.venv\Scripts\python.exe -B -m DualRep_Dual.v3.roma initialize <prepare> E:\3dgs-exp\FreeTimeGSPlusPlus --checkpoints-dir E:\3dgs-exp\checkpoints --track-mode common-grid
```

prepare 是单场新目录。在 FTGS++ 自己的 .venv 子进程中离线加载 roma_indoor.pth 和 dinov2_vitl14_pretrain.pth，种子17，只读第0帧四张训练图。不从网络或 hub 补权重。对照模式 `--track-mode r3-independent` 在另一份新 extract 上重跑同一 indoor 模型、原版每有向对独立抽32k和1.5 px近邻；不可将下表两种协议混报。common-grid 是独立的**光学轨迹采样策略变更**，不是仅修复加载：对6对图各一次对称 dense warp，预定 stride=3、双向置信度均≥0.5、双向回环≤2原图像素。光学支持者全部进入四个折；三视角 DLT 预测未参与拟合的第四视角；任何非有限或非正深度整场拒绝。不按留出误差筛点。汇总分母在全视角三角化/3px几何筛选和PLY去重之前记账。门保持中位数≤2 px、P90≤5 px、最终点数≥15,000；通过仅代表训练四机位的首帧一致性，并非未见相机评测或三维真值。

| 协议/场景 | 每个留一折样本数 | 最终有效点数 | 留一中位/P90（px） | 结果 |
|---|---:|---:|---:|---|
| R3独立采样 / Cook | 5,906 | 4,606 | 1.756 / 7.241 | 拒绝，不写PLY |
| R3独立采样 / Flame | 6,015 | 3,600 | 2.183 / 12.863 | 拒绝，不写PLY |
| common-grid / Cook | 45,261 | 44,793 | 1.228 / 2.854 | 通过 |
| common-grid / Flame | 27,447 | 26,568 | 0.920 / 2.211 | 通过 |

两场两策略所有折无无效几何；证据目录内保留原始 JSON、逐相机支持与网格分布、真实 PLY、日志和验收复核。早期启动失败（导入时碰到同名 queue.py、原生 warp 的 singleton batch）不是几何结果，不计入上表。两种策略抽取的轨迹群体不同，上表不构成相同对应点精度改善证明。

### 中断续训、排队与有限证据

* `python -m DualRep_Dual.v3.replay probe <prepare> <joints> <warmup500> <new_evidence> --arm H --seed 17 --host B --revision <fixed> --execute`：同一实卡同一 fork500，独立连续两次到509，另一分支504/507中止后重载到509。每个重载事件的模型、完整 Adam、采样态和 RNG 位级一致，不设置浮点容差。三条时间线逐步一致；浮点参数/Adam 指标按各 tensor 实测底噪取 max(2e-5, 2.5×noise)，离散状态仍须完全相等；逐步损失与原生尺寸 RGB 使用 atol=2e-5、rtol=2e-4，并保留原帧/相机/形状及校准记录。失败不产生放行凭证。此短测不能外推到其他硬件、15k/30k 或热缓存吞吐。
* 硬件准入 schema：v3-hardware-admission/2。每台物理主机一份真实 replay、一份源机→5080双端渲染双包一致性记录；每卡一份实际500步热缓存吞吐（前500步为升温），绑定物理 GPU UUID、主机名、revision、执行代码及代表性封印场景/同源500预热。使用 `preflight --measure`、`replay render`、`admission roundtrip`、`admission receipt`，最后 `admission matrix <L|W|B> <rev> <new_json> <receipts...>`。可在同一主机的 GPU 凭证间共用 replay/roundtrip，不要求其他待训练场景/种子的 joints/warmup 已经存在；它们由队列按父项依赖正常产生。FTGS++ 原生外部程序另外保留独立出错/续跑和成本验证，不允许在缺少证明时用本地测量冒充跨机准入。
* 每卡100h的1.2倍预算只计本轮已选择的非 extra 任务，已选 extra 不占这个必保估算，仍需其所属卡有有效凭证。96h 是同一输出批次/主机/修订的持久化绝对开始窗；未启动的 extra 组截断，已经开始的成对单元继续完成。相同输出目录重新启动不刷新时钟。预演不启动计算，正式运行需另行授权，并固定可复核工作树和跨机证据。
* 15k 对 15k 可做收敛/超时辅助配对，严禁 15k/30k 混对；30k 主表及跨域晋级仍按30k。completed 仅收齐注册30k评分；stopped_15k仅收齐15k评分。终端 camera_conflict 要求相同一对相机跨两个阶段都反向；存活槽以任一尺度轴 ≥0.95 的比例记录，另报各轴总数比例，存活分母为零时不是 0% 而是缺测。

本次本机验收材料：`E:\3dgs-exp\run_queues\dualrep_v3_repair_20261229_0858\acceptance`；应以该目录的实际记录区分单卡短测、代理签核和其他机器未测项，不因队列 DryRun 或 CPU 回归通过就推断全矩阵可放行。


### C002-R2：证据强化与正式运行边界

R1 实卡09步 replay（从500到509）生成了原生 RGB、三条训练日志及504/507中断重载证据。模型/Adam/RNG 零差重载、采样轨迹100%、逐步 Loss、原生 RGB 比较均通过；每张量底噪门并没有通过。失败项如下（绝对误差）：

| 参数 | 两次连续底噪 | split 恢复误差 | 门限 |
|---|---:|---:|---:|
| opacity | 6.0797e-5 | 2.81334e-4 | 1.51992e-4 |
| durations | 1.60933e-6 | 6.25849e-5 | 2.00000e-5 |
| gates | 9.17912e-6 | 2.78354e-5 | 2.29478e-5 |

全张量最大连续误差1.59263e-3与以上每张量的底噪不是同一口径，不能用其覆盖低噪张量的失败。R2 不改变底噪公式、Loss/RGB容差、训练目标或采样。新证据 schema v3-replay/3 保存真实共同 fork500、连续A/B及被中断后续跑的三个独立进程，共5次 invocation；每次实际 PID、启动ID、起始/结束序列化状态SHA、零误差重载、日志快照均绑定。被杀前 native trainer 已提交停步文件及 marker；控制器保存 kill exit 和 marker，续段累计日志须完整保留前缀。R1 与 R2 证据均应保留，新版一次指定复验不能抹掉历史失败。旧硬件证明须重新测量并通过 v3-hardware-admission/3。

源机往返使用 replay 的同一 full509 checkpoint。两端都执行原生尺寸真实渲染，源包/返包明确列入该 recovery JSON、train_seal.json、共同 step500、完整 joints index 及每个 shard、full509 checkpoint、render.json 与 rgb.npy，路径须与各 render manifest 的相对路径字段一致。第一次 `replay render <prepare> <joints> <full.pt> <new_render> --arm H --warmup <step_000500.pt> --recovery <recovery.json> --relative-checkpoint <bundle-relative-full.pt> --relative-parent <bundle-relative-index.json> --relative-warmup <bundle-relative-warmup.pt> --relative-recovery <bundle-relative-recovery.json> --relative-seal <bundle-relative-train_seal.json>` 在实际 replay 源卡执行。用 archive evidence 方式打包，向5080传同一份完整源 ZIP；5080 对实际收到的文件、同一封印训练集与同一版本再次执行上述命令并加 `--received-bundle <source.zip>`，独立生成 render_id，打包到返包。主机B是本地双端 loopback（明确标记 local_loopback）；L/W 禁止用同机代替跨机。使用 admission roundtrip 时还需要 `--recovery <recovery.json>`；显式源/返 manifest 及 ZIP，恢复凭证与源 full509 的实际 SHA 必须一致。

N3DV 新 seal 写明 initialization_protocol（common-grid 或独立32k indoor）、四折中位/P90、未参与拟合的目标投影越界数、各拟合相机投影越界数及拟合分母；这些诊断不作为新增数据门，亦不筛除任何 LOO 样本。上文两种策略使用不同对应点支持集；密集网格的通过只代表四个训练相机条件下的几何自一致，不代表独立未知视角的泛化或三维真值精度。common-grid 在正式训练前需负责人明确接受，不能将旧策略失败与新策略成功混称。已有 R1/R3 初始化封条可作为历史证据阅读，但正式启动不允许把未知/旧口径冒充具有完整诊断的新封条。

队列重启复用 FTGS 原生终点前须重新读取并校验30000步 manifest、固定 config、checkpoint 与全部50个 PLY 字节；部分输出不得记完成。若已完成记录后来损坏，不改写其历史状态，但本次队列应报告失败、不能将其作为完赛模型。Stage-1 正式单项与 dispatcher 均只向真实存在的 stage1/checkpoints/latest.pt 传 --resume。

版本说明：R2 默认仍为 `r3-independent`（indoor 权重）；`--track-mode common-grid` 必须显式指定，不代替负责人的方案确认。旧 R3 策略两场均未通过，不能用其准入。

### C002-R3：直连 Stage-1 正式入口补门

独立审核发现，直接调用 `DualRep_Dual.v3.stage1` 的非 smoke 正式路径未调用统一 N3DV 初始化协议检查。R3 在取得训练封条后补上同一个 `require_current_initialization`，不影响两步合成或使用封印数据的 smoke 隔离路径。新增 CLI 级旧协议拒绝/诊断豁免负例。历史证据、科学采样与门限、根 `scene/` 均保持不变；旧通过证据与当前候选的正式放行应另行区分。

### C002-R4：Windows launcher/worker 机械身份修正

R3 指定 GPU replay 首个连续 500→509 已真实完成，但 Windows uv/venv launcher PID 与实际 CPython worker PID 不同，旧绑定误拒绝；尚未完成第二条控制，更未生成数值准入。保留 `acceptance/candidate_FINAL_replay`。R4 在任何 GPU 更新前使用独立 invocation 启动握手，控制器实查 Windows 实际 PID、PPID、进程创建时间及到自己启动 launcher 的 OS 进程链；POSIX 必须直连 Popen PID。必须收到绑定实际 start SHA 的 GO 后训练才开始。在504/507暂停且 checkpoint marker 已提交时重新核验同一进程实例，只终止实际已核验的叶子 CPython 进程，并验证其退出及 launcher 非零退出；不杀其他 Python 进程。保存每次启动、授权、退出和暂停证据，旧 schema 不签发新准入。重放 v3-replay/4，硬件 v3-hardware-admission/4；参数/Adam 校准、零容差重载、时间线、Loss/RGB 门限及科学协议全部原样保持。新候选进行一次预先指定的真实独立复验，不能用重试挑选成功替代历史失败结果。


### V3-C003：正式 common-grid 初始化与分层续训准入（2026-12-29）

负责人已批准 N3DV 的 common-grid 光学支持集。初始化 CLI 和 Python 默认均使用 common-grid，正式入口只认 `v3-common-grid-indoor/1`；显式的 `--track-mode r3-independent` 仅用于复现历史，不可签发正式准入。四训练相机、光学阈值、点数、DLT 与 LOO 门槛不变。Bass42 的原有几何初始化不变；独立跨帧诊断也采用本地 indoor 权重。

新回放收据 `v3-replay/5`，硬件凭据 `v3-hardware-admission/5`。两次独立连续运行 A、B 和一次从同 fork 恢复的 C 在同一步比较；逐元素计算 `noise=abs(A-B)`、`err=abs(A-C)`。验证已命名的参数组、实际序列化 slot、同组 lr、Adam eps=1e-15 与动量的形状和 dtype；不根据形状猜同名张量。每个参数必须同时通过：(1) 任一端 exp_avg_sq >= 1e-12 的并集上，`max(err) <= max(2e-5, 2.5*max(noise))`，空集记数量零、这一项不触发；(2) 对全张量、float64 线性插值的 `P99.9(err) <= max(2e-5, 2.5*P99.9(noise))`；(3) 对全部元素 `max(err) <= 2*group_lr`。门是交集，绝不删除离群点后再判断。每个参数都记录有效元素数、各自误差/噪声/门限、全张量最大值以及三项通过标志。该规则是准入工程标准，并非 Adam 多步更新的一般数学界。

18 个 Adam 一、二阶动量张量仍各守原本独立的 L∞ 门；冻结种子/缓冲区不套用参数尾部规则。两次真实强停及精确重载（零容差）、逐步采样的帧/相机序列（逐项相等）、原生 RGB 和逐步 loss 的原有 allclose 口径（atol=2e-5、rtol=2e-4）不变。新准入不追认旧收据或覆写 C002 阴性；新候选以单次固定真实 probe、local_loopback 及原始证据验收为准。技术标准修改不等于三机已获准入或正式实验已完成。

### V3-C004：本机原生 RGB 截断阶跃三联门（2026-12-29）

负责人指定的 RGB 判定协议为 `v3-native-rgb-triplet/1`。恢复验证保留两条用于准入的边：第一次连续训练与续训、第一次连续训练与独立连续重复。额外记录独立连续重复与续训的比较，**仅供诊断**，不作为替代对照。往返验证比较来源端与返回端。比较顺序固定，右侧原图为相对误差的参照。每一幅已核实相机、帧、分辨率的有限原生 CHW 图像，直接在所有 RGB 通道元素上以 float64 计算三项，并取逻辑与：

1. 平均绝对误差不超过 `1e-6`；
2. 对 `max(0, abs(x-y) - 2e-4*abs(y))` 取全图 0.9999 分位（NumPy 线性插值），不超过 `2e-5`；
3. 最大绝对误差不超过 `0.015`。

不做降采样、取整、裁剪、删除异常点、聚合相机或通道平均。指标保存逐图原始数值和三项判断；这是一项工程验收协议，并不证明所有小于阈值的局部误差一定来自截断，也不是任意场景的理论界。逐步标量 Loss 仍为 `allclose(atol=2e-5, rtol=2e-4)`；张量、Adam、离散值、两次强停零误差重载、采样时间线、相机/形状与归档身份验证未放宽。沿用 v5 进程/归档格式；新准入必须绑定新 RGB 协议标记与当前源码身份。旧 C003-R1 单像素失败保留为历史，按新公式离线重算不是新 probe 或回传凭证。本次仅申请 B 的预提交 replay 与 local_loopback；不涉及跨机、热步出票、Git 提交或正式发车。

<a id="v3-c006"></a>

### V3-C006 · 5090D 独立前景骨架（2026-12-29）

替代同日 V3-C005 的共同骨架分叉。C005 在 Stage-2 才划分静动态，背景已占用 Joints，故撤销其 A/C 配对与共同预热。旧版合成结果不作为新版验收。

1. 已封印的四机训练 RGB 和 common-grid RoMa 点云仅作为输入。v3/static_split.py 在训练 Joints 前，对各训练相机 50 帧做逐像素时间中值差分，最大通道差超过 20，3×3 开运算和 11×11 闭运算后填充面积至少 64 的外轮廓。首帧点投影命中至少三机前景才进 Joints。至少三机可投影且没有前景命中的点单独存入 background.npz。混合边界点舍弃，空掩膜、全图掩膜或点数不足报错。检查 seed_17_C/joints/split/ 下的黑底前景图和 split.json。长时间静止的主体可能漏检，阴影、火焰、遮挡和曝光变化可能误检。
2. Stage-1 仅读取前景点和黑底前景图。Stage-2 从第 1 步起用全图 RGB 监督。默认 6 万前景 Skins 按原流程绑定前景骨架，6 万背景高斯无 owner、无邻居，使用 FreeTimeGS++ 显式速度形式 μ(t)=μ₀+(t−τ)v、时间高斯透明度、常驻门、SH、独立旋转和尺度。速度初值零，时间中心均匀铺开。两组在同一光栅器中按深度合成。参考本机 FreeTimeGSPlusPlus/ftgspp/models/gaussians.py 的表征，不含原生光流初始化、颜色校正、速度场网络或重定位训练。预算均分是初始选择。
3. 新提交同步后在 W 主仓库执行，默认 Cook50、Flame50。独立 C 没有共同预热收据，直接使用固定 worktree 和单卡锁，不走旧的共同预热准入或耗时裁剪。手动单场用 --units W_CC 或 --units W_FC 取代 --standalone-c。单项入口 single 的 joints 和 skins 均使用 C 配置，后者传前景 --joints，无 --warmup。恢复用原组目录和 --resume。检查点包含背景参数、时间状态、Adam、调度器和 RNG，旧 C005 不兼容。整机回传用 archive pack-host W 对应的整机命令，评分指定 seed_17_C/joints/stage1/joints 和 skins/C 的模型，SH3 全图及运动、静态区域单独出表。

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'plans/DualRep_Dual/experiments_v3/scripts/run_v3.py'
& $py $run --host W --standalone-c
$gpu = (nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader).Trim()
& $py $run --host W --standalone-c --revision (git rev-parse HEAD) --gpus $gpu --execute
```

**本地验收。** 独立审查后补充了 C 父归档与背景哈希检查，恢复排除旧 fork。V3 合成测试 66 项通过。5080 临时合成 CUDA 联合渲染从零更新 9 步，在第 3、6 步保存重载，背景速度与前景偏移梯度非零。日志管道返回非零，直接复跑 Python 退出码为 0，仍有临时内核缓存写入警告。记录见本地 DualRep_Dual/tests/C006.log。5090D 队列仅预览，未验证真实掩膜、正式训练或效果。

<a id="v3-c007"></a>

### V3-C007 · 5090D 六项队列（2026-12-29）

恢复原定 Cook50 A/H、Flame50 A/H，再追加 Cook50 C、Flame50 C。替代 C006 的默认调度，仅 C 使用独立前景骨架和自由背景，算法与检查点格式不变。A/H 仍在同一场景的 seed_17 下复用骨架及 500 步预热，C 只访问 seed_17_C。旧 --standalone-c 保留给只补 C 的情况。

在已同步本提交的 5090D 主仓库运行以下命令。去掉 --execute 可仅预览。

```powershell
& .\.venv\Scripts\python.exe plans/DualRep_Dual/experiments_v3/scripts/run_v3.py --host W --all-w --execute
```

自动固定启动时 HEAD，若多张卡则加 --gpus 指定一个 UUID。C007 旧版默认 --data-root F:\datasets\Neural_3D，--external-repo E:\3dgs-exp\FreeTimeGSPlusPlus，--checkpoints-dir E:\3dgs-exp\checkpoints。每场首次使用时提取训练机位并执行 RoMa 初始化，已有封印交由训练入口校验。数据准备日志在 prepare/logs 下。该场失败时保留记录并继续另一场。

--all-w 明确选择完整六项，不按时间预算裁剪。默认不要求硬件收据，未实测五天内能否完成。显式提供 --admission 时先校验原四项 A/H 的硬件收据与预算。仅 C 不依赖共同预热。中断后用原提交和原命令恢复，保留 failure.json 的分支需先排查。回退可沿用 --units W_CAH W_FAH 及原准入参数。
本机 Python 入口已预览六项，V3 合成测试通过。DualRep_Dual/tests/test_v3_w_queue.py 模拟了全部完成和 Cook50 准备失败两条路径，核对了 C 无预热且 Flame50 可独立继续。未运行真实 5090D 训练。

<a id="v3-c008"></a>

### V3-C008 · 5090D 直接运行 RoMa（2026-12-29）

沿用 C007 六项顺序和启动命令。默认读取主仓库 data/Neural_3D 下的 cook_spinach 和 flame_steak。可选 --data-root、--checkpoints-dir 在切换工作树前转换为绝对路径。若明确传 --external-repo 则仍走旧外部环境。未传时，W 机 common-grid 直接使用 DuoGS 主仓库 .venv 和 PyTorch，不运行 FTGS++。训练、分区、损失及 checkpoint 格式不变。

首次准备时需要 uv、Git、FFmpeg、FFprobe 和网络。roma_setup.py 将固定的 RoMa 推理依赖装到权重目录的独立子目录，不替换训练环境中的包。权重目录默认在 DuoGS 同级 checkpoints。缺失的 roma_indoor.pth 和 dinov2_vitl14_pretrain.pth 从模型发布地址下载，按本机已核验权重 SHA256 检查，拒绝覆盖不匹配文件。匹配进程仍离线执行。已有训练封印走原校验。准备失败查对应 prepare/logs，提取和初始化日志按模块分名。

本机 5080 使用真实四训练机图像、已有权重和临时目录完成两场初始化，未运行长训练。Windows 沿用 RoMa 的非 Linux 相关性计算路径。首次试验遇到 uv 默认缓存锁权限问题，改为临时缓存。合成测试发现同名日志冲突，已修复。权重下载校验使用模拟数据测试，未实测 5090D 的外网。回退到 C007 需要恢复外部环境。

<a id="v3-c009"></a>

### V3-C009 · Linux 复用本机 V2 数据（2026-12-29）

[独立入口及恢复命令](linux_launch_v3.md)使用 run_linux.py 和 DualRep_Dual/v3/linux.py。主仓库有 .venv 时直接使用，缺失时将它链接到当前 Conda 环境。run_v3.py 提供共用的固定提交工作区，operations.fixed 支持 Git 返回相对路径。queue.execute 在 Linux 直接启动模式下先在第一张卡完成 Joints 与 warmup，再调度三个 Skins 队列。此模式接受全部八项，不执行硬件准入与时间预算裁剪。保留原有按准入清单执行的入口。未调整训练配方、损失、梯度或 checkpoint 格式。已有批次沿用原始提交和 GPU 顺序。

此前直接调用 dataset.actor 会访问生成端 Windows 的原始 init.ply。新增 V2 导入路径按本机 init_evidence.json 和 v2_inputs.json 复核生成与消费记录、训练分区、标定和首帧点云，同时核对仓库冻结的 168 张原图、相机参数和 points3d.ply。原始 init.ply 的路径只保留作历史信息。标定输出采用与 5080 参考相同的换行，确保跨机评分的输入指纹一致。原生 V1 准备路径仍检查原始 init.ply。两端 train_seal 的来源记录不同，不能互换作同一断点的训练输入。

本机 CPU 验证使用 output/DualRep_Dual/v2/actor4_bass_074_115/incoming/Linux3090/shared，在临时目录生成并再次读取训练输入。与 run_queues/dualrep_v3_c001_accept_20261228_150414/r3_bass_prepare 对照，171 个文件哈希及 placement_fingerprint 全部一致。首次在 Windows 预览 Linux 命令因解释器目录差异失败，修复后 Linux 八项和 5090D 六项预览均通过。V3 CPU 测试通过 74 项，包括 test_v3_linux.py 模拟调度、恢复和校验失败。尚未实测 Linux GPU 训练、吞吐和跨机评分。
