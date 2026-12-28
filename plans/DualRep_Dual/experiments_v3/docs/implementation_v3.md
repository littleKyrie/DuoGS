# DualRep_Dual V3 实现蓝图、编码契约与出发前验收单

## 0. 改动索引与恢复入口

| 编号 | 日期 | 范围 | 影响、证据与恢复 |
|---|---|---|---|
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
