# V2-D010 原地恢复工程专项

## 使用口径（新训练，旧历史不迁移）

新的 V2 普通 Joints/Skins、`motion-train`、`binding-warmup` 与 `binding-train` 都写入同一签名下的完整运行态。中断后**使用原命令原参数，只追加 `--resume-in-place`**，不新建 run、不改配方或覆盖 `run.json`，不重新准备数据。已经完成的同签名 run 原地检查后直接返回成功。

```powershell
Set-Location E:\3dgs-exp\DuoGS
$py = ".\.venv\Scripts\python.exe"
$v2 = ".\plans\DualRep_Dual\experiments_v2\scripts\v2.py"
& $py -B $v2 inspect-training --out <原训练run目录>
# 举例：保持所有原始参数，包括组、输入、配置、分支父项
& $py -B $v2 motion-train --inputs <TRAIN> --config <CFG> --out <RUN> --group D --route F_M --resume-in-place
& $py -B $v2 binding-warmup --inputs <TRAIN> --config <CFG> --archive <JOINTS> --out <W> --warmup-step <N> --resume-in-place
& $py -B $v2 binding-train --inputs <TRAIN> --config <CFG> --archive <JOINTS> --warmup <W> --field <F> --group D --out <RUN> --resume-in-place
& $py -B $v2 train --inputs <TRAIN> --config <CFG> --stage joints --out <RUN> --resume-in-place
& $py -B $v2 train --inputs <TRAIN> --config <CFG> --stage skins --archive <JOINTS> --out <RUN> --resume-in-place
```

- 原有 `train --resume <checkpoint> --out <新目录>` 行为与 V1 的恢复入口保留。不允许混用旧分叉参数和新同目录参数。原 V2 历史产物仍由其匹配的历史实现/独立旧恢复入口读取；本实现不转换、不覆盖历史签名/模型。尤其**旧 Motion 没有全部 treatment 运行态，不能声称可恢复**。未出现第一份完整 checkpoint 的普通运行不能自动假定可回放；Binding child 若尚未提交子 checkpoint，可从已核验的唯一共同预热重新进入分支，并隔离未提交日志。
- `inspect-training` 是 CPU 只读检查，返回 `complete/recoverable/unsupported`、唯一进度（Joint frame/iteration/phase 或 Skin step）和可校验签名。`recoverable` 只是检查点、必要模型/优化器/RNG 结构、日志前缀、已提交 PLY 等局部复验，不保证训练环境或输入仍可恢复；真实训练入口会重新验证全配方、绑定场和输入。成功终点另有 `training_complete.json`，连接终点 checkpoint 及 SHA-256、完整归档/封签或 cache 产物及 SHA-256；Joint archive 核验逐帧 shard、source PLY 与 manifest。
- 正常选择原子发布的最新点：Joints `stage1/checkpoints/latest.pt`（另保留一个 `previous.pt`）；Skins 最大编号 `step_*.pt`，普通 Skins/预热可有 `init_skins.pt`。未提交的独占临时 `.tmp` 不算 checkpoint。正式最新件损坏时**停止，不默默退回**；inspect 报告最近可验证候选、进度和路径。若负责人确实决定回退，同一训练命令追加 `--resume-in-place --resume-checkpoint <候选绝对路径>`。只接受同 run 最近的有效较早候选，禁止越过有效最新点。较新的坏件、衍生 cache/封签/归档移动至 run 内 `recovery_tails` 保留；已经发布但完整性破坏的 `training_complete` 不自行改写。回退共享预热可能令已存在子分支的父散列不匹配，不能混用。
- 两个进程不能同时写一个 run（OS 互斥锁，退出/被杀自动释放）；不是系统后台服务。`Ctrl+C` 或被结束的进程不自动重启，独立调度才能另行发起恢复。正式日志只回收未提交尾段，旧尾段保存在 `recovery_tails/<timestamp>/`，不能混入统计。拒绝路径重叠、可写树链接/junction/硬链接与缺损已提交前缀。

## 保存的状态和一致性

| 类别 | 保存/恢复内容 |
|---|---|
| 原生 Joints | 模型、所有参数及 Adam、SH 及原 V1 附加状态、graph/ARAP、warp displacement、当前 frame/iteration/phase、相机采样顺序和剩余 camera stack、pipeline、EMA、Python/NumPy/Torch CPU/CUDA RNG、已完成 PLY 摘要与 per-frame scene/SH 元数据 |
| Motion | 上述全部；完成帧序列、固定图摘要、前帧 xyz/ID/已施加位移、首干预前状态摘要、last_iter、墙钟里程碑和持续时间、kernel 取证标志；提交的 frame JSON/curve 前缀、下一帧继承位移与 warp 交叉核对；0 步 probe 或已完成帧不会重复写 |
| 原生 Skins | 位置 construction/state、外观、optimizer/scheduler、实际 step、同样全部 RNG、场景与归档签名、已提交 train_log；轨迹缓存计数从提交点继续计，缓存内张量是只读派生物，冷启动重新验证读取 |
| 共享预热 | 原生 Skins 全状态，签名封存预热确切 step；终点 checkpoint 已保存而 seal 未发布时可以补 seal，而不越过预热边界 |
| Binding child | 核对唯一 warmup 与 frozen field、父/子独立签名；加载子 checkpoint 不冒充父，恢复真实 treatment step、U 对半径的特殊校验、全部日志（train/方向/总 offset 梯度/RGB 梯度），三种审计日志步骤一致。用于加速的映射/算子缓存不作为可训练状态，复建仍验证字段散列和映射 |

每份新 checkpoint 一次原子提交本身与日志前缀大小/哈希及所需 sidecars。先验证全部提交前缀再隔离未提交尾段，确保一条日志坏不会导致另一条日志被截断。恢复不会读取训练之外的图像；不把原始数据写入 run。checkpoint 采用独占临时文件、fsync 后原子替换；张量加载限定 `weights_only=True`，兼容已知旧 NumPy 数值标量（新 checkpoint 写 Python 原生标量），不回退到任意 pickle。仅适用于本机已核验的 run，不将签名当作可验证外部不可信模型的数字签名。

原 run 保持完整历史 provenance（Git、OS 与全部源码快照）；新恢复对训练闭包（DualRep_Dual、renderer/scene/args/utils、V2 单项 CLI）、配置内容、模型、数据、归档、字段、有效训练步骤与数值版本严格。无关 Git HEAD、Windows build、独立调度/评分脚本及相同内容配置路径的改变不阻断，另写 `recovery_receipts` 留证。绑定真实图像和标定源路径、身份、相机集与哈希，迁移数据/归档到不同机器、绝对路径重命名或 CUDA 可见设备布局、训练数值后端变化没有本轮等价验证，会拒绝不一致的实际配方。数值环境记录 Torch/CUDA/扩展、实际设备布局、CUDA driver API、cuDNN/TF32/确定性、SSIM 和关键 CPU 依赖。计时为提交前有效累计与恢复开销等记录，恢复停机时间不能混为科学等墙钟比较；GPU 峰值为各进程采样，不是全卡总占用。

## CPU 验证（2026-12-28）

```powershell
& $py -B -m unittest DualRep_Dual.tests.test_d010_resume
& $py -B -m DualRep_Dual.tests
```

新增测试覆盖：连续两次回收尾段、重复提交与终点封签、损坏正式最新件候选与显式回退、未提交 tmp 跳过、无关签名差异允许/实际训练代码变化拒绝、互斥、硬链接拒绝、修改已提交日志则整项拒绝、历史运行无协议拒绝、Motion 运行态两次序列化且校验 warp 和固定图。完整 CPU 回归 **198/198 PASS**（含原 V1/V2 测试、调度、缓存；未跑 GPU 长训练）。

## 真实 RTX 5080 断点短测

真实 Actor4 训练机位 0/24/30/60，只复制 74/75/76 三帧到独立 smoke 根，半分辨率白底；种子 17，配置从 actor4_direction_smoke.yaml 继承，Joints 5+5+5 步（未发生长程增密，点数 19,393），每2步 checkpoint，Skins 128 槽、10步、4步共同预热，每2步 checkpoint，逐步日志。以下是不同类别的工程验证，不是完整科学实验或 13 组效果数据。实际用 `os._exit(73)` 模拟被杀，单独开启进程再用真实训练 CLI 恢复。

| 类别 | 首次和再次中断/安全进度 | 终点 |
|---|---|---|
| Motion D | 第74帧第4步提交前→74:2；75帧5步完成后 checkpoint 提交前→75:5 in_frame；第76帧2步提交后→76:2 | 76:5 frame_complete；inspect complete |
| 普通 Joints | 74:2 in_frame 已提交；75:5 frame_complete 已提交 | 76:5 frame_complete；inspect complete |
| 共同预热 | step2 已提交 | 4；inspect complete |
| Binding D | step6 已提交；8提交前→从6再次恢复 | 10；inspect complete |
| 普通 Skins | step2 已提交；6提交前→从4再次恢复 | 10；inspect complete |

**数值、状态与日志核证：**

1. Motion 14 条 curve 记录的 frame/iteration 键唯一（实际 wall_mark 随用时）；75 帧 19,314/19,393 点确实超真实方向位移差阈值。第二次中断写出了未提交的 `frame_75.json`、`kernel_gate.json`、第75帧 PLY；三个文件隔离保留，重播 PLY 的 SHA 完全一致。未提交取证与恢复后取证的 D/X 反事实范数各分位/最大绝对差至多 **2.135×10⁻¹²** world，预测位移范数至多 **3.627×10⁻¹²**；field、applied SHA 不同，不能声称绝对逐位确定性。首帧无历史、末帧不预测、治疗实际触发均保留。已提交下一帧 displacement、固定图和状态摘要通过运行态校验。
2. Binding 的 5–10 训练日志及三个梯度日志步号完全一致且不重复。中断后隔离的 7/8 两步，train_loss/terms/frame/camera 与三个梯度日志的每个字段重放 **0 差**（train_log 的 CUDA 峰值单列，不参与计算等价）。普通 Skins 的 5/6 两步同样除峰值字段外 0 差。
3. 对共享预热与独立普通 Skins 真实 checkpoint step2/4 做 CPU tensor-tree 逐项比较：完整 Python/NumPy/Torch CPU/CUDA RNG 与 scheduler 完全一致；position 的 14/14 个张量完全相等；appearance 最大绝对差 **9.313×10⁻¹⁰**（step2 5/6 个张量逐位相等、step4 4/6）；optimizer 15 个状态张量中 7 个逐位相等，step2 最大绝对差 **2.274×10⁻¹³**、step4 **2.842×10⁻¹⁴**。这是独立短程训练/恢复间的实际浮点小差，不是证明所有模型参数全等，也不以重新计算 RNG 代替原始状态读取。
4. 最终补充的固定图守卫、累计轨迹缓存计数及数值环境签名版另在相同三帧短预算验证一次 Motion（75帧完整→76帧）、warmup（2→4）与 Binding（6→10）。历史科学输出始终未写；摘要中保留各次 run.json 的训练源码实际 SHA、终点封签、原日志 SHA 与实测复算差。

**限度。** 没有做长训练、全 42 帧闭环、driver/跨机器等价、原断点缺失旧 Motion 历史恢复、所有 Binding 臂及所有实际数据上的 GPU 复现实验；不能把短程数值一致性外推为绝对 CUDA bitwise。当前 3090 Linux 执行仅有共享实现/CPU 路径依据，没有本轮当地 GPU 实验。所有科研效果维持 D010 结论和冻结边界。

## 如何重跑短测

复用 [d010_resume_gpu.py](../../../../DualRep_Dual/tests/d010_resume_gpu.py) 的受控进程中断包装（仅测试入口，不改生产代码）。例如对三帧新准备目录，使用 config 如上（`train.warmup_steps: 4`、`train.checkpoint_every: 2`、`joints.checkpoint_every: 2`）。每次选全新隔离根：

```powershell
# 原始训练机位与合法消费签名
$base = "E:\3dgs-exp\DuoGS\output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4"
& $py -B $v2 actor4-prepare --source "$base/data" --consumer "$base/run/stage1/manifest.json" --out "<TEMP>/prep" --frames 74 75 76 --split ring4 --seed 17
$motion = @("motion-train","--inputs","<TEMP>/prep/train","--config","<TEMP>/smoke.yaml","--out","<TEMP>/motion","--group","D")
& $py -B -m DualRep_Dual.tests.d010_resume_gpu before "74:4:in_frame" @motion
# 期望程序退出码 73；实际 checkpoint 74:2
& $py -B -m DualRep_Dual.tests.d010_resume_gpu before "75:5:frame_complete" @motion --resume-in-place
& $py -B -m DualRep_Dual.tests.d010_resume_gpu after "76:2:in_frame" @motion --resume-in-place
& $py -B $v2 @motion --resume-in-place
& $py -B $v2 inspect-training --out "<TEMP>/motion"
```

Skins 类似，以 `after 6`、`before 8` 代替 frame:iteration:phase；每个训练命令都按实际依赖指向同一个已验证的短测 archive/warmup/field。本轮原始模型、重复训练输入和 smoke 大件在验证结束后从独立输出根清理，正式场景仅留小型摘要：`output/DualRep_Dual/v2/actor4_bass_074_115/analysis/d010_resume_smoke.json`。历史训练数据无修改。

