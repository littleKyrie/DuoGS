# V2-D010 Binding 性能剖析与最小优化验收

本页是 **工程诊断**，不替代 [results_v2.md](results_v2.md) 的科研结论。既有实验使用原执行代码、模型与原始配置；本页新增的性能路径只供之后获批的实验使用。没有重训正式 Actor4 模型，没有修改 SSIM 默认设置。

## 1. 原训练实际开销

各 Binding 子臂均从共同预热第 500 步分叉，连续到第 30,000 步；下面是各自的 `cache.json.stage_seconds`（含阶段内准备与检查点开销）除以 29,500。显存是训练中 PyTorch 的实际记录峰值 (GiB)，**不包括全部显卡使用量**。同一个 5090D 的重建预热和字段来源不能重复计入主实验。

| 主机 / 子臂 | 小时 | 平均墙钟秒/步 | 分配峰值 GiB | 保留峰值 GiB |
|---|---:|---:|---:|---:|
| 5080 A-safe-A | 34.652 | 4.229 | 0.886 | 1.990 |
| 5080 A-safe-G | 35.783 | 4.367 | 0.886 | 2.021 |
| 5090D G-A | 42.418 | 5.176 | 0.887 | 2.020 |
| 5090D D-A | 40.227 | 4.909 | 0.887 | 2.045 |
| 3090 A-safe-D | 85.712 | 10.460 | 0.635 | 1.113 |
| 3090 A-safe-X | 86.191 | 10.518 | 0.638 | 1.201 |
| 3090 A-safe-D-same | 87.128 | 10.633 | 0.640 | 1.141 |

- 5080 原队列的 prepare 34.42s，M1 synthetic 0.24s，perturb 42.95s，六项 Motion 各 2542–2565s（42.4–42.8min）。A-safe 共同预热 1910.64s（队列墙钟 1947.15s），场逐帧计时合计 215.804s（队列墙钟 257.11s）；G 预热 1904.51s，场 210.969s。5090D 成功包对应 G/D 预热 2367.97/2442.41s，场 234.382/231.149s。Linux 共预热 3943.65s，场 406.948s。没有将历史失败尝试的耗时混入这些单次成功分支。
- 轨迹缓存已生效：各成功分支都只有 42 次轨迹读盘，校验读取约 0.18–0.78s；这不是冻结场或图像的读盘计时。
- Linux `logs/batch.log` 显示 D/X/D-same 同时启动，各自 GPU 0/1/2，随后正常完成，合计所占日历时间与三臂串行不同。共享 CPU、内存带宽、存储可能限制并行吞吐，但没有同机 3090 串行对照及连续资源监控，不把 10.5 秒/步与某一资源直接归因。5090D 路径也未显示更快，不能据此认定 GPU 性能排名。
- 5080、5090D 签名记录 Torch 2.7.0+cu128，训练 `utils/loss_utils.py` 字节 SHA-256 相同（e44f13667b52a02d172ab5540fa3b0760c3b6942f80bf734ea4403d2f641fac3），历史工作区开关 false；Linux 签名实际 Torch 2.1.2+cu118，loss 文件 SHA 不同（298452bdd7220bdf737c6e2bbf2129d752cc6e63a3ed533ea93c10ba559a625f），交接记录用户开启 fused-SSIM。缺少 Linux 每次运行时 dispatch 的独立日志；评分统一在 5080 采用固定评分后端，不能把评分的 `ssim_fused=false` 当作 Linux 训练后端证据。非融合 SSIM 仍在 CUDA 图像上执行 PyTorch 卷积；不能直接宣称融合版更快或稳定。未保留连续 GPU 利用率曲线，显存较低不等于 GPU 利用率较低。
- Windows 历史 OpenBLAS 原生访问冲突、torch_cpu.dll 访问冲突、eigh 不收敛、X 迭代异常与 D-same 数学检查异常分别保留，不做同源断言；缓存减少重复分解，**不是**对崩溃根因的修复承诺。

证据路径均以 [V2-D010 交接](actor4_direction_runbook.md) 为准：两份本地历史目录、两份 5090D 输出包、Linux3090 的 binding/A-safe；队列阶段用时由原 `experiment_status.json` 复算，成功分支的末态 JSONL 与 `cache.json` 交叉核对。

## 2. 根因证据：复放实际采样而非猜测显卡速度

从 5080 A-safe-A 的签名 `seed_record.camera_sampler_seed` 开始，按每步先后两次 Python `random.choice` 生成 30,000 个帧/机位，原训练日志 295/295 条逐行匹配。取分叉后的 29,500 步：

| 旧路径 | 可从代码与采样直接复算的量 |
|---|---|
| BindingRuntime._frame 单帧算子缓存 | 681 次同帧命中（2.31%），28,819 次 miss。各次 miss 读取冻结 NPZ、SHA 校验、解压与组装，然后对 120,000 个 3×3 块反复做 PSD/谱/闸门检查及方向算子分解。42 个 NPZ 共 960,289,896 B，按抽样累计文件长度 658,850,772,396 B（613.6 GiB）；**不是实际物理磁盘流量**。 |
| LocalMapping.get 的 CPU 计算与双帧映射缓存 | 原配置容量 2。用训练实际 current → temporal neighbor → current 请求次序进行 LRU 模拟，88,500 次请求中 56,164 次 miss。一次 miss 有候选展开、过滤、传输、加权、SO(3) 投影等 CPU 运算。 |
| 图像 | 原 `image_cache_views=0`；每次解码PNG、RGBA/LANCZOS缩图和 RGB 合成。168 张正式训练 PNG 共 147,953,060 B，抽样累计长度约 24.21 GiB；物理读盘与时间需另测。 |

## 3. 真实字段短重放（CPU，未启动训练）

脚本 [d010_binding_profile.py](../scripts/d010_binding_profile.py)，从已有 warm checkpoint、原场 index SHA、冻骨骼与训练图像只读装载，以原前 3 个不同帧/机位（95/60.png、93/60.png、83/0.png）循环 3 次，共 9 次。模型位置为 CPU，Torch 2.7.0+cu128、NumPy 1.26.4，Torch 2线程 / OpenBLAS 1线程；不调用 CUDA。相同输入、独立构造模型，比较每次算子 B/K/g/T 哈希、非零确定性 raw 偏移的 loss/gradient 哈希及 gate、谱等统计字段，9/9 全部严格一致。比较的是旧路径开关=0 和新路径开关=2048 MiB / 映射42帧，不是重新训练。重复帧是专门构建的可复现性能序列，不代表全训练采样分布。

正式第二次 CPU 实际运行（退出 0）独立保存在 `output/DualRep_Dual/v2/actor4_bass_074_115/analysis/performance/cpu_same_state_d010.json`，SHA-256：691c033072a36fd3f5537092ec959cc730ac8f5a578e2d30feabe3bcf53624d9。首次探索未归档独立 JSON，工具执行记录为 34.7691→11.6900s，方向一致；以下以第二次的可溯源原始 JSON 为唯一正式数字。

| 时间统计 (秒，9 次请求之和) | 旧路径 | 新路径 |
|---|---:|---:|
| mapping current + neighbor | 32.4262 | 11.1475 |
| BindingRuntime 内重复查询映射 | 0.000119 | 0.000051 |
| 验证 mapping/owner hash | 0.0750 | 0.0770 |
| 读冻结场 bytes | 0.0403 | 0.0135 |
| SHA | 0.0768 | 0.0262 |
| NPZ 解压、归属验证、gate 构建 | 0.3490 | 0.1232 |
| NumPy 算子构建 | 2.8789 | 1.0046 |
| 统计量 | 0.0342 | 0.0090 |
| CPU tensor 构建 | 0.0142 | 0.0053 |
| 整段同状态位置损失与梯度重放 | 36.0862 | 12.5409 |

算子缓存取得 6/9 次 hit（旧版是 0/9）；新缓存 3 个 frame 的保守保留字节预算 139,680,000 B。正式复算约 2.88× **仅针对 CPU 重放工作负载**，瓶颈首先是高频映射重建，其次 NumPy 算子；NPZ/校验/统计在同机热盘短测占比较低，不移除。CUDA 搬运、渲染、SSIM、反传和训练 optimizer 未纳入本段 CPU 数字；不能据此许诺整组 35 小时变成 12 小时，也不能把 CPU tensor 时间当 GPU 传输时间。这个短测不是稳定的系统资源利用率曲线。

图像解码额外独立测 9 次：现有图像 cache 容量 0→3，1.6798→0.5954s，9/9 RGB 哈希相同（含哈希计算）。当前只建议下次预先设定图像缓存，不主动改已签名配置；42×4 张图像半分辨率以 float32 RGB 计约 1.04 GiB，上下游配置和可用 RAM 决定容量。

复现命令，仅 CPU：

```powershell
Set-Location E:\3dgs-exp\DuoGS
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:CUDA_VISIBLE_DEVICES=''
& .\.venv\Scripts\python.exe -B -u plans/DualRep_Dual/experiments_v2/scripts/d010_binding_profile.py --root 'E:\3dgs-exp\DualRep-V2-runs\actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7\outputs' --group D --unique 3 --repeats 3 --threads 2 --out '<新建的独立JSON路径>'
```

不要在同一 PowerShell 窗口继续 GPU 训练前保留 CUDA 隐藏设置；本命令只用于 CPU 短测。

## 4. 最小实际改动与验收

仅修改 V2 专用 `DualRep_Dual/v2/binding_runtime.py`，新增两项显式运行选项：

- `DUALREP_BINDING_CACHE_MIB`：非负整数，0 保持旧版一个活动帧；大于 0 时，运行实例内 LRU 按保守合计存储量（已验签源数组、owner/ref、实际 B/K/g/T tensor、D/X 审计 tensor 预留）限制驻留。不是额外读取其他数据。超出预算只保留活动帧，或正常 LRU 淘汰；每次 miss 重新读并验签。模型不支持 relocation；不会跨模型实例混用。每次取用仍核实实时映射字节哈希和 owner/ref；原光度与绑定损失、所有数值分解与谱检查、反事实统计及数学容差保持不变。缓存的是不变算子，不缓存训练中的偏移及梯度。
- `DUALREP_BINDING_MAPPING_FRAMES`：非负整数，0 保持原配置，非零限制为不大于本次帧数的 CPU mapping 容量。映射、方向算子分别缓存，优化不改变随机抽样、阶段预算及科学配方。运行开始/结束 stdout 显示选项、cache hit/miss、分段 host-wall 时间与保留字节量；这些是性能记录，不进入旧科学日志。
- 42 帧 / 12万图元时，按实际 3 帧 charge 乘 14，算子 cache 约 1.82 GiB（含 CPU 与 GPU tensor、反事实预留，并非全部显存）；若使用完整 CUDA 42 帧，设备端常驻 tensor 最大约 0.86 GiB（尚待真实 GPU 峰值复测，映射/其他激活另计）。CPU 42 帧 mapping 根据字段的张量形状与 dtype 约 0.925 GiB；不含内存分配器和临时张量。单主机多个任务按实际 RAM/VRAM 选择容量。

CPU 验收命令（14 项，全通过）：

```powershell
& .\.venv\Scripts\python.exe -B -m unittest DualRep_Dual.tests.test_v2_binding DualRep_Dual.tests.test_d010_binding_cache -v
```

仓库 AGENTS.md 规定 `DualRep_Dual/tests/` 保留本机并由 .gitignore 忽略。这 14 项是本机 CPU 合成检查，不能声称 clean worktree 中自动存在；不强制添加测试目录或额外复制 fixture。真实字段独立复放脚本 `d010_binding_profile.py` 是面向新工作区的可复算入口。

新增测试在三帧切换并回访条件下覆盖 A/G/D/X/D-same/Add/U 全臂，同状态 loss/gradient `torch.equal` 且三个遥测 JSONL 字节一致；修改缓存帧映射拒绝；模拟预算淘汰后修改 NPZ 则再次读取拒绝。CPU 真实重放进一步排除了两行合成 fixture 的规模外推风险。没有验证网络/存储物理 I/O、渲染梯度传播的全训练稳定性或整个训练的耗时；同状态真实 CUDA 复验见下节。历史签名、旧 worktree、训练产物未修改。


### 4.1 真 GPU 独占窗口复验（已执行）

在两份历史终点评测复算和独立恢复短测完成后，独占 RTX 5080，运行 [d010_binding_gpu_profile.py](../scripts/d010_binding_gpu_profile.py)。以同一个 5080 A-safe 共同预热、冻结场和训练图像，D 臂前两个不同帧/机位（95/60.png、93/60.png）重复三轮；旧/新各 6 次，原始真实 CUDA rasterizer、重建损失、时序与方向正则、真实 `loss.backward()`。为使方向机制可触发，每个独立模型设置完全相同的确定性非零 raw offset，不执行 optimizer.step 或更新权重。Torch 2线程、BLAS 1线程；设备0独占；实际 `loss_utils.USE_FUSED_SSIM=False`。严格预置比较门槛：render atol 2e-6 / rtol 2e-5，梯度 atol 1e-6 / rtol 1e-3，loss/分项绝对 2e-6，算子字节哈希要求相等。

**结果：退出码 0，6/6 算子哈希相同、渲染及全部 loss 分项最大绝对差 0，54/54 参数梯度通过，最大绝对差 4.3656e-11。** 原始 JSON 证据在主仓库 `output/DualRep_Dual/v2/actor4_bass_074_115/analysis/performance/gpu_same_state_d010.json`（SHA-256：4059ca3ed5aa77f95daa69a11f80b3907624a1a64766d14dd2bc161d7059ddb0）。

| 6 次同状态复放 host-wall 计时 (s) | 旧缓存 | 新缓存 |
|---|---:|---:|
| 图像读取及 Camera→设备 | 1.112 | 1.072 |
| 当前帧映射与位置前向 | 10.567 | 3.645 |
| 相邻帧映射与位置前向 | 9.992 | 3.371 |
| CUDA render | 0.024 | 0.009 |
| 图像重建损失 | 0.039 | 0.033 |
| Binding 正则/完整审计 | 2.732 | 1.176 |
| 反传 | 0.400 | 0.193 |
| 额外独立 SSIM forward (不计入 loss) | 0.177 | 0.094 |
| 完整短测循环（含记录与同状态比对数据收集） | 25.250 | 9.769 |

总计墙钟短测 **2.585×**。旧逐次计时 4.963/4.092/3.925/4.027/4.004/4.031s，新 4.652/4.098/0.210/0.225/0.200/0.208s：cold frame 的首次构建成本基本仍在，回访才显著减少。Cuda event 的同步窗口跨度原始 JSON 逐项可查，CPU 等待可能影响事件跨度，因此不是 SM 活跃时间；SSIM 实际同一非融合后端，观察到的时差可能来自初次 JIT/热启动，不归因于更换 SSIM。运行仍见 torch 临时 kernel cache 写入警告，与历史一致，未因此更换系统配置。训练用 SSIM/渲染后端未改。

- 真实算子 cache miss 6→2，hit 0→4；Tensor 构建/传输的 host wall 0.0297→0.00976s；NumPy 算子 1.915→0.633s。原几何、归属及 SHA 检查保留。
- PyTorch 分配峰值 781,598,208→795,034,624 B（约 +12.8 MiB），保留峰值 851,443,712→880,803,840 B（约 +28.0 MiB）。这里只涉及两个已缓存帧，不能当作 42 帧驻留的实测峰值。 
- 同一物理卡 1s nvidia-smi 样本 27/11 个，阶段含模型装载；平均 GPU utilization 0.26%/1.18%，采样峰值 2%/6%，最大整卡显存 2904/2932 MiB。WDDM 秒级样本容易漏掉短 kernel、不能代表全训练 GPU 硬件利用率；但结合分段时间及长 CPU 映射计算，表明这段实验处于显著 CPU 等待。不是三卡资源竞争的直接测量。

复现（需要明确授权的独占单 GPU，**不调用正式训练**，输出必须新建）：

```powershell
Set-Location E:\3dgs-exp\DuoGS
$env:CUDA_VISIBLE_DEVICES='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
& .\.venv\Scripts\python.exe -B -u plans/DualRep_Dual/experiments_v2/scripts/d010_binding_gpu_profile.py --root 'E:\3dgs-exp\DualRep-V2-runs\actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7\outputs' --out '<新建的独立JSON路径>' --threads 2
```

验收边界：真实 CUDA 同状态正向、反传及数值遥测通过；不代表完整预算的运行速度、42帧全缓存峰值或偶发崩溃已经修复。另有本轮恢复组真实短测负责验证完整状态恢复与 optimizer 更新，不与本项性能复放混同。

### 4.2 实际输入与执行源码 SHA-256

两次正式性能重放只读取同一 5080 历史 `E:/3dgs-exp/DualRep-V2-runs/actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7/outputs/` 下的输入；场帧文件的字节逐次 miss 核实，轨迹所有分片核实完整。以下是执行后的只读字节校验（不是新增训练签名）。CPU 和 GPU 输出 JSON SHA 已各列在对应小节。

| 文件（历史输入相对上述 outputs；代码相对主仓库） | SHA-256 |
|---|---|
| bind-A-safe-warm/stage2/checkpoints/step_000500.pt | 3f3cd6ec8371f32ec45e4674089e58f793fe9b7dc9050c2066f27cd29fd1b120 |
| bind-A-safe-field/index.json | bb4b45d52318fbce3af6d67435b8eaf339bb5ec6fe3ce6f7757bc87c24b294a8 |
| motion-A-safe/stage1/joints/index.json | de37dc9c0cf0f097850b561d5c917c94f6c101d4a5b7239c0914f1fc84ad7f7d |
| bind-A-safe-A/run.json | 645cd6240016ac77505f836c68a8d4ca8c96cbb60a733821821be0b50646b9a1 |
| prep/train/v2_inputs.json | b2c7acd24febb006539bc385c43e1930c51e03b670af94eae2eaf09e4dfbe1a2 |
| prep/train/95/60.png | 0e0c1c66f3cac4cda12dd5e69d98ccd27be84517f9fcf01ef84d54c39002e84e |
| prep/train/93/60.png | 0c0b7a53903699db88157523275da53d9ff2d0da62f22d4fa16cb3f688b27bdf |
| prep/train/83/0.png | ba9540033e085d4d7c426b166e67cd705183f585b113c1474aaf75f6e72a18ae |
| bind-A-safe-field/frame_95.npz | 5655434f651ce38f890a1f55b75a80f1edb6575ca9fca0869cffcbbfdbaf01f3 |
| bind-A-safe-field/frame_93.npz | 85dd18c30bc1d522eb09ce676478beda2de773e25a4cd87d305c9d4f26149b91 |
| bind-A-safe-field/frame_83.npz | 7e3fa60f34f067a10e820624ef9e25adf9aca568e26107f91212abb8587affda |
| DualRep_Dual/v2/binding_runtime.py | daf6e160c3ad60ab0d7df4ab695e700742494494b10b1ab6ef34506c8b2ca3d1 |
| plans/DualRep_Dual/experiments_v2/scripts/d010_binding_profile.py | d8804aa045022d6f4222e22f091f6f37c0a3f7531138e53a78dabfedc2df9a4 |
| plans/DualRep_Dual/experiments_v2/scripts/d010_binding_gpu_profile.py | 6544b482b356730b5c29841f6a4baac4fcf67d297735fd8b08abcba938b9cce1 |

## 5. 下一批前的操作建议与验收门槛

1. 本次同状态真实 CUDA 复验已通过。下一新实验仍建议在冻结 worktree / 临时目录、原 .venv 下做 5–50 步带 optimizer 更新的同源短测（尤其使用实际扩展后的42帧缓存预算），核对损失、梯度、参数更新和显存；同步计时不当作生产吞吐。若用户选择切换 SSIM，单独记录同硬件前向及反传差值与用时，不混为方向模块效果。默认 cache=0 仍保留便于回退，下一批可显式开启。
2. 优先选 42 帧完整缓存：在主机资源合适且正式对照固定后设置 PowerShell `$env:DUALREP_BINDING_CACHE_MIB='2048'` 与 `$env:DUALREP_BINDING_MAPPING_FRAMES='42'`（Linux 对应环境变量）。新实验的独立训练入口保持不变；选项可按数据规模和共享资源缩减。大规模场景采用容量上限而非全场无界载入。
3. 独立优化图像缓存、相机传参/传输与日志间隔须分别测量，先保持图像数值精确；清晰记录任何训练配置变化。默认不改核心数学，不用降低精度、修改 resolution 或删谱检查换性能。
4. 多卡主机利用独立 GPU 进程并行，不保证线程资源“自动独立”。先固定 GPU/配方测一进程，再测三进程的每臂时间、进程 CPU%、RAM、I/O 与 1s GPU utilization；根据 CPU NUMA/核心数调整 BLAS/Torch 线程和 cache，优先总吞吐而非盲目占满卡。三个 3090 的并行启动及成功完成是证据，但不足以证明此前瓶颈是多卡竞争。具体设备配置、fused-SSIM 开关由用户决定。
