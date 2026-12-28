# DualRep V2 · Actor4 内部开发操作手册（D004）

> **2026-12-28 更新：V2-D010 交接所列五个跨机终点已补评完毕。** 最新结论及固定产物见 [V2-D011 负责人报告](results_v2.md)，请勿重复启动训练或再运行构建全队列的 summary 脚本。下方 D010 是当时接手状态，不代表现状。

> 本页命令适用于已启动的旧批次，继续使用原路径。后续新增实验按 [V2-D007](implementation_v2.md#fixed-output) 统一写入主仓库 `./output/DualRep_Dual/v2/`，同组原地续训。

本手册不启动训练。D004 先验证 Actor4 的方向诊断、运动初值和局部绑定；独立三维真值仍未验证。C004 的 MV-Kubric 操作和已知失败保留在 [旧阶段手册](m0_m1_runbook.md)。任何写入使用新输出目录，不覆盖 V1。

<a id="actor4-handoff"></a>

## 2026-12-28 · 已收包，接手统一评测与分析（V2-D010）

### 当前数据与取证

主仓库 `E:\3dgs-exp\DuoGS`。本节用 R 表示 `E:\3dgs-exp\DualRep-V2-runs`，用 V 表示主仓库的 `output/DualRep_Dual/v2/actor4_bass_074_115`。两个 tar 已在 V 的 `incoming/` 下分开解包，无需重复传输或解包。原包尚在。以下路径均为原始证据，请只读使用。

| 位置 | 用途与识别依据 |
|---|---|
| R/`actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7/outputs` | 本机 prep、M1、六个 Motion 和 A-safe 下的 A/G，保留共同预热和字段。第一轮已删除失败子目录，旧队列状态不能代表全局完成情况。 |
| R/`actor4-5080-retry-20261222/score-*` | 5080 已有 8 份主表评分。Motion A-safe、Robust、V+res（目录 Vpres）、G、D、X 和 Binding A-safe→A/G。 |
| V/`incoming/5090D/actor4-5090D-6060b1a5998c443da3a50c4827d4e074/outputs` | 旧队列只取 prep 与 motion-G、motion-D。不要采用中断的 bind-G-A 或旧 G 预热。 |
| V/`incoming/5090D/actor4-5090D-d822f0b23fac45679a5e5fd1dcbd964c/outputs` | 成功队列。上一级 `source.json` 指向 6060，模式 rebuild-warmup。取本队列两套 warm、field 和 bind-G-A、bind-D-A。其 state 下 `experiment_status.json` 选中 10 项全部 completed。另两个预演目录不计入。 |
| V/`incoming/Linux3090` | `shared/prepare/train`、`shared/motion-A-safe`、`binding/A-safe/{warmup,field,D,X,D-same}`。三个进程均在 `logs/batch.log` 以 0 退出，末尾为 COMPLETE。 |

已用 CPU 的 `torch.load(weights_only=True, map_location="cpu")` 检查五个 `stage2/checkpoints/step_030000.pt` 的格式、步数、签名和骨架索引。五份 `stage2/train_log.jsonl` 的末步均为 30000。已复算 run 签名、输入摘要关联、各骨架及字段索引下 42 帧文件的 SHA-256、共享预热 checkpoint 摘要与各分支关联。Linux 骨架 `imported_from` 的签名和索引摘要对应本机 A-safe，逐帧索引记录相同。5090D 两个终点摘要与其原评分一致。此次未执行 GPU 渲染、重训或科研结论判断。

### 在 5080 执行的下一步

1. 读根目录及 DualRep_Dual 的 AGENTS、研究总纲、overview、plan、experiments、method、implementation。按 D004 和 `experiments_v2.md` 的原始判据做本轮开发分析。保留已有未提交工作，先检查 git status 与 worktree。禁止启动包含训练依赖的 run_v2_summary 或 all 队列。
2. 复用主仓库 .venv。旧工作区 `E:\3dgs-exp\DuoGS-v2-7a24132` 的文件与 5080 八份 `score_manifest.json` 中 scorer 清单全部匹配，主开发区的 `plans/DualRep_Dual/experiments_v1/scripts/actor4_bass_v1.py` 摘要不同。优先复用该评分实现。单独记录导入适配层和实际执行代码，原始记录不可伪造。用 `actor4_eval.py score` 和 `actor4_eval_report.py` 为基础实现只读路径映射，处理 run 的 source_path、骨架 motion_folder、终点 v2_run_root 和输入中的原机绝对路径。不要直接改写签名文件、关闭关联检查或修改训练算法。核实各机输入像素、相机、点云、预热、种子、损失实现与评分环境。跨机输入摘要不同，按语义验证并记录仍有差异的部分。
3. `read_scores` 已通过 5080 的 8 份和 5090D 的 4 份，均有 LPIPS、168 行且开发 GT 摘要清单一致。5090D 评分环境和源码记录与本机有差异。用 5080 对回传的五个 Binding 终点统一补评，5090D 的两个 Binding 原评分仅作复核，两份 Motion G/D 仅用于对应父项分析。已有 8 份先复用，若评分后端实质不一致，再统一重评受影响项。保留原始评分，按实际环境划分可比性。主表共 6 个 Motion、7 个 Binding，禁止重复计数。
4. 固定 74–115 帧、半分辨率、白底，训练 0/24/30/60，内验 3/37/50/56，不碰正式 heldout。报告 PSNR、前景 PSNR、SSIM、LPIPS 的整体、分段和逐机位表现。结合已有 M1、M2、M3 证据看方向预测、干预触发、门与梯度、低支持、失败帧及资源开销。主表之外列明未做和证据不足的项目。Linux D/X/D-same 共用预热，不能假设与 5080 A/G 也共用。按实际 pairwise_controls 报告，跨机评分统一无法消除训练差异。方向收益不能由渲染指标单独推出。
5. 新评分、汇总和图表放 V 下，保存可复算命令与清单。按科研问题写出结论、反例、证据边界及优先级，先更新专项记录，同步 overview。按 plan_v2 第 6 节逐项判断是否补 V2、收窄或停止方向、进入 V3 诊断。只给下一轮实验方案，未经明确指令不启动长训。

### 下一轮工程取舍与本轮收尾

- 按 D005–D008 和根 AGENTS 落实。新批次隔离固定 worktree、共用主仓库现有解释器、冻结实际配置、固定主仓库 output 分组、原地续训。单项可独立训练、恢复、评分，批处理只补失败项，区分预热分叉、断点续训与已完成复用。批处理跟踪子进程，完整 checkpoint 覆盖模型、优化器、调度器、随机状态和分支状态。自动恢复需验证真实中断、再次保存和恢复，防同一断点无进展循环，尊重手动停止。评分与汇总不得隐式重训。
- 先做性能剖析。比较 CPU/NumPy、I/O、逐帧算子构建、GPU、SSIM 后端和多卡共享资源，凭证据排序。设备与路径参考 `plans/DualRep_Dual/experiment_hosts.py`，按当时可用机器再分配。Windows 本机优先自动恢复，Linux 后台并行。Fused SSIM 由用户手动选择，核对实际后端，记录差异，勿据代码哈希或单次稳定性断言因果。
- 不优先深挖 Windows 原生访问冲突。OpenBLAS、torch_cpu.dll、特征分解未收敛、X 的迭代器异常及 D-same 的变换检查分别记录，不能归为同一根因。仅在可复现、阻断推进或损害正确性时升级排查。保留数据、父项、数值、泄漏和数学检查。避免无关 Git/系统版本、全环境一致性阻断，复用现有兼容工具。无需系统重启托管、常驻服务、额外虚拟环境或泛化调度平台。
- 第一轮已清理两个计划目录、七个失败子目录，手动续训目录此前已不在。下一轮清理在报告可复算且终点可加载之后。先核查并清理本机成功的 bind-A-safe-A/G 下可丢弃的非终点断点，排除任何仍被引用的文件。再处理已验证重复的 tar、临时导入副本和可确认归属本轮的无用转储。保留唯一模型、预热、骨架、字段、日志、评分、异常摘要和溯源记录。旧 R、旧 worktree 或整套归档只有在迁移后复测不再依赖原路径才考虑退役，勿直接整目录删除或波及其他实验。报告实际清理清单、空间与保留理由。

<a id="actor4-return"></a>

## Actor4 三机结果回传到 5080（2026-12-28）

这一步只收集产物。保留两台源机器的原目录，等评分通过再决定归档。不要用新队列的 `run_v2_summary.ps1` 补分，它会调度上游训练。

**5090D · PowerShell**　重启后的队列可能引用旧队列的 prepare、Motion 或预热。保留队列名和相对路径，排除 Motion 训练断点和两个 A 子分支的中间断点，保留轨迹、预热断点、字段、终点、日志和已有评分。

```powershell
Set-Location E:\3dgs-exp\DualRep-V2-runs
$dirs = @(Get-ChildItem -Directory 'actor4-5090D-*' | Select-Object -ExpandProperty Name)
if (!$dirs.Count) { throw '未找到 5090D 队列' }
tar.exe -cf actor4_5090D.tar --exclude '*/stage1/checkpoints' --exclude '*/bind-?-A/stage2/checkpoints/step_0[012]*.pt' @dirs
if ($LASTEXITCODE -ne 0) { throw '打包失败' }
tar.exe -tf actor4_5090D.tar | Select-String 'step_030000.pt$'
```

**Linux · Bash**　保留共享 A-safe 骨架、预热、字段、三组终点及训练记录。排除指向服务器原数据的目录链接，不跟随链接打包。

```bash
cd /mnt/data0/4DGS_Projects/DuoGS/output/DualRep_Dual/v2/actor4_bass_074_115
tar -cf actor4_3090.tar --exclude='shared/source/package/ring8' --exclude='shared/source/package/heldout' --exclude='binding/A-safe/[DX]*/stage2/checkpoints/step_0[012]*.pt' shared binding logs &&
tar -tf actor4_3090.tar | grep 'step_030000.pt$'
```

核对 5090D 的 `bind-G-A`、`bind-D-A` 以及 Linux 的 `D`、`X`、`D-same` 均有终点。重复队列按最终成功记录匹配，不能拼接不同运行的文件。将两个 tar 原样复制到 5080 主仓库 `output/DualRep_Dual/v2/actor4_bass_074_115/incoming/`。在该目录下首次解包时使用空的来源目录。

```powershell
tar.exe -xkf actor4_5090D.tar -C 5090D
tar.exe -xkf actor4_3090.tar -C Linux3090
```

解包后仍需在评分侧映射原始绝对路径，核对输入、骨架、预热、字段和终点的关联。保留原签名、模型与历史评分。现有 `actor4_eval.py score` 会核对原运行路径，不能直接把解包目录当原始工作区。按 5080 的 42 帧、4 个开发机位与 LPIPS 协议补评 5 组，再用 `actor4_eval.py report` 汇总。训练环境、损失实现与共同预热是否相同仍按实际证据标记。

<a id="binding-watch"></a>

## 5080 手动 Binding 训练的自动续训（C011）

当前 D 已手动启动。另开 PowerShell 窗口，执行下面一条命令。去掉 `-AutoResume` 只检查一次，不启动训练。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\3dgs-exp\DuoGS\plans\DualRep_Dual\experiments_v2\scripts\watch_v2_binding.ps1 -RunDir E:\3dgs-exp\DualRep-V2-runs\actor4-5080-manual-20261223-093508\bind-A-safe-D-from8500 -AutoResume
```

- 按 `--out` 匹配进程，默认每 60 秒刷新。仍有匹配进程时等待，不按日志静默时间杀进程。监控只跟踪这一组，不启动其他分组或评分。
- 进程退出且未完成时，读取本次最新的子组检查点。没有新检查点时沿用本次启动所用断点。原 `resume_binding` 的 CPU 预检通过后才执行 `--run`，使用主仓库的 `.venv` 和原隔离工作区。没有子组断点时需先手动从共同预热分叉。
- 默认同一检查点最多自动启动 3 次，出现新断点后重新计数。命令末尾加 `-MaxSameCheckpoint 0` 可取消此上限。预检失败、终态标记冲突或自动重试的错误尾部含非有限值等严重异常时会停止。最初手动窗口的错误输出仍要在原窗口查看。
- 保持监控窗口打开。计划手动停训时，先在监控窗口按 `Ctrl+C` 停止监控，再停止训练，避免被当作异常恢复。关闭监控或系统重启后，可使用同一条命令重新接管，没有安装开机任务。
- 旧恢复入口要求新输出目录。监控固定使用原路径加 `-auto` 的同级目录，`events.log` 记录启动与退出，各次尝试放在 `attempt_0001/` 等子目录，含 `checkpoint.txt`、`stdout.log`、`stderr.log` 及训练目录 `out/`。最终以 `COMPLETE` 后显示的目录为准，保留原文件，不拼接曲线。

## 从仓库根目录直接启动（C006）

以下 **每一行是一个独立选择，不是顺序清单**。无参数运行会真正执行 development，默认不包括可选组；各次新建独立队列。先用 `-DryRun` 看将执行哪些任务。若准备一次做完整轮次，只启动总入口一次，不要再逐阶段重复训练。整个流程不在调用此手册或导入 Python 时自动启动。

```powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$s = '.\plans\DualRep_Dual\experiments_v2\scripts'
& "$s\run_v2_all.ps1" -DryRun       # 新建计划并打印 argv；不跑模型
& "$s\run_v2_preflight.ps1"         # 仅准备和审计
& "$s\run_v2_m1.ps1"                # 数据准备、合成方向诊断与真实扰动
& "$s\run_v2_m2.ps1"                # 数据准备与六个独立 Joints 臂，不作评分
& "$s\run_v2_m3.ps1"                # 所需 Joints、共同预热、字段、非可选 Skins 子臂
& "$s\run_v2_summary.ps1"           # 新队列：会训练所需父模型，再评分与汇总
& "$s\run_v2_all.ps1"               # 开发全链：M1、M2、M3、内验与汇总
```

无参数时会在仓库**同级目录** `DualRep-V2-runs\actor4-时间-GUID\` 下保存 `plan.json`、`outputs\`、`state\队列ID\experiment_status.json`。开头打印这些精确路径。阶段默认展开所有必要前置；**只想读现成分数，不要用无参数 summary**，而用下面的原生 `actor4_eval.py report --scores ... --out 新目录`，或显式提供原计划、状态根、ID 和 `-Resume -Only report`。既有高级 `-Plan` 未给队列 ID 时保持预览。生成旧计划时未纳入新版科学产物协议，应重新生成；不把旧运行的文件伪装成新收据。

默认 development 是同一场景 42 帧，每个 Joints 臂 276000 排程步，Skins 每个骨架共同预热 500 步，子臂到总步数 30000；单卡串行。每个评分臂读取 168 个内部视图样本，评价专用 LPIPS 要求本机固定 AlexNet 骨干和 v0.1 线性权重，缺失显式失败，不下载。训练感知项仍为零。冒烟预设缩到三帧、单臂；显存、耗时、磁盘不能按三帧外推。若只想验证短链，运行 `& "$s\run_v2_all.ps1" -Profile smoke`；它也新建自己的目录。开跑长任务前先核验磁盘和单卡可用性。

首次收据前核对全部计划帧的产物和训练/评分记录，之后恢复继续验证整树哈希。报告文件写成并不代表实验成功：若必需评分或其祖先失败，原队列单独汇总也要非零并保留原因；不会补跑训练。严格配对以实际评分环境一致为前提，M2 还需 74/75 干预前状态和实测固定图一致；V+res/G/D/X 的共享字段对照另需首次实际预测使用的字段一致；M3 同骨架子臂需真正相同的预热及取证。独立从头训练多半只能判为 `same_recipe_only`，历史缺证不补造。M3 零基线梯度的相对量为 null，不视作无效假设。

## 一、输入核对和 M1：实际运行过的短路径

从仓库根目录在 PowerShell 中执行：

```powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = '.\.venv\Scripts\python.exe'
$scripts = 'plans\DualRep_Dual\experiments_v2\scripts'
$v2 = Join-Path $scripts 'v2.py'
$m1 = Join-Path $scripts 'm1_diagnostics.py'
$history = 'output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4'
$source = Join-Path $history 'data'
$legacy = Join-Path $history 'run\stage1\manifest.json'
$archive = Join-Path $history 'run\stage1\joints'
$out = Join-Path 'E:\3dgs-exp' ('dualrep-d004-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$frames = 74..115
& $py -B $v2 actor4-prepare --source $source --consumer $legacy --out "$out\prep" --frames @frames --split ring4 --seed 17
& $py -B $v2 audit --inputs "$out\prep\train"
& $py -B $m1 synthetic --out "$out\m1-synth"
$env:CUDA_VISIBLE_DEVICES = '0'
& $py -B $m1 perturb --inputs "$out\prep\train" --archive $archive --legacy-source $legacy --out "$out\m1-frame74-smoke" --frames 74 --samples-per-frame 1 --epsilon-scales 0.1
```

每条命令都应先核对退出码。数据审计应为 Actor4_Bass、训练机位 0/24/30/60、170 个文件记录（168 张训练图和两项清单/点云记录）、只按训练相机光心归一化。旧档只能取证，原训练图与标定没有历史字节签名。合成检查输出 `m1_summary.json`、`samples.csv`、`diagnostic.svg`；真实短跑另留 4 张未扰动渲染和方向字段。图像扰动只回答真实渲染敏感性，不预设弱轴响应一定最低。用 `--frames 74 94 115` 或显式 `--all-frames` 扩展，但这一轮不将全量标为已验证。全分辨率、全部帧/点的时间和显存不得用少量读帧直接替代。

## 二、对照纪律

- 开发内验仅 3/37/50/56。正式留出 2/4/8/11/15/17/21/28/38/74 不参与训练、内验或调参。
- A-safe 是 V2 安全基线，A-staged 与原生 V1 A 不等价。实验必须共同签名约束种子、点云、训练视图、预算和损失。
- H4a、真实轨迹方向和绝对表面精度未放行。仅有 NVS、局部位移或合成结果时，不写成几何真值改善。
- 先看连续短训与逐组触发，再按同一预热快照接 M3。C004 真实同种子波动与严格恢复失败仍有效，不能静默改为通过。
- 三层操作：底层 Python 单项可独立运行；PowerShell 与总队列仅包装同一 argv。缺父产物时提供准备命令，不自动长训。正则、评测和采样只有一个实现。

## 三、单项冒烟：M2-D 与内部评分

M2 的预测直到已完成两帧并且还有下一帧才真正触发，因此至少准备三帧。以下是已跑的工程口径，不是开发预算：

```powershell
$smokeCfg = 'plans\DualRep_Dual\experiments_v2\configs\actor4_direction_smoke.yaml'
$eval = Join-Path $scripts 'actor4_eval.py'
$generator = Get-Content -Raw (Join-Path $source 'roma_init_manifest.json') | ConvertFrom-Json
$devSource = Join-Path $generator.source_dataset 'ring8'
& $py -B $v2 actor4-prepare --source $source --consumer $legacy --out "$out\prep-three" --frames 74 75 76 --split ring4 --seed 17
& $py -B $v2 motion-train --inputs "$out\prep-three\train" --config $smokeCfg --group D --route F_M --out "$out\motion-D-smoke"
& $py -B $eval score --inputs "$out\prep-three\train" --source $devSource --run "$out\motion-D-smoke" --frames 74 --out "$out\score-D-smoke"
```

预期有签名的 `run.json`、`stage1/joints/index.json`、`motion/curve.jsonl` 与逐帧初值和触发记录。GPU 冒烟每帧排程 5 步，原循环末次不做 optimizer.step；3 帧合计 15 排程、12 个真实更新。先看 75 帧预测、76 帧进入下一步的状态。第 74 帧只用于验证评分链路，它尚未使用方向外推，不能用这一帧检验 M2 收益。评分输出应只有 3、37、50、56 四行，PSNR、SSIM、前景 PSNR 有值，未请求 LPIPS 留空。另需监测内验样本覆盖与签名；缺图、图像格式/标定不匹配、未知视图、分母不完整、NaN 或已有输出目录均应失败。

`motion-train --group` 可显式选 A-safe、Robust、V+res、G、D、X；同一对照组的停止条件与观测路由必须预先锁定。正式开发配置使用原始 42 帧，每组 Joints 排程 30,000 + 41 × 6,000 = 276,000 步；这不是实测耗时或资源承诺。完整训练需人工确认，且不要借用烟测配置。因果组目前使用全新连续输出，不把队列续跑当模型恢复。

## 四、M3、评测及可选队列

本轮接口把 M3 分为三个独立动作：`binding-warmup` 保存共同 A 的完整预热边界；`binding-field` 同帧采集冻结双层证据；`binding-train` 使用共同边界和索引启动显式组别。只能从实际 A-safe 分支的 Joints 和同一配方预热接续。已对共同预热和 A/D 分支做三帧单卡工程烟测，独立检查范围见交接证据。M3 请从单项烟测开始；不要把它混到普通 M2 冒烟中或误用正式配置。

汇总可以单跑 `actor4_eval.py report --scores <评分目录> --out <新目录>`；缺组用 `--not-run GROUP=REASON`。汇总检查指标的样本数、覆盖和缺项，不默认挑最高分。

队列规划和启动分开：`v2.py actor4-plan` 写一份签名计划（只生成命令，不启动）；`run_v2_m2.ps1` 和其他阶段包装只筛选同一队列，`run_v2_all.ps1` 展开总队列。两者均可加 `-DryRun`。恢复必须提供原计划、状态根、队列 ID 和 `-Resume`；如果必需产物损坏或已留下非完整输出，重新生成计划，用新输出目录和队列 ID，绝不覆盖旧目录。

### 只预览，不启动训练

```powershell
$pythonExe = (Resolve-Path $py).Path
$plan = "$out\development.plan.json"
$runDest = "$out\development"
$state = "$out\queues"
& $py -B $v2 actor4-plan --source $history --python $pythonExe --out-root $runDest --plan-file $plan --profile development --seed 17
& (Join-Path $scripts 'run_v2_all.ps1') -Plan $plan -Profile development -DryRun -Python $pythonExe
& (Join-Path $scripts 'run_v2_m2.ps1') -Plan $plan -Profile development -Group D -DryRun -Python $pythonExe
```

规划会新建计划文件，不创建任务输出；DryRun 不启动训练、不写队列状态。实测 M2-D 的单阶段包装和总队列筛选，得到同一 argv。M1-A 的原生命令、单阶段包装、总队列三路均产生相同的样本和非耗时报告。尚不能据此声称真实训练三路数值等价。同一台 Windows 电脑的显卡和输出路径使用互斥；计划 SHA-256 仅校验本地完整性，不证明计划发布者身份，只运行自己生成且逐项核对的计划。

在相关测试通过并由使用者决定启动后，将预览的 -DryRun 换为显式 -StateRoot $state -QueueId 'actor4-dev-01'，不传 -Only/-Group 即按计划执行。-WithDeps 会显式执行依赖，其中可能有长训；默认只引用已经验证的同队列父产物，缺依赖就阻塞。为某个手工产物复用另签独立计划，不能仅凭目录存在就跳过。
同一队列续跑使用原计划、同一输出根和 -StateRoot $state -QueueId 'actor4-dev-01' -Resume；这是对成功任务的内容校验，不是模型 checkpoint 恢复。异常硬杀后若看到未释放的队列锁，先核对日志、锁中的 PID 和残留进程；保留旧状态与输出，用新计划/输出/ID 重试，不自动删除存量锁或覆盖。丢盘、权限问题、失败的必需任务都会给非零退出，并保留原始 stdout/stderr。

### M3 原生手工入口：共用预热再分支

先有同一准备数据对应的 A-safe Joints 签名归档。下面脚本只用于烟测：输入必须是 74–76 三帧，配置用三帧 smoke，目录均用本轮新的外置路径。五步预热和每臂五步接续都计入预算，不得在完整 42 帧上套用烟测配方。示例从原仓根目录执行，沿用脚本顶部的变量。

```powershell
$smokeInputs = "$out\prep-three\train"
$jointA = "$out\motion-A-safe-smoke\stage1\joints"
$w = "$out\m3-warm-smoke"
$f = "$out\m3-field-smoke"
$branch = "$out\m3-D-smoke"
& $py -B $v2 train --inputs $smokeInputs --config $smokeCfg --out "$out\motion-A-safe-smoke" --stage joints --mode A-safe
& $py -B $v2 binding-warmup --inputs $smokeInputs --config $smokeCfg --archive $jointA --warmup-step 5 --out $w
& $py -B $v2 binding-field --inputs $smokeInputs --config $smokeCfg --archive $jointA --warmup $w --route F_M --out $f
& $py -B $v2 binding-train --inputs $smokeInputs --config $smokeCfg --archive $jointA --warmup $w --field $f --group D --gate strict --route F_M --out $branch
& $py -B $eval score --inputs $smokeInputs --source $devSource --run $branch --joints $jointA --checkpoint "$branch\stage2\checkpoints\step_000010.pt" --field $f --warmup $w --frames 74 --lpips --out "$out\m3-D-score-smoke"
```

每条退出码为 0 再做下一步。共同预热期冻结位置修正，第一子步局部项的值或梯度为零可以是正常情况；之后看 gate、K、局部损失、渲染位置梯度和最终检查点。可把 D 换 A 并另给全新输出，检查同一父边界和相同帧/机位采样，不复用已经存在的输出。同一 Joints 归档可配 G/X/D-same 做配对，但先确认运行预算，不能将冒烟结果写成胜负。字段只看训练机位；仅四台内部验证用于上述分数，不能把它称为绝对表面精度。

子臂只接受计划登记的同一共同预热、已验字段和雏形种子，保留优化器、调度器及 RNG。队列 Resume 不等于模型暂停再恢复。签名包含源代码和配置绝对路径，不要用候选工作树的 smoke 预热文件给原仓正式计划。2026-12-21 已有 [42 帧 A 臂耗时记录](implementation_v2.md#m3-performance)，其余组、三路真实训练数值一致性和科研结论仍待验证。

<a id="two-hosts"></a>

## 五、已有 5080 队列时，如何用第二台 Windows 主机并行

**适用范围**　以下是提前拿到开发结果的可选方案。2026-12-21 只在 5080 的原计划上验证过任务筛选，并在本机 CPU 核验了评分权重。尚未在 5090D 上训练、切换原队列或合并报告。若要求原队列 36 项都在同一份状态文件中成功，保持原队列运行。现有调度器不能热修改、跨机领取任务或导入外机收据。

| 主机 | 建议分工 | 理由 |
|---|---|---|
| 5080 | 继续当前 `bind-A-safe-G`，随后完成同一骨架的 D、X、D-same。保留原六组 Motion 和五组 A-safe 绑定评分 | 五组共用实测的预热和字段，保留同环境对照 |
| 5090D | 从本机 prepare 开始，分别重跑 Motion G、D，做各自的预热、字段、`bind-G-A` 和 `bind-D-A`，再评分 | 两个末尾的 A 指 Skins 使用 A 配方。前面的 G、D 是不同骨架，和 5080 正在跑的 `bind-A-safe-G` 不同 |

旧计划记录绝对路径和文件摘要，收据还记录主机及环境。准备数据绑定源目录的设备号、文件标识，预热签名包含显卡型号。复制旧 `prep`、`state`、预热或 checkpoint 到新主机即使盘符相同也不能当作同一运行继续。参见 `v2_queue.py` 的 `signatures`、`actor4_contract.py` 的 `verified` 和 `intervention.py` 的 `branch_parents`。

### 5090D 主机准备

1. 使用独立 Git 工作区，复现本轮提交 `7a241323947f20cafe50123b468e44cde75b1714` 与配置。原机环境见 `outputs/bind-A-safe-A/run.json`，Python 3.12.15、PyTorch 2.7.0+cu128。独立安装环境，核实光栅器和 simple-knn 扩展可用，目标显卡为进程的 `cuda:0`。不要复制原机虚拟环境。
2. 保留清单引用的真实绝对路径。本轮仓库在 `E:\3dgs-exp\DuoGS`，所需 V1 历史为 `output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4`（含 data、run/stage1）。还需要 `data\DualGS_Dataset\4K_Actor4_Bass\` 下的 `actor4_bass_v1_074_115` 数据包及 `image_white_undistortion` 原始来源。确认 `roma_init_manifest.json` 的 `source_dataset`、数据包 `manifest.json` 的 `source` 和 V1 消费清单指向实际文件。训练只读 0/24/30/60，内验只用 3/37/50/56。保留 heldout 隔离，防串用检查只取其文件身份。缺源文件时先恢复原始数据，禁止改签名或伪造目录。
3. 评分需要本地 AlexNet 骨干和 LPIPS v0.1 权重。以下命令在第二台机器 PowerShell 中执行，先检查再生成独立计划并预览，不启动长训。使用与总入口相同的 Python 队列，避免依赖本机的 PowerShell 脚本签名策略。

```powershell
Set-Location -LiteralPath 'E:\3dgs-exp\DuoGS' -ErrorAction Stop
$py = (Resolve-Path '.\.venv\Scripts\python.exe' -ErrorAction Stop).Path
$s = 'plans\DualRep_Dual\experiments_v2\scripts'
$src = 'output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4'
& $py -B -c "import sys,torch,simple_knn._C,diff_gaussian_rasterization._C; sys.path.insert(0, 'plans/DualRep_Dual/experiments_v2/scripts'); from actor4_eval import optional_lpips; print(torch.cuda.get_device_name(0), optional_lpips('cpu')[1])"
if ($LASTEXITCODE -ne 0) { throw '检查显卡、扩展和评分权重' }
$qid = 'actor4-5090D-' + [guid]::NewGuid().ToString('N')
$dest = Join-Path 'E:\3dgs-exp\DualRep-V2-runs' $qid
$only = 'score-bind-G-A,score-bind-D-A,score-motion-G,score-motion-D'
& $py -B "$s\v2.py" actor4-plan --source $src --python $py --out-root "$dest\outputs" --plan-file "$dest\plan.json" --profile development --seed 17
if ($LASTEXITCODE -ne 0) { throw '生成计划失败' }
$remoteArgs = @('--plan', "$dest\plan.json", '--state-root', "$dest\state", '--queue-id', $qid, '--only', $only, '--with-deps')
$preview = & $py -B "$s\v2_queue.py" @remoteArgs --dry-run
if ($LASTEXITCODE -ne 0) { throw '预览失败' }
$preview | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object selected | Select-Object id, deps
```

默认选中 13 项，含一次 prepare、两组 Motion、两次预热、两次字段、两次 Binding 和四次评分。若要在 5090D 上也比较 A-safe 骨架，在上述预览前给 `$only` 追加 `,score-bind-A-safe-A,score-motion-A-safe`，共 19 项，多一次完整 Binding。在两机分开评分时，建议需要比较三个骨架的研究采用此选项。仍按报告实际标注判断可比性。

确认数据、输出路径、显卡和预览后，在同一 5090D 窗口单独执行下一段才会启动长训。保留打印的运行目录和子任务日志。

```powershell
Write-Output $dest
& $py -B "$s\v2_queue.py" @remoteArgs
if ($LASTEXITCODE -ne 0) { throw '核查第二台机器的状态文件和失败日志' }
```

### 5080 主机如何处理已启动的 all

**现在不要中断 G。** 队列连续派发任务，没有“完成当前组后暂停”开关。外机完成后本机仍会排到 G、D 骨架。先确认外机结果可用，再决定是否放弃原队列全绿。若无法对原控制台安全发送中断、无人值守或要求保留完整单机对照，让原队列跑完，外机结果只作提前参考。

若选择节省时间，等本机 `bind-A-safe-D-same` 和全部所需父任务均已有 completed 收据，且当前运行项已是可放弃的重复任务（例如 `bind-G-warm`），才考虑在原前台控制台按一次 Ctrl+C。它会终止当时的子任务，丢失该次进度，原队列将留下中断记录。不要强杀、删锁、改计划或手改状态。没有可控的前台控制台时不要尝试此操作。

只有原进程干净退出、锁已释放、没有 running 或未结算任务，且以下 11 项评分从未启动时，才用原机、原环境、原计划单独评分。此处刻意不传 `--with-deps`，只校验已完成的依赖，缺失就停止该项。预览仅确认选择范围，实际执行才校验收据。

```powershell
Set-Location -LiteralPath 'E:\3dgs-exp\DuoGS' -ErrorAction Stop
$py = (Resolve-Path '.\.venv\Scripts\python.exe' -ErrorAction Stop).Path
$s = 'plans\DualRep_Dual\experiments_v2\scripts'
$id5080 = 'actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7'
$home5080 = Join-Path 'E:\3dgs-exp\DualRep-V2-runs' $id5080
$stateDir = "$home5080\state\$id5080"
$tasks = (Get-Content "$stateDir\experiment_status.json" -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json).tasks
if ((Test-Path "$stateDir\queue.lock") -or ($tasks.PSObject.Properties.Value.status -contains 'running')) { throw '原队列仍在运行或未正常退出' }
$localOnly = 'score-bind-A-safe-A,score-bind-A-safe-G,score-bind-A-safe-D,score-bind-A-safe-X,score-bind-A-safe-D-same,score-motion-A-safe,score-motion-Robust,score-motion-Vpres,score-motion-G,score-motion-D,score-motion-X'
foreach ($score in $localOnly.Split(',')) {
    $parent = $score.Substring(6)
    if ($tasks.$parent.status -ne 'completed' -or $tasks.$score.status -notin @('pending','skipped')) { throw "先核对 $parent 和 $score" }
}
$scoreArgs = @('--plan', "$home5080\plan.json", '--state-root', "$home5080\state", '--queue-id', $id5080, '--resume', '--only', $localOnly)
$preview = & $py -B "$s\v2_queue.py" @scoreArgs --dry-run
if ($LASTEXITCODE -ne 0) { throw '预览失败' }
$preview | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object selected | Select-Object id
```

核对只有 11 个 `score-*` 后，单独执行 `& $py -B "$s\v2_queue.py" @scoreArgs`。保留中断和失败记录，检查每项状态与退出码。不会恢复被中断的模型，也不会给原队列补齐外机收据。

### 分机留档

分别保留两边的计划、状态、日志、模型和完整评分目录。每台机器可用第四节的 `actor4_eval.py report`，每个评分目录单独传一次 `--scores`。需要一张索引表时，将外机完整评分目录复制到独立目录，再用同一命令显式列出两机结果并指定全新 `--out`。同时标注机器、队列 ID 和未跑项，重复的 Motion 分开列出。汇总只检查传入的评分，不能据此声称原 36 项全部完成。

检查 `summary.json` 的 `pairwise_controls`。输入签名、训练环境和评分环境参与分组，跨机结果可能标为 `not_comparable`。不同骨架即使配方相同也可能只有 `same_recipe_only`。不能将跨机成绩直接作差或合并平均。


### V2-D011：结束状态与后续操作边界

五个回传终点都已有 5080 的 168 行开发分数。无需重传、重训或为整合而重跑。现有结果复核从[负责人报告 §6](results_v2.md)的两条只读校验命令开始；要独立看研究结论用[指标图表](d010_metrics.md)及[机制原始证据说明](d010_mechanisms.md)。明确批准下一轮前，不运行长训练。未来独立实验使用[固定工作区的单项/批量入口](d010_scheduling.md)与[原地恢复协议](d010_resume.md)，缓存/显存预算参考[短测结果](d010_performance.md)。不把“共同预热分叉”“同一实验断点续训”“已完成终点复用”混为一项。
