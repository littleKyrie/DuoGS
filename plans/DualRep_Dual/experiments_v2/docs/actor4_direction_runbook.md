# DualRep V2 · Actor4 内部开发操作手册（D004）

本手册不启动训练。D004 先验证 Actor4 的方向诊断、运动初值和局部绑定；独立三维真值仍未验证。C004 的 MV-Kubric 操作和已知失败保留在 [旧阶段手册](m0_m1_runbook.md)。任何写入使用新输出目录，不覆盖 V1。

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
