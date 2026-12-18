# M0/M1：命令与产物（V2-C001 至 V2-C004）

**D004 当前主线**：先做 Actor4 内部诊断及 M2/M3 开发，见[新手册](actor4_direction_runbook.md)。以下 MV-Kubric 步骤保留为历史和独立质检，不是 D004 的开发前置，也未放行正式评分。

## 真实 MV-Kubric 开发场景：现在该运行哪一步（V2-C004）

**先做第 1 步，不要先训练。** 确认训练先验、预算并接受当前连续/恢复不等价的限制后，可手动单场景执行第 2、3 步。第 4 步的提取与可视化可用。第 5～7 步中的正式 H4a、开发深度与联合统计均未放行；零个正式分数，不得据此判断 H4a 成立。

从原仓库根目录打开 PowerShell。选一个未使用、在仓库和数据集树以外的输出根；不覆盖失败目录。脚本按阶段调度，不会自动启动下一阶段。每条命令返回非零应先保留其日志与产物，不要改容差重试。

~~~powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$runner = 'plans\DualRep_Dual\experiments_v2\scripts\kubric_dev.py'
$qa = 'plans\DualRep_Dual\experiments_v2\scripts\kubric_gt_preflight.py'
$data = 'F:\datasets\mv-kubric'
$o = 'E:\3dgs-exp\kubric-dev-round1-new'
$b = @('--data',$data,'--out-root',$o)
function Invoke-Kubric { & $py -B $runner @args; if ($LASTEXITCODE -ne 0) { throw "阶段停止，退出码 $LASTEXITCODE" } }

# 1. 两个场景各自 kubric-prepare → preview → audit → 初始点云的训练机位投影审计。CPU。
Invoke-Kubric prepare @b
& $py -B $qa --data $data --out "$o\gt-train012" --partition train012
if ($LASTEXITCODE -ne 0) { throw '训练机位 GT 审计未完成' }
& $py -B $qa --data $data --out "$o\gt-dev3" --partition dev3
if ($LASTEXITCODE -ne 0) { throw '开发机位 GT 审计未完成' }

# 2. 90068：先核对打印的底层 argv；第二行才会真的启动 24 帧正式训练，由人决定。
Invoke-Kubric train @b --scene 90068 --plan
# Invoke-Kubric train @b --scene 90068 --accept-training-recipe

# 3. 90094：同一数据划分、时间单位、预算、根种子和配置；另开独立输出。
Invoke-Kubric train @b --scene 90094 --plan
# Invoke-Kubric train @b --scene 90094 --accept-training-recipe

# 4. 两份归档均完整后，先各自 archive 验哈希，再逐帧提取（CUDA，只读）。
Invoke-Kubric extract @b --plan
# Invoke-Kubric extract @b
~~~

默认场景是 val/90068/trial 和 val/90094/trial，原帧 0–23、512×512，不自动查找其它数据。view_0/1/2 是唯一三个训练机位；view_3 只在独立开发 GT 进程读取；view_4–9 与 test 绝不作模型或评测输入。数据准备只读共享标定和 72 张训练图像、验证原图完全不透明；查重可对留出文件做 stat，不打开留出像素。训练只读准备目录。输入变动、尺寸/标定/相机或原始 trial 路径身份不符、输出已存在、非有限值或 CUDA 接口不符均阻断相应步骤。

| 阶段 | 关键输入与输出（均在 $o 下） | 资源与核查 |
|---|---|---|
| 1 准备 | 原始训练 RGB/标定 → <scene>-prepared/split.json、train/v2_inputs.json、train/points3d.ply；<scene>-geometry.json | 两套全量准备已实跑约 5.7 秒（含两场景和启动开销），约 27.8/25.1 MB；每场景哈希 74 份文件，训练相机恰 3 个，开发和留出相机不在训练树。 |
| 1 GT 诊断 | 只读 GT 轨迹、标定和选中分区深度；gt-{train012,dev3}/ 下 cells.jsonl、flags.jsonl、每个 scene/view/frame 的完整 NPZ、两份 scene_summary.json | CPU。三个训练机位含负对照约 4.2 秒 / 21.6 MB；开发机位单独约 0.94 秒 / 5.9 MB。检查原始分母、有效/无效深度、正负偏差、边界/平滑层和错误校准负对照；进程成功仅表示证据写完。 |
| 2、3 A-safe Joints | 对应训练树 + 实验目录 configs/kubric_asafe_dev.yaml → <scene>-joints/run.json、stage1/manifest.json、stage1/checkpoints、stage1/joints/index.json 和 PLY | 一次一场景、1 张 CUDA 卡。候选取 V1/JointConfig 首帧 30000、后 23 帧各 6000 次，共 168000 迭代/场景（原循环每帧末次不 step）；15000 是名义目标，不是数量上限；k=8、checkpoint_every=1000。RTX 5080 上仅冒烟，正式时长、训练峰值显存、增长后的磁盘均未测，不据短跑外推。恢复目前不能当等价替代。 |
| 4 提取 | 已核实的训练树 + 同源冻结 Joints → <scene>-field/index.json 和 frame_0.npz…frame_23.npz | CUDA/无梯度。检查帧、训练相机、unit、time_basis、每片哈希、三视角贡献与退化标记。两帧各 4096 点实测提取约 3.1 秒/场景（包含启动），分片约 4.81 MB，PyTorch peak allocated 39.23/41.23 MB（不是训练总峰值）。正式点数/24 帧无实测。 |
| 5 H4a 逐场景 | 将来：冻结 field + 原 trial + 经批准且预注册的关联与投影协议 → 各场景独立结果 | 当前只能做上面的 GT-only 诊断。既有 H4a 入口在两帧真实归档各实测一次，留下 projection.json / projection_gate.json，拒绝生成 score.json。 |
| 6 view_3 深度 | 将来：只读相同 Joints + 同场景 view_3 的 GT → 单独深度结果 | 两场景各实测一次，均在投影门停止，无 depth_score.json。view_3 不得反向选择训练设置。 |
| 7 汇总/可视化 | 将来：两场景经同一获批配方的正式分数、事前冻结的 cohort/分层，产出描述性汇总。当前仅有 field 可视化 | 无合法分数则不生成联合指标；2 场景也不等同独立科学泛化证据。以下可视化每场短跑已实际写出 PLY。 |

~~~powershell
# 5、6、7 的真实状态：可运行下面的负向检查；本版拒绝评分，不要尝试手写审批 JSON。
foreach ($stage in @('h4a','depth','summary')) {
  & $py -B $runner $stage @b
  if ($LASTEXITCODE -eq 0) { throw "错误：未获批准的 $stage 被放行" }
}
# 两份已冻结 field 存在后可实际执行；输出 <scene>-f0.ply。
Invoke-Kubric visualize @b --frame 0 --plan
# Invoke-Kubric visualize @b --frame 0
~~~

**时间、空间、关联。** 发行版 trial 没有独立 FPS 或时间戳；[上游多视角生成器](https://github.com/ethz-vlg/kubric/blob/multiview-point-tracking/challenges/point_tracking_3d/worker.py) 默认 12 FPS / 24 帧 / 512px，但不证明本次运行没有覆盖参数。显式 --frame-time：原帧 0,1,…,23，旧接口的数值 1 是每原帧一个时间单位而不是“1 FPS”；query_speed 若被诊断导出是 Kubric 单位/原帧，不是物理速度。真实单位未指定，不报 cm/m 或每秒速率。只允许 Joints 位置实验，不能拿这套标志启动依赖秒的 Skins。

初始化沿用未验证的原点 ±1.15 Kubric 单位均匀立方体，100000 点，root_seed=0，独立派生 PLY/Joints 种子 1306082800/3714780907。两场景初始 PLY SHA-256 同为 d5feac574f5d415bb94c65b95f68f5de4746dfb3129a48c64858372caf23c0c9（共用种子和配方是有意的）；实测 xyz 逐轴 min≈[-1.149984,-1.149976,-1.150000]，max≈[1.149995,1.149981,1.149994]。100000 点均入三个训练视锥，但投影只占 16×16 网格的 [36,26,41] 和 [20,42,25] 格。训练机心归一化半径分别 11.86131、13.47843；不是把世界坐标除以半径，也不证明随机立方体覆盖物体。如需调整，先用训练视图或可核实发布先验提出单独协议并冻结，不看 GT/开发机位反调。不要把 smoke 的 4096 初始点、2048 名义点或 6+6 迭代当作正式配置。

H4a 最多 4 个邻居，半径、核带宽及光深门限仍未批准；当前 depth_atol 同时作用于老投影门和关联深度，增大它会改变评测对象。真实负测只是选用深度编码 1 LSB=0.001；半径/带宽用各自短跑冻结点的中位最近邻间距，只为执行已知失败路径。不得把这些数字移成正式阈值。复现记录在 E:\3dgs-exp\dualrep-C004-real-engineering\commands.jsonl；原始独立诊断和固定复现说明在 E:\3dgs-exp\DualRep-v2-C004-GT-audit\README.md。正式训练未运行；新手动入口不提供跳过门禁的方法。


## C001–C003 历史操作与合成示例（不是本次真实开发配置）

下列命令从含候选源码的仓库根目录执行。示例以 PowerShell 和原仓库已有虚拟环境为准。输出目录必须是全新、独立的目录，绝不能填正式实验目录。M1 提取、查看和评分分属独立进程，均不启动优化器。参数错误、缺档或污染会中止；失败目录不作为完整产物，不复用。

```powershell
$py = 'E:\3dgs-exp\DuoGS\.venv\Scripts\python.exe'
$cli = 'plans\DualRep_Dual\experiments_v2\scripts\v2.py'
$actor = 'E:\3dgs-exp\DuoGS\output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4'
$d = 'E:\3dgs-exp\dualrep-m01-new-run'  # 自选未占用的输出目录
```

## 1. Actor4：已实际跑通的 74 帧只读诊断

```powershell
& $py -B $cli actor4-prepare --source "$actor\data" --consumer "$actor\run\stage1\manifest.json" --out "$d\actor" --frames 74 --split ring4
& $py -B $cli preview --spec "$d\actor\split.json"
& $py -B $cli audit --inputs "$d\actor\train"
& $py -B $cli archive --archive "$actor\run\stage1\joints"
& $py -B $cli kernel-check
& $py -B $cli extract --inputs "$d\actor\train" --archive "$actor\run\stage1\joints" --legacy-source "$actor\run\stage1\manifest.json" --out "$d\actor-field" --frames 74 --sh-degree 3 --resolution 2
& $py -B $cli visualize --observations "$d\actor-field" --frame 74 --out "$d\actor074.ply"
```

先得 `split.json/init_evidence.json` 和只含训练资料的 `train/`（训练相机、PLY、标定、归一化与每一输入的 SHA-256）；再核对 V1 关联训练清单和 42 帧的归档完整性。提取仅取指定帧，索引记各相机、实际 SH 阶、阈值、CUDA 扩展及源哈希；帧分片含原始贡献、residual/texture/depth、H/M/两版滤波、谱和弱子空间。PLY 为点级最弱特征值着色，无观测为灰色。第 74 帧的 4 个训练机位按 0/24/30/60 排列，已实测；未实跑完整 42 帧提取、ring8 或 dense。归档没有训练时的 RGB/标定字节签名，索引标 `source_verified=false`：只供诊断，不能用于字节一致或正式回归结论，也不能被 H4a 评分器接受。

## 2. CPU 检查与小规模 CUDA 断点闭环（合成数据，不是科研结果）

```powershell
& $py -B -m DualRep_Dual.tests
& $py -B -m DualRep_Dual.tests.v2_fixture "$d\fixture"
$trial = "$d\fixture\val\synthetic-A\trial"
& $py -B $cli kubric-prepare --trial $trial --out "$d\input" --views view_0 view_1 view_2 --frames 0 1 --fps 24 --random-points 32 --seed 17
& $py -B $cli preview --spec "$d\input\split.json"
& $py -B $cli audit --inputs "$d\input\train"
$inputs = "$d\input\train"; $cfg = "$d\fixture\smoke.yaml"
& $py -B $cli train --stage joints --mode A-safe --inputs $inputs --config $cfg --out "$d\j" --keep-boundary 0:2:in_frame
& $py -B $cli train --stage joints --inputs $inputs --config $cfg --out "$d\jr" --resume "$d\j\stage1\checkpoints\retained.pt" --keep-boundary 0:5:frame_complete
& $py -B $cli train --stage joints --inputs $inputs --config $cfg --out "$d\jb" --resume "$d\jr\stage1\checkpoints\retained.pt"
$archive = "$d\j\stage1\joints"
& $py -B $cli train --stage skins --inputs $inputs --config $cfg --archive $archive --out "$d\s"
& $py -B $cli train --stage skins --inputs $inputs --config $cfg --archive $archive --out "$d\sr" --resume "$d\s\stage2\checkpoints\step_000002.pt"
& $py -B -m DualRep_Dual.tests.v2_compare joints "$d\j\stage1\checkpoints\latest.pt" "$d\jr\stage1\checkpoints\latest.pt"
& $py -B -m DualRep_Dual.tests.v2_compare joints "$d\j\stage1\checkpoints\latest.pt" "$d\jb\stage1\checkpoints\latest.pt"
& $py -B -m DualRep_Dual.tests.v2_compare skins "$d\s\stage2\checkpoints\step_000005.pt" "$d\sr\stage2\checkpoints\step_000005.pt"
& $py -B $cli extract --inputs $inputs --archive $archive --out "$d\field" --frames 0 1 --resolution 1
& $py -B $cli h4a --observations "$d\field" --trial $trial --out "$d\scores" --radius 1 --bandwidth .3 --depth-atol 1
& $py -B $cli summary --scores "$d\scores" --out "$d\summary"
& $py -B $cli depth-eval --inputs $inputs --archive $archive --trial $trial --out "$d\depth" --frames 0 1 --views view_3 --depth-atol .01
& $py -B -m DualRep_Dual.tests.v2_camera_probe
```

训练生成 `run.json`、stage1 清单/轨迹/断点或 stage2 日志/断点和 `cache.json`。两帧分别用 SH 0、3；不强制同一个值。评分产出 `projection.json/tracks.csv/score.json`，总表产出 `by_scene_visibility.csv/rank_risk.json/summary.json`。以上关联半径、带宽、深度门限均为合成夹具工程值，绝非真实数据建议值。评分单位为 Kubric 场景单位，不能换写成 cm 或 m。`depth-eval` 用训练内留作开发的机位评估冻结 Joints（不读正式 `view_4–9`），输出 `depth_tracks.csv/depth_score.json`；GT 可见、正 z、界内固定分母，正常未覆盖记 1，坏预测拒绝。当前不生成背景独立指标或跨模型共同覆盖表。

## 3. 旧实操指引已由开头 C004 流程替代

`kubric_dev.py` 是此轮复现实验唯一受约束的评分入口，遇到 h4a/depth/summary 会显式报错。底层通用 C003 `v2.py` 的旧评分接口未改，不是此轮的评分旁路；下方合成回归示例及其门限不得套到这两个真实场景。GT 预检将裁剪后的重复四角计作采样槽，低/高深度跨度只是描述性分层；仅完整有效四槽且满足上游像素窗口、光轴 z 与射线范围约束时，单侧不一致才计作反例。部分有效角可能漏掉更远深度，因此保留作未知及诊断线索。

## 4. 口径限制


`train --mode A` 是 A-staged：保持原图但仍使用 V2 的有序训练清单、派生种子和准备图像。它可和同输入 A-safe 对照，不能替代原生 V1 A。两阶段仍分别继承原训练采样，提取冻结 Joints 只使用 Joints 的 round/PIL/FoV，不套用 Skins 的 floor/LANCZOS。诊断用 `--depth-max` 的值若导致任何可贡献层被截断会被拒绝。H4a 同谱反序在重复特征根处分辨不出错向时照留原轨迹，只不参加对应配对；预测为后冻结诊断相关，不是事先预测下一帧误差的因果证据。`h4a` 默认仅接原始准备试次；同名不等于同源。必要时显式加 `--verify-trial-copy`，评分器在原试次仍可读取时逐文件核对对应 GT。`projection_gate.json` 一旦标为未核验，此评分目录没有可用主指标。`summary --cohort COHORT.json` 仅用于已有冻结名单的同配方汇总；清单 schema 为 `dualrep-h4a-cohort/1`，并包含 `recipe_sha256` 及每个场景的 `scene_binding` 哈希。未指定则仅输出逐场描述结果。
