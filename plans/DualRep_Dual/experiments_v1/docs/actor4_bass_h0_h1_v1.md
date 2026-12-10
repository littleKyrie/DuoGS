# DualRep_Dual v1 实验 · Actor4 Bass · H0 / H1

## 选段

| 数据 | 实际观察与用途 |
| --- | --- |
| 原始 0–49 帧 | 0–12 帧可见手臂抬起、靠近琴身，之后主要是站立弹奏和小幅重心移动。足够做 H0 的基础外观和手–琴边界快检。对 H1，只覆盖较轻的形变，难以同时检查明显弯身时的失效与回正后的恢复。 |
| **原始 74–115 帧** | **主实验，42 个连续帧**。74–81 较直立，82–102 出现明显低头、前倾、膝部姿态及琴颈相对位置变化，92–97 附近弯身最明显，103–115 回向较直立的姿态。前、侧和背向画面可见手、琴颈、琴身和衣袖的遮挡差异。 |
| 结论范围 | 这段适合研究站立弹奏中的躯干形变、遮挡和细部。关于大幅转身、跨步、快速舞蹈或严重拓扑变化，需另选动作片段。 |

用相机 0、7、25 等的抽样图像核查了姿态。新段保留原始帧号，配置使用 **[74, 116)**、步长 1、30 FPS，时长约 1.4 s。42 帧较 50 帧少 8 个逐帧训练任务。原有输出含 DuoGS 的两套 0–49 帧 PLY、DualRep_Dual 的 0–49 joints 归档和 A 的 30k checkpoint。旧 DuoGS 与 A 的训练分辨率分别为 2、1，两边均使用全部 81 机位。可复用结果做同分辨率的训练视角快检，主实验使用新的共享留出集。数据采集的机位数和帧率见 [DualGS 论文 §5.1](https://arxiv.org/html/2409.08353#S5.SS1)。

## 数据与机位

数据路径为 §命令中的 **$data**。目录中版本化保留实际相机文件名、原外参和内参。图像通过 E 盘现有副本的同盘硬链接提取，F/E 两份源的标定及 PLY SHA-256 一致，选段图像逐文件大小一致，另抽查 24 张图像的字节一致性。各组只读取自己目录下的视图。原 PLY 的 100,000 个坐标与 seed 0 的均匀随机立方体逐点一致，所有训练组共享其字节内容和尺度。各组使用原相机归一化逻辑，减机位也会改变由相机计算的场景半径。

| 子目录 | 训练/评估相机（数字对应原始 PNG 文件名） |
| --- | --- |
| heldout | **2、4、8、11、15、17、21、28、38、74**。10 个固定评估机位，所有新训练组共用。 |
| dense | 其余 **71** 机位。用于 H0 和 H1 密集 joints 参考。 |
| ring8 | **0、3、24、30、37、50、56、60**。近似环绕，最大方位角空档约 61°。 |
| ring4 | **0、24、30、60**。ring8 的子集，最大空档约 105°。 |
| arc4（可选） | **3、5、7、50**。约 79° 的琴身正面一侧覆盖，用于固定 4 机位数量、改变覆盖范围。 |

各训练配置使用 resolution 2、白底、SH 3 和 eval=false，留出通过标定子集和文件布局实现。所有评估使用 heldout 的完整 42 × 10 组合。白底全图用于 PSNR、SSIM、LPIPS，前景 PSNR 按实际图像近白阈值切出。轮廓 IoU 用光栅化 alpha ≥0.5 与近白阈值前景对比，属于图像几何代理。对服装高亮、琴面高光、轮廓裁切等先复核原图。

## H0 · 密集视角下的 A / A0

先训练一次 71 视角 joints。DuoGS 基线用仓库根目录原版 skins 入口和默认 skins 预算（首帧 30k、后续每帧 15k），共享这条轨迹。A 和 A0 复用同一份冻结归档，保持种子、播种、120k 全序列 skins 预算及 30k 总训练步数一致。A 按帧重选邻居，A0 固定邻居 ID，两者都会按帧更新权重与变换。这个设计直接比较三个二阶段实现。若要再比较原版端到端默认运行，文末有单独命令。

- 以配对的前景 PSNR、全图 LPIPS 和 SSIM 为主，附全图 PSNR、轮廓 IoU 与同机位对照图。逐帧看手–琴接触、琴颈、袖口和弯身回正过程。记录各方法点数与预算口径。DuoGS 是逐帧 skins，A/A0 是全序列 skins，跨架构差异包含预算及优化流程。
- v1 用 **前景 PSNR 均值下降 ≥1 dB** 或 **LPIPS 均值增加 ≥0.03** 做优先排查线。即使整体均值平稳，同一部位在至少 2 个留出视角连续 3 帧以上出现明显断裂、漂浮或抖动，也记为局部缺陷。这些是本轮工程判据。
- A 好于 A0 且差异主要发生在弯身或遮挡切换时，优先查固定邻居覆盖。A 出现 A0 没有的闪烁，先定位邻居 ID 切换，再评估权重平滑或切换滞回。两者在同一位置掉质时，对照 joints 渲染、fallback 比例和位置残差占上限的比例。joints 可信且回退偏多时再查候选池、owner 或支持半径；残差接近上限时单独扫残差范围；质量主要差在静止区域时先查 skins 预算、时间覆盖或训练步数。一次只改一项。

## H1 · 稀疏视角第一阶段 Joints

用与 H0 相同的帧、初始化、分辨率和 joints 预算（30k + 41 × 6k），依次完成 ring8 和 ring4 的 stage1，直接评估其 PLY。71 视角 joints 是密集参考。需要区分机位数量与分布时，再执行 arc4。各组独立从同一 PLY 开始，点身份只在各自运行内跨帧对应。

| 检查 | v1 记录方式 |
| --- | --- |
| 几何结构 | 对 71/8/4 的轮廓 IoU 做逐帧、逐相机配对，并**拆报 `Sil_Prec`（浮漂污染）与 `Sil_Rec`（主体缺损）**及背景 $\alpha \ge 0.5$ 占比。检查头和躯干轮廓、上臂和前臂的分离、琴体和琴颈是否断裂，以及遮挡解除后的恢复。以某动作段 IoU 平均下降 ≥0.03，且至少 2 个留出视角出现一致的可见破损，作为结构失效线索。 |
| 独立 3D 几何（去同源偏置） | 跨方法（Joints / DualRep / DualGS / ftgspp）比较三维几何时，**不得仅以同源 `joints_dense` 单一点云作为参考**。在现有 Actor4 Bass 数据上补充三项独立核查：① **10 留出机位多视角渲染深度一致性**（用统一 DuoGS 渲染器 `override_color = z / Z_MAX` 渲染期望深度 $D_v$，将前景反投影并重投影到邻近留出机位，报告跨视角深度绝对误差中位数、P90 与 `< 1 cm / < 2 cm` 内点率，附深度图可视化）；② **跨架构交叉密集参考**（同时相对 71 视角 `DualGS dense Skins` 与干净版 `ftgspp_dense` 测留出深度误差与双向 Chamfer，必要时辅以 81 视角白底掩码雕刻的视觉外壳参考）；③ **$\ge 3$ 标定机位三角化 3D 地标**（见下）。 |
| 形变 | 在 74、80、86、92、96、101、106、115 帧，手动点标原图和同一机位的渲染中可辨认的肘、腕、琴头、琴桥或鞋尖。至少用 2 个相隔较大的留出机位。报告 2D 像素误差除以原图主体框高度，并检查相对 74 帧的位移方向、峰值帧和回正后的残余偏移。连续观测中误差超过主体高度 1% 且较密集组变大时，结合截图标记失效。不可见、裁出画面或不可辨认的点标为缺测并记数量。 |
| 条件 | 将异常标为较直立／弯身／回正，并在对应原始训练视角中记录目标部位可清楚辨认的机位数（0、1、≥2），区分 4 环绕与 4 正面窄弧。`arc4` 因 79° 单侧覆盖及头脚视锥裁切，仅作为“覆盖均匀性与共视条件优先于机位数量”的边界诊断，不纳入 V3 主线优化目标。若各组都在同一点失效，先检查共同的第一阶段误差。跨组不按 PLY 行号做点对点比较。 |

根据独立留出图像可报告轮廓及可见地标的复现和形变。需要绝对 3D 精度时，从 81 台标定相机中选至少 3 台相隔较大的原图对上述可见地标三角化（验证重投影误差 `< 2 px`），作为与所有重建模型完全独立的 3D 轨迹参考，分别核对 Joints 局部变换传播的 3D 位移误差以及各完整模型（DualRep / DualGS / ftgspp）在该地标处的渲染深度／表面误差。

<a id="ftgspp-v1-pilot"></a>

## V1 附加实验 · ftgspp 密集参考与稀疏先导

| 实验 | `$split` | 对照方式 |
| --- | --- | --- |
| **H0 密集参考（可选）** | `dense` | 71 台训练机位。将 ftgspp 的最终渲染与密集 DualGS、A、A0 比较。A/A0 的邻居消融仍以共享 Joints 的对照为准。 |
| **H1 稀疏先导（先跑）** | `ring8` | 8 台训练机位。可与同配置的 ftgspp 密集组比较，或与同一 8 台机位训练的 `A_ring8` 比最终画面。 |
| **H1 更稀疏（可选）** | `ring4` | 4 台训练机位。先确认 `ring8` 的初始化和留出评估可用。 |
| **H1 窄弧（可选）** | `arc4` | 4 台训练机位。与 `ring4` 对照相同机位数下的覆盖范围。 |

各组使用原始 **74–115 帧**、30 FPS 和同一批 10 台 `heldout`。ftgspp 提供完整重建的参考，H1 的 Joints-only 结果单列分析。用[按布局批量运行](#run-by-split)可以串行训练三种方法。需要手动执行 ftgspp 的某个阶段时，先加载下文的 PowerShell 变量，再使用下面的分步命令。

### 1. 准备 ftgspp 的训练数据

~~~powershell
$split = 'ring8'       # 也可选择 dense、ring4 或 arc4。
$ftgsRepo = 'E:\3dgs-exp\FreeTimeGSPlusPlus'
$layoutPaths = Get-Actor4LayoutPaths $split
$ftgsInput = $layoutPaths.FtgsInput
$ftgsWork = $layoutPaths.FtgsWork
$ftgsPly = $layoutPaths.FtgsPly
$ftgsScore = "$scores\ftgspp_$split"
$scene = 'Actor4_Bass'
$ftgsConfig = "$ftgsWork\$scene.toml"
$ftgsRun = "$ftgsWork\$scene"
$bakeTool = Join-Path (Split-Path -Parent $tool) 'export_ftgspp_ply.py'
$recordVram = $false
$vramRecorder = Join-Path $repo 'utils\record_gpu_memory.py'

& $py $tool prepare-ftgspp --source $data --split $split --output $ftgsInput
if ($LASTEXITCODE -ne 0) { throw 'ftgspp input preparation failed.' }
$inputManifest = Get-Content "$ftgsInput\manifest.json" -Raw | ConvertFrom-Json
$lastCam = @($inputManifest.camera_to_original.PSObject.Properties).Count - 1
$trainCameras = "0-$lastCam"
~~~

准备入口保留原帧号，重编号训练机位，并在 `manifest.json` 保存 ID 映射。各组统一采用原 0 号机位的一半分辨率，逐相机调整图像及 `fx/fy/cx/cy`，外参沿用原标定。`arc4` 从密集标定读取 0 号机位的图像尺寸，实际只导出原机位 3、5、7、50。各输入目录只有相应布局的训练图像，空的 COLMAP 点模型由后续 RoMa 点云取代。`heldout` 仅在最后一步评分使用。

### 2. 转换、初始化、训练及逐帧导出

假定 FreeTimeGSPlusPlus 环境已配置好 PyTorch、`gsplat 1.5.3`、RoMa 和 CUDA 依赖。`uv run --no-sync` 使用已有环境。若在 Linux 或容器运行这一步，按实际挂载位置替换相关路径，并在该环境内生成 TOML。重跑时选用新的准备或运行目录。

~~~powershell
Push-Location $ftgsRepo
try {
    if (Test-Path -LiteralPath $ftgsWork) { throw "Use a new ftgspp output path: $ftgsWork" }

    uv run --no-sync python scripts/convert_dualgs.py --dataset $ftgsInput --scene $scene --out $ftgsWork --frame-start 74 --frame-end 116 --fps 30 --scale 1 --train-cameras $trainCameras --points-source roma --keyframe-stride 10 --iterations 30000 --num-gaussians 120000 --eval-every 0 --convert-only
    if ($LASTEXITCODE -ne 0) { throw 'ftgspp conversion failed.' }

    $cfg = [IO.File]::ReadAllText($ftgsConfig)
    if (-not $cfg.Contains('max_duration = inf') -or
        -not $cfg.Contains('marginal_gating = false') -or
        -not $cfg.Contains('eval_cameras = [0]')) { throw 'Unexpected converter config defaults.' }
    $cfg = $cfg.Replace('max_duration = inf', 'max_duration = 1')
    $cfg = $cfg.Replace('marginal_gating = false', 'marginal_gating = true')
    $cfg = $cfg.Replace('eval_cameras = [0]', 'eval_cameras = []')
    [IO.File]::WriteAllText($ftgsConfig, $cfg, [Text.UTF8Encoding]::new($false))

    uv run --no-sync python -m ftgspp.data.prep $ftgsConfig
    if ($LASTEXITCODE -ne 0) { throw 'Memmap preparation failed.' }
    uv run --no-sync python -m ftgspp.init.points $ftgsConfig
    if ($LASTEXITCODE -ne 0) { throw 'RoMa point generation failed.' }
    uv run --no-sync python -m ftgspp.init $ftgsConfig $ftgsRun
    if ($LASTEXITCODE -ne 0) { throw 'Gaussian initialization failed.' }
    $ftgsTrain = @('run', '--no-sync', 'python', '-m', 'ftgspp.train', $ftgsConfig, $ftgsRun,
        '--stages', 'train', '--training-mode', 'memory', '--seed', '0')
    if ($recordVram) {
        python $vramRecorder --output "$ftgsRun.vram.csv" -- uv @ftgsTrain
    } else {
        uv @ftgsTrain
    }
    if ($LASTEXITCODE -ne 0) { throw 'ftgspp training failed.' }
    uv run --no-sync --with plyfile python $bakeTool --run $ftgsRun --output $ftgsPly
    if ($LASTEXITCODE -ne 0) { throw 'ftgspp PLY export failed.' }
} finally {
    Pop-Location
}
~~~

`--scale 1` 复用已经准备好的图像尺寸。`scripts/convert_dualgs.py` 现已默认加载 `configs/dualgs/dualgs_config.toml`（白底 `background_color = [1.0, 1.0, 1.0]`、前景缩放正则 `reg_opacity = 0.001` / `reg_scale = 0.001`、`init.duration = 0.1` 满足有限 `max_duration = 1` 下的 `duration < max_duration / 6` 约束），训练过程会在 `train.log` 记录每步的 `frame`、`cameras` 及分项 `loss`。V1 采用显式速度、1 秒最大时宽和边际门控，UFM 初始化和颜色校正沿用转换器的关闭设置。120k 是初始预算上限，实际初始化点数取决于对应关键帧的点云。保留 TOML 和实际点数。使用 `memory` 模式是为了适配设备。白底图像若造成匹配不足，检查 `_points/Actor4_Bass/` 各关键帧是否有足够有效点，并记录失败阶段。

### 3. 统一留出评分与对照

~~~powershell
& $py $tool evaluate --source "$data\heldout" --ply $ftgsPly --output $ftgsScore --lpips
if ($LASTEXITCODE -ne 0) { throw 'ftgspp held-out evaluation failed.' }
~~~

该命令用 DuoGS 渲染器在相同的 42 × 10 留出组合上重渲染，输出分数和观察帧预测、原图及轮廓。ftgspp 通过 `configs/dualgs/dualgs_config.toml` 默认启用白底渲染（`background_color = [1.0, 1.0, 1.0]`），与 DuoGS 评测白底口径一致；若使用早期黑底旧权重对照，比较时需单独注明。若缺少 LPIPS 权重，相关组一并去掉该选项。定性查看可将 `$ftgsPly` 的连续 PLY 导入 SuperSplat，或使用已有的同坐标系相机元数据打包至 Dynamic SIBR。[渲染和 Viewer 命令](../../plan.md)

**H0 密集参考。** 各密集组评完后，可检查 ftgspp、DualGS、A/A0 的成对差值。

~~~powershell
& $py $tool compare --baseline "$scores\duogs" --run "$scores\ftgspp_dense"
& $py $tool compare --baseline "$scores\ftgspp_dense" --run "$scores\A"
& $py $tool compare --baseline "$scores\ftgspp_dense" --run "$scores\A0"
~~~

**H1 稀疏先导。** 同时评完两个 ftgspp 组后，可检查减少训练机位的影响。若要比较两套完整方法，则复用 8 视角 Joints 补训 `A_ring8`。

~~~powershell
# 两个 ftgspp 组均已评估时
& $py $tool compare --baseline "$scores\ftgspp_dense" --run "$scores\ftgspp_ring8"
# 如补跑了 ring4，也可比较 8 台与 4 台
# & $py $tool compare --baseline "$scores\ftgspp_ring8" --run "$scores\ftgspp_ring4"

# H1 已训练 8 视角 Joints，且希望比较完整重建时
$ringPaths = Get-Actor4LayoutPaths 'ring8'
$ringArchive = Join-Path $ringPaths.Joints 'stage1\joints'
$aRing = $ringPaths.A
& $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\ring8" -m $aRing --stage stage2 --joints $ringArchive
if ($LASTEXITCODE -ne 0) { throw 'A_ring8 skins training failed.' }
& $py $tool evaluate --source "$data\heldout" --checkpoint "$aRing\stage2\checkpoints\step_030000.pt" --joints $ringArchive --output "$scores\A_ring8" --lpips
if ($LASTEXITCODE -ne 0) { throw 'A_ring8 held-out evaluation failed.' }
& $py $tool compare --baseline "$scores\ftgspp_ring8" --run "$scores\A_ring8"
~~~

### 4. Linux 服务器多组测试与 Holdout 执行指令

以下在 Linux 服务器的 `FreeTimeGSPlusPlus` 仓库根目录执行（先 `source env.sh`）。脚本默认加载 `configs/dualgs/dualgs_config.toml`（白底 `[1.0, 1.0, 1.0]`、`reg_opacity = 0.001`、`reg_scale = 0.001`、`duration = 0.1`），详细显存与日志说明见 `FreeTimeGSPlusPlus/Notes/ftgspp-gpu-memory.md`。

#### 方式 A · 基于 V1 已划分目录 `actor4_bass_v1_074_115` 完整执行（推荐，严格对齐 V1 隔离协议）

`actor4_bass_v1_074_115/<split>` 中的机位编号不是连续的 `0..N-1`，因此需先用 `actor4_bass_v1.py prepare-ftgspp` 重编号并统一缩放到原 0 号机位的一半分辨率，再执行 `convert_dualgs.py`、RoMa 初始化、训练和就地 PLY 导出。

**前置核对（仓库分支与配置）：**
- `FreeTimeGSPlusPlus` 确认已拉取包含 `configs/dualgs/dualgs_config.toml` 的最新提交。
- `DuoGS` 仓库确认位于 `experiment/DualRep` 分支（包含 `plans/DualRep_Dual/experiments_v1/scripts/actor4_bass_v1.py` 与 `export_ftgspp_ply.py`）；若是从 Windows 直接复制到 Linux 导致切换分支报本地修改，先执行 `git config core.fileMode false && git checkout -f -B experiment/DualRep origin/experiment/DualRep`。

~~~bash
cd /mnt/data0/4DGS_Projects/FreeTimeGSPlusPlus
source env.sh

# ===== 按需修改的公共变量（建议先用 ring8 跑通验证，再跑 dense / ring4 / arc4） =====
export CUDA_VISIBLE_DEVICES=0
SPLIT="ring8"   # 可选：ring8 / dense / ring4 / arc4

DUOGS_REPO="/mnt/data0/4DGS_Projects/DuoGS"
DATA_ROOT="/mnt/data0/4DGS_Dataset/DualGS_Dataset/actor4_bass_v1_074_115"
OUT_ROOT="/mnt/data0/4DGS_Projects/FreeTimeGSPlusPlus/_run_dualgs/actor4_bass_v1_074_115/${SPLIT}"

FTGS_INPUT="${OUT_ROOT}/input"
FTGS_WORK="${OUT_ROOT}/work"
FTGS_RUN="${FTGS_WORK}/Actor4_Bass"
FTGS_CFG="${FTGS_WORK}/Actor4_Bass.toml"
FTGS_PLY="${OUT_ROOT}/ply"

# 1) 准备 V1 隔离训练输入（重编号为 0..N-1 + LANCZOS 统一半分辨率）
#    注意：此步骤无进度条，静默写完才打印汇总；若中途 Ctrl+C 中断，重跑前需先 rm -rf "${FTGS_INPUT}"。
#    另开终端可用下述命令监控已写入 PNG 数量（dense=2982, ring8=336, ring4/arc4=168）：
#    watch -n 5 "find ${FTGS_INPUT} -name '*.png' 2>/dev/null | wc -l"
uv run --no-sync python "${DUOGS_REPO}/plans/DualRep_Dual/experiments_v1/scripts/actor4_bass_v1.py" \
  prepare-ftgspp \
  --source "${DATA_ROOT}" \
  --split "${SPLIT}" \
  --output "${FTGS_INPUT}"

LAST_CAM=$(python3 -c "import json; d=json.load(open('${FTGS_INPUT}/manifest.json')); print(len(d['camera_to_original']) - 1)")
echo "SPLIT=${SPLIT}, train cameras = 0-${LAST_CAM}"

# 2) 生成 TOML 并应用 V1 协议字段（prepare-ftgspp 已做半分辨率缩放，此处必须传 --scale 1）
uv run --no-sync python scripts/convert_dualgs.py \
  --dataset "${FTGS_INPUT}" \
  --scene Actor4_Bass \
  --out "${FTGS_WORK}" \
  --frame-start 74 --frame-end 116 --fps 30 --scale 1 \
  --train-cameras "0-${LAST_CAM}" \
  --points-source roma --keyframe-stride 10 \
  --iterations 30000 --num-gaussians 120000 \
  --eval-every 0 --convert-only

python3 - <<PY
from pathlib import Path
p = Path("${FTGS_CFG}")
cfg = p.read_text(encoding="utf-8")
for needle in ("max_duration = inf", "marginal_gating = false", "eval_cameras = [0]"):
    assert needle in cfg, f"Missing expected default: {needle}"
cfg = (
    cfg.replace("max_duration = inf", "max_duration = 1")
       .replace("marginal_gating = false", "marginal_gating = true")
       .replace("eval_cameras = [0]", "eval_cameras = []")
)
p.write_text(cfg, encoding="utf-8")
print("Patched V1 config:", p)
PY

grep -E 'max_duration|marginal_gating|background_color|reg_opacity|reg_scale|duration =|eval_cameras|train_cameras' "${FTGS_CFG}"

# 3) 数据打包 -> RoMa 纯训练视角点云 -> 初始化 -> 训练
uv run --no-sync python -m ftgspp.data.prep "${FTGS_CFG}"
uv run --no-sync python -m ftgspp.init.points "${FTGS_CFG}"
ls -lh "${FTGS_WORK}/_points/Actor4_Bass/"   # 核对各关键帧点云大小，确认白底未导致匹配枯竭
uv run --no-sync python -m ftgspp.init "${FTGS_CFG}" "${FTGS_RUN}"
uv run --no-sync python -m ftgspp.train "${FTGS_CFG}" "${FTGS_RUN}" \
  --stages train --training-mode memory --seed 0

# 4) 在服务器就地导出 74–115 帧 PLY（无需下载数十 GB 的 rgb.memmap）
uv run --no-sync --with plyfile python \
  "${DUOGS_REPO}/plans/DualRep_Dual/experiments_v1/scripts/export_ftgspp_ply.py" \
  --run "${FTGS_RUN}" \
  --output "${FTGS_PLY}"
~~~

训练监控（另开终端查看）：
~~~bash
grep -E 'Background color|CUDA peak|CUDA OOM|Relocation skipped|Stopping early' "${FTGS_RUN}/train.log"
grep -E 'Iteration [0-9]*000 frame=' "${FTGS_RUN}/train.log"
~~~

多卡并行执行其余布局时，仅需切换 `CUDA_VISIBLE_DEVICES` 与 `SPLIT`（`ring8` / `dense` / `ring4` / `arc4`，各组输出路径互不冲突）。导出 `${FTGS_PLY}` 后，可在服务器 DuoGS 环境下直接评估，或仅将 `ply/` 目录拷回本地 `output/FreeTimeGSPlusPlus/actor4_bass_v1_074_115/<split>/ply/`，按本节第 3 步统一执行 `actor4_bass_v1.py evaluate --source "$data\heldout" --ply <ply目录> --output "$scores\ftgspp_<split>" --lpips` 及 `compare`/`report`。

#### 方式 B · 基于原始完整 `4K_Actor4_Bass` 直接指定固定 10 机位 Holdout

若服务器上直接从原始未拆分的 `4K_Actor4_Bass`（含全部 81 机位）运行 `scripts/convert_dualgs.py`，可通过 `--train-cameras` 与 `--eval-cameras` 指定同一批 10 台固定留出机位（`2,4,8,11,15,17,21,28,38,74`）、原始 **74–115 帧**、半分辨率（`--scale 0.5`）和 `120000` 高斯预算。默认 `--points-source colmap` 复用 COLMAP 稀疏点云；若要求初始化点云严格仅来自训练视角（与方式 A 隔离协议一致），改为 `--points-source roma`。

~~~bash
DATASET="/mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass"
HELDOUT="2,4,8,11,15,17,21,28,38,74"

# H0 密集参考 dense（71 视角）
CUDA_VISIBLE_DEVICES=0 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --train-cameras "0,1,3,5-7,9-10,12-14,16,18-20,22-27,29-37,39-73,75-80" \
  --eval-cameras "$HELDOUT" \
  --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_dense_120k"

# H1 稀疏先导 ring8（8 视角，优先跑）
CUDA_VISIBLE_DEVICES=1 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --train-cameras "0,3,24,30,37,50,56,60" \
  --eval-cameras "$HELDOUT" \
  --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_ring8_120k"

# H1 更稀疏 ring4（4 视角）
CUDA_VISIBLE_DEVICES=2 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --train-cameras "0,24,30,60" \
  --eval-cameras "$HELDOUT" \
  --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_ring4_120k"

# H1 窄弧对照 arc4（4 视角）
CUDA_VISIBLE_DEVICES=0 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --train-cameras "3,5,7,50" \
  --eval-cameras "$HELDOUT" \
  --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_arc4_120k"

# 训练结束后：独立评估 10 机位原生指标，并可导出 74–115 帧 PLY 供本节第 3 步统一评分
for split in dense ring8 ring4 arc4; do
  run_dir="_run_dualgs/v1_074_115_${split}_120k/4K_Actor4_Bass"
  CUDA_VISIBLE_DEVICES=0 uv run -m ftgspp.eval "$run_dir" "$run_dir/metrics.json"
done
~~~

将服务器产物回传本地后，按 [总计划第 4 节](../../plan.md) 执行 `export_ftgspp_ply.py` 导出 `point_cloud_74.ply`～`point_cloud_115.ply`，再直接用本节第 3 步的 `actor4_bass_v1.py evaluate --source "$data\heldout" --ply <ply目录> --output "$scores\ftgspp_<split>" --lpips` 接入统一评分与 `compare`/`report`。

#### 方式 C · 3DGS 风格自动间隔 Holdout（`--eval` / `--llffhold N`，用于 ftgspp 内部多组消融）

`--eval` 按原始 COLMAP 图像文件名主干字典序每 8 台留出 1 台（`--llffhold N` 可指定其他间隔）。**注意其留出机位集合与 V1 固定 10 机位不同**，仅用于 ftgspp 内部筛查正则权重、高斯预算和初始时宽，不直接混入 V1 主表：

~~~bash
DATASET="/mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass"

# 消融 1：白底 + reg=0.001 + 120k（基准）
CUDA_VISIBLE_DEVICES=0 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --eval --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_holdout8_120k_reg1e3"

# 消融 2：白底 + 原始 reg=0.01 + 120k
CUDA_VISIBLE_DEVICES=1 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --eval --background-color white --reg-opacity 0.01 --reg-scale 0.01 \
  --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 120000 --out "_run_dualgs/v1_074_115_holdout8_120k_reg1e2"

# 消融 3：白底 + reg=0.001 + 500k + 初时宽 0.3s
CUDA_VISIBLE_DEVICES=2 uv run scripts/convert_dualgs.py \
  --dataset "$DATASET" --scene 4K_Actor4_Bass \
  --fps 30 --frame-start 74 --frame-end 116 --scale 0.5 \
  --eval --background-color white --reg-opacity 0.001 --reg-scale 0.001 \
  --init-duration 0.3 --training-mode memory --eval-every 0 --iterations 30000 \
  --num-gaussians 500000 --out "_run_dualgs/v1_074_115_holdout8_500k_reg1e3"
~~~

<a id="v3-pre-gate"></a>

## V3 前收口门槛（H0 / H1 → V3 置信度与映射优化衔接清单）

在正式修改一阶段 Joints 追踪与二阶段映射／置信度代码之前，完成以下两道低成本收口核查，既作为论文消融表的干净基准行，也用来精确定位 V3 改动切入点：

1. **H0 与稀疏 `A` / `A0` 映射诊断收口**
   - 完成 `dense`（`DualGS` / `A` / `A0`）留出评分闭环，确认 H0 密集映射无工程退化；
   - 完成 `ring8`、`ring4` 的 `A` / `A0` 留出评分，并与 `diagnostics.json`（`offset_radius_ratio_mean/max`、`mapping_fallback_fraction`）和关键帧渲染（白底＋黑底）联动排查：定位当前 `local_anchor` 的主要失分来源（半径受限、邻居错绑，还是继承了阶段一 `cam 0` 顶部单视角飞点）。
2. **独立／模型无关 3D 几何证据与稀疏退化曲线补全**
   - 用已验证的白底适配版 `ftgspp` 补齐 `ftgspp_ring4` 与干净版 `ftgspp_dense`（与 `ftgspp_ring8` 统一采用 `max_duration = 1.0`、`marginal_gating = true`、`eval_cameras = []`、`120k / 30k`），连同 `DualRep` 画出 **`71 (dense) → 8 (ring8) → 4 (ring4)` 的稀疏退化斜率**；
   - 对 `joints_{ring8,ring4}`、`A/A0_{dense,ring8,ring4}`、`DualGS_dense` 与干净版 `ftgspp_{dense,ring8,ring4}` 统一补跑三项去同源偏置测试：
     1. **模型无关多视角深度一致性**：用统一 DuoGS 光栅化器（`override_color = z / Z_MAX`）在 10 个 `heldout` 机位渲染期望深度图 $D_v$ 与前景掩码 $A_v \ge 0.5$，计算跨留出机位反投影—重投影深度一致误差（中位数、P90、`< 1 cm / < 2 cm` 内点率），并导出关键帧深度图做定性对比；
     2. **跨架构交叉密集参考**：同时在 `DualGS dense Skins` 与干净版 `ftgspp_dense` 两套异构密集模型上交叉评估稀疏模型的留出深度误差与双向 Chamfer（消除仅用 `joints_dense` 带来的同源正则偏置），可选辅以 81 视角白底轮廓视觉外壳核对超界体积；
     3. **独立标定三角化 3D 物理地标 + 连续帧时序稳定性**：在 8 个关键帧对可见物理地标（琴头、琴桥、手腕、肘、鞋尖）用 $\ge 3$ 台大夹角标定原图三角化测 3D 误差，并统计同机位连续帧渲染相对 GT 帧间差分的时序抖动，以及 `DualRep Skins` 与 `ftgspp` 学出的有效时间窗 $\sigma_i$／常驻门控 $g_i$ 分布。

## 命令（PowerShell，人工执行）

<a id="run-by-split"></a>

### 按布局批量运行三种方法

从 DuoGS 仓库根目录执行。`Train` 默认启动一个后台进程，按顺序处理共享 Joints、DualGS Skins、DualRep Skins、ftgspp 数据准备与训练、ftgspp PLY 导出。H0 的 `dense` 默认包含 A 和 A0。稀疏组默认用 A。用 `-Foreground` 可以在当前窗口运行。

默认训练输出按方法和机位布局存放。下表的路径均相对 DuoGS 仓库根目录。

| 产物 | `dense` 的默认位置 |
| --- | --- |
| 共享 Joints 及其冻结归档 | `output/DualRep_Dual/actor4_bass_v1_074_115/dense/Joints/` |
| DualRep Skins | `output/DualRep_Dual/actor4_bass_v1_074_115/dense/A/` 和 `dense/A0/` |
| 原版 DualGS Skins | `output/DualGS/actor4_bass_v1_074_115/dense/` |
| ftgspp 数据、训练和 PLY | `output/FreeTimeGSPlusPlus/actor4_bass_v1_074_115/dense/` 下的 `input/`、`work/` 和 `ply/` |
| 统一评估和批次日志 | `output/DualRep_Dual/actor4_bass_v1_074_115/` 下的 `eval/` 和 `batch_logs/` |

其他机位布局使用 `ring8/`、`ring4/` 或 `arc4/`。可选的 DualGS 端到端密集组存到同一方法实验目录下的 `dense_full/`。如有旧版 V1 平铺输出，脚本可直接从旧路径续训和评分。指定自定义 `-RunRoot` 时，新结果写到该目录下的 `<方法>/<布局>/`，报告和批次日志仍集中在该目录。

~~~powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$runScript = '.\plans\DualRep_Dual\experiments_v1\scripts\run_actor4_bass_v1.ps1'
& $runScript -Task Train -Split dense -Preview
& $runScript -Task Train -Split dense
~~~

启动命令会显示 PID 和日志路径。日志位于运行根目录的 `batch_logs/` 下。用 `Get-Content -Encoding utf8 -Wait -LiteralPath <stdout.log 路径>` 查看进度，失败详情见同目录的 `stderr.log`。等 `exit_code.txt` 写出 `0` 后再评估。值为 `1` 表示批次失败。强制结束进程时可能没有退出文件。

~~~powershell
& $runScript -Task Evaluate -Split dense
& $runScript -Task Compare -Split dense -Against DuoGS -Model A,A0,Ftgspp
& $runScript -Task Report
~~~

换成 `-Split ring8`、`-Split ring4` 或 `-Split arc4` 可运行对应布局。用 `-Model Joints,DuoGS,A,Ftgspp` 可只跑 A 这一种 DualRep 配置。已有 Joints 且只补某个方法时，指定 `-Model DuoGS`、`-Model A` 或 `-Model Ftgspp`。H1 只看第一阶段时，用 `-Task Evaluate -Split <布局> -Model Joints`，或使用下文原有的多组 Joints 入口。

脚本默认使用相邻的 `E:\3dgs-exp\FreeTimeGSPlusPlus` 及其 `.venv\Scripts\python.exe`。使用其他 Windows 环境时给训练命令加 `-FtgsPython <已配置的 Python.exe>`，移动过源码时加 `-FtgsRepo <仓库路径>`。该解释器需要能导入本地 ftgspp、RoMa、PyTorch CUDA、pycolmap、`gsplat` 和 `plyfile`。批次只在 ftgspp 尚未完成时预检其环境。加 `-Preview` 可以打印从头运行时的命令。

批次中任何一步失败会停止。可以手动处理失败的模型，也可以沿用原来的布局和 `-RunRoot` 再执行同一条训练命令。脚本核对产物并跳过已完成的模型。

- **DualRep。** Joints 用 `stage1/checkpoints/latest.pt`，Skins 用最近的完整 `step_*.pt` 或 `init_skins.pt`，通过原生 `--resume` 续训。兼容性由训练入口校验。
- **DualGS。** 检查 42 帧 PLY。未完成的运行目录会保留为同级的 `.incomplete-…` 备份，再用原路径重新训练。
- **ftgspp。** PLY 导出已完成时跳过整组。已有最终权重时仅补导出。已有初始化时从 `init.pt` 重跑训练。更早失败时复用已准备完整的输入，从转换开始重试。需要替换的部分输出会先备份。

同一个 `-RunRoot` 同时只运行一个脚本训练批次。若用原生命令手动训练，等手动进程结束后再重新启动批次。`Evaluate` 独立运行，若有已写入的评估目录，可用 `-ScoreRoot` 选择新目录。定性查看按 [总计划](../../plan.md) 手动执行。

### 一键加载路径和执行任务

Windows PowerShell 中，`Set-Location` 等同于 `cd`，切换当前终端的工作目录。`$py`、`$data` 和 `$runs` 是 PowerShell 变量，可以在命令中直接换成对应路径。环境变量使用 `$env:NAME`。下面第二行用点号和空格运行脚本，把变量保留在当前窗口，并切换到仓库根目录。

~~~powershell
$runScript = 'E:\3dgs-exp\DuoGS\plans\DualRep_Dual\experiments_v1\scripts\run_actor4_bass_v1.ps1'
. $runScript
~~~

如果当前 PowerShell 的执行策略拦截了本地 `.ps1`，确认脚本内容后，可用 `powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass` 打开本次实验专用的窗口，再在其中执行上面两行。该设置随窗口关闭而结束。[PowerShell 执行策略](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies?view=powershell-5.1)

脚本默认只设置路径。也可以用 & 直接执行指定任务，省去加载变量这一步。加 -Preview 可先打印实际 Python 命令。

~~~powershell
& $runScript -Task Train -Model Dense -Preview

# H0：先生成共享 Joints，再训练三个 Skins 对照
& $runScript -Task Train -Model Dense
& $runScript -Task Train -Model DuoGS,A,A0
& $runScript -Task Evaluate -Model DuoGS,A,A0
& $runScript -Task Compare -Against DuoGS -Model A,A0
& $runScript -Task Compare -Against A0 -Model A

# H1：只训练 Joints，复用 H0 的 Dense
& $runScript -Task Train -Model Ring8,Ring4
& $runScript -Task Evaluate -Model Dense,Ring8,Ring4
& $runScript -Task Compare -Against Dense -Model Ring8,Ring4
& $runScript -Task Compare -Against Ring8 -Model Ring4
~~~

每个命令也可以只指定一个模型。可选的窄弧和端到端基线使用 Arc4 和 DuoGSFull。-Task Evaluate 会生成指标和观察帧渲染。缺少 LPIPS 权重时，对整组 H0 评估统一加 -SkipLpips。重新训练时用 -RunRoot 选择新的实验输出目录，重新评估已有模型时用 -ScoreRoot 指定新的评估目录。-DataRoot、-RunRoot 和 -ScoreRoot 均可接受相对仓库根目录的路径。默认数据已准备好。

<a id="markdown-results"></a>

### 生成 Markdown 结果汇总

完成至少一组评估后，运行下面的命令生成 `output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md`。每次补跑一组后可重新生成。若评估时指定了 `-RunRoot` 或 `-ScoreRoot`，汇总时传入相同参数。有 `-ScoreRoot` 时写到该目录下的 `results.md`。

```powershell
& $runScript -Task Report
# 使用当前会话中加载的路径，也可以直接运行 Python 入口
python $tool report --score-root $scores
```

汇总按 H0 密集完整重建、H1 Joints 和稀疏完整重建先导列出各模型的全段及动作阶段均值。未完成的 H0/H1 必跑组标为待评估。模型名称链接到逐帧／逐机位的 `scores.csv`。汇总只读取已有评分。两组之间的配对差值仍可用 `-Task Compare` 或 `compare` 查看，终端输出格式为 Markdown 表格。

<a id="optional-vram"></a>

### 按需记录训练显存

默认关闭。需要排查 OOM 或确认预算能否在本机运行时，在现有的一键训练命令后加 `-RecordVram`，例如：

```powershell
& $runScript -Task Train -Model A -RecordVram
```

采样器在启动前记一条基线，之后约每秒用 `nvidia-smi` 记录每张卡的总已用显存（MiB），保存到运行目录同级的 `<运行目录名>.vram.csv`。该值含其他进程用量，短暂峰值可能落在采样间隔内。批量训练的 `-RecordVram` 也覆盖 ftgspp 训练，分步命令则用 `$recordVram = $true`。ftgspp 自带的控制台 CUDA 统计由其原生代码输出。手动执行 `python -m DualRep_Dual.train` 时，也可用 `--record-vram` 单独打开 Skins 的 PyTorch 分配／保留峰值，单位为字节，写入 `stage2/train_log.jsonl`。训练资源数据用于运行诊断。

### 手动准备数据

如需重新创建数据，使用新输出路径。在同一卷上提取默认用硬链接。跨卷直接从 F 盘提取时加上 --copy。不要就地修改链接图像。

~~~powershell
$inputData = '.\data\DualGS_Dataset\4K_Actor4_Bass\image_white_undistortion'
& $py $tool prepare --source $inputData --output $data
~~~

### H0 训练

~~~powershell
& $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\dense" -m $dense --stage stage1 --dry-run
& $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\dense" -m $dense --stage stage1

& $py train.py -s "$data\dense" -m $base --training_mode 2 --motion_folder "$dense\stage1\track" --frame_st 74 --frame_ed 116 --frame_step 1 --resolution 2 --data_device cpu --test_iterations -1

& $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\dense" -m $a --stage stage2 --joints $archive
& $py -m DualRep_Dual.train --config "$data\A0.yaml" -s "$data\dense" -m $a0 --stage stage2 --joints $archive
~~~

### H0 同口径评估

~~~powershell
& $py $tool evaluate --source "$data\heldout" --ply "$base\ckt" --output "$scores\duogs" --lpips
& $py $tool evaluate --source "$data\heldout" --checkpoint "$a\stage2\checkpoints\step_030000.pt" --joints $archive --output "$scores\A" --lpips
& $py $tool evaluate --source "$data\heldout" --checkpoint "$a0\stage2\checkpoints\step_030000.pt" --joints $archive --output "$scores\A0" --lpips
& $py $tool compare --baseline "$scores\duogs" --run "$scores\A"
& $py $tool compare --baseline "$scores\duogs" --run "$scores\A0"
& $py $tool compare --baseline "$scores\A0" --run "$scores\A"
~~~

评估器逐相机调用同一渲染器、目标图像预处理和指标实现。`scores.csv` 包含每个帧／视角的指标，`diagnostics.json` 含 A/A0 映射诊断，`rgb` 下保存 8 个观察帧的预测、参照图及预测轮廓。比较表的差分为 run 减 baseline。LPIPS 首次运行需要 AlexNet 权重。暂时没有权重时三组同时去掉 `--lpips`。重跑时使用新的评估输出目录。

### H1 只训练 Joints

~~~powershell
foreach ($split in @('ring8','ring4')) {
    $jointRun = (Get-Actor4LayoutPaths $split).Joints
    & $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\$split" -m $jointRun --stage stage1
    if ($LASTEXITCODE -ne 0) { throw "Stage1 failed for $split" }
}
foreach ($split in @('dense','ring8','ring4')) {
    $jointRun = (Get-Actor4LayoutPaths $split).Joints
    & $py $tool evaluate --source "$data\heldout" --ply "$jointRun\stage1\track\ckt" --output "$scores\joints_$split"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $split" }
}
& $py $tool compare --baseline "$scores\joints_dense" --run "$scores\joints_ring8"
& $py $tool compare --baseline "$scores\joints_dense" --run "$scores\joints_ring4"
& $py $tool compare --baseline "$scores\joints_ring8" --run "$scores\joints_ring4"
~~~

可选的机位覆盖对照和端到端基线，各自按需执行。

~~~powershell
$arcJoints = (Get-Actor4LayoutPaths 'arc4').Joints
& $py -m DualRep_Dual.train --config "$data\A.yaml" -s "$data\arc4" -m $arcJoints --stage stage1
& $py $tool evaluate --source "$data\heldout" --ply "$arcJoints\stage1\track\ckt" --output "$scores\joints_arc4"
& $py $tool compare --baseline "$scores\joints_ring4" --run "$scores\joints_arc4"

& $py train.py -s "$data\dense" -m $fullBase --training_mode 0 --frame_st 74 --frame_ed 116 --frame_step 1 --resolution 2 --data_device cpu --test_iterations -1
& $py $tool evaluate --source "$data\heldout" --ply "$fullBase\ckt" --output "$scores\duogs_full" --lpips
& $py $tool compare --baseline "$scores\duogs_full" --run "$scores\A"
& $py $tool compare --baseline "$scores\duogs_full" --run "$scores\A0"
~~~

