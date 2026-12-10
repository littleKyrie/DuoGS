# 定性查看与模型导出操作指南（SuperSplat / Dynamic SIBR / ftgspp PLY）

> 本文档从研究总纲 [plan.md](plan.md) 拆出，记录跨实验版本通用的定性查看、PLY 导出与 Dynamic SIBR 打包流程（与 [video_extraction.md](video_extraction.md) 同属全局工程操作文档）。

---

## 1. 两种定性视图与三类方法对应关系

用 **SuperSplat Editor** 检查关键帧的高斯分布、分层和对应关系，用 DuoGS 的 **Dynamic SIBR** 固定观察视角播放帧序列，检查遮挡、重新显露、漂移和闪烁。两者都能播放已导出的离散帧。DualGS 与 DualRep_Dual 的最终重建使用其 Skins，两层同屏用于诊断；ftgspp 用一套自由时空高斯，先导出逐帧 PLY 后按同一流程查看。

| 方法 | SuperSplat（单帧 / 序列分层检查） | Dynamic SIBR（交互播放） |
| :--- | :--- | :--- |
| **DualGS** | Joints 来自 `track/ckt`，Skins 来自运行目录的 `ckt`。同帧导入可分别显示或同屏。 | 两个目录可分别打包播放。两层同屏时先逐帧合成再播放。 |
| **DualRep_Dual** | Joints 来自 `stage1/track/ckt`，Skins 用 `--export-ply`。同帧导入可分别显示或同屏。 | Joints 单层可从 `stage1/track` 打包，Skins 用 `--export-legacy`。两层同屏时先逐帧合成。 |
| **FreeTimeGSPlusPlus** | 先用第 4 节的导出入口生成最终模型在各时刻的 PLY，再查看单帧或序列。 | 把这些 PLY 和同坐标系的相机及启动文件打包后播放。 |

---

## 2. SuperSplat：单帧、分层与同屏检查

Joints 已保存为 `stage1/track/ckt/point_cloud_<frame>.ply`。Skins 用 `--export-ply` 在 CPU 上按帧导出标准 3DGS PLY，默认包含该帧由 Joints 驱动后的空间参数与时间不透明度。下例以第 20 帧演示，查看实际实验（如 V1 第 96 帧）时替换 `$run` 与帧号：

```powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = '.\.venv\Scripts\python.exe'
$run = '.\output\DualRep_Dual\4K_Actor4_Bass'
$checkpoint = "$run\stage2\checkpoints\step_030000.pt"
$joints = "$run\stage1\joints"
$still = "$run\inspect_skins_20"
& $py -m DualRep_Dual.evaluate --checkpoint $checkpoint --joints $joints --output $still --device cpu --export-ply --frames 20
```

操作要点：
- 分两次导入 `$run\stage1\track\ckt\point_cloud_20.ply` 和 `$still\ply\point_cloud_20.ply`，在 Scene Manager 分别命名为 `Joints`、`Skins`，保留原始坐标和变换。
- 用可见性或 Solo 切换两层，用 Centers 看中心、Rings 看投影足迹，两层同屏可核查对应位置。
- 播放短片段时，导出连续帧后按层将连续 PLY 导入为 Sequence，用 Timeline 对齐帧逐帧检查。

参考：[PlayCanvas 导入与序列](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/#importing-ply-sequences) · [图层可见性](https://developer.playcanvas.com/user-manual/supersplat/editor/scene-management/) · [Centers 与 Rings](https://developer.playcanvas.com/user-manual/supersplat/editor/editing-splats/)

---

## 3. Dynamic SIBR：交互播放与双层叠加

### 3.1 Windows 构建（已有可执行文件可跳过）

仅有源码时，使用 Visual Studio C++ 工具链、CUDA Toolkit、CMake 和 7-Zip，从仓库根目录构建并安装一次：

```powershell
cmake -S .\DynamicGaussianViewer -B .\DynamicGaussianViewer\build
cmake --build .\DynamicGaussianViewer\build --target install --config RelWithDebInfo
```

安装后从 `DynamicGaussianViewer/install/bin` 找到动态 Viewer 可执行文件。参考：[DuoGS Viewer 构建与启动](../../README.md#viewer) · [SIBR Windows 构建依赖](https://github.com/graphdeco-inria/gaussian-splatting#installation-from-source)

### 3.2 打包已有帧并启动 Viewer（单层 Joints 示例）

[utils/pack_sibr_viewer.py](../../utils/pack_sibr_viewer.py) 负责准备目录：从 `--model` 复制 `cfg_args`、`cameras.json` 和 `input.ply`，把 `--ply` 中选定帧放入 `--output` 下的 `ckt/`，并将首帧复制为启动用的 `point_cloud/iteration_0/point_cloud.ply`（`--output` 必须是新目录）：

```powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = '.\.venv\Scripts\python.exe'
$viewer = '.\DynamicGaussianViewer\install\bin\SIBR_gaussianViewer_app_rwdi.exe'
$run = 'E:\3dgs-exp\DuoGS\output\DualRep_Dual\4K_Actor4_Bass'
$track = "$run\stage1\track"
$frames = @(18, 19, 20, 21, 22)
$packed = "$run\inspect_sibr_joints_18_22"

& $py .\utils\pack_sibr_viewer.py --model $track --ply "$track\ckt" --output $packed --frames @frames
& $viewer -m $packed -s $packed -d "$packed/ckt/" -start 18 -end 23 --step 1
```

启动参数中 `-m` 指向打包目录，`-s` 显式使用其中相机，`-d` 指向逐帧 PLY 目录并保留结尾斜杠，`-end` 为右开边界。打包器可跨数据集和方法复用（DualGS Joints 用 `track/ckt`，Skins 用 `ckt`；ftgspp 用第 4 节导出的 SH 3 PLY 配同坐标系元数据）。

### 3.3 查看 DualRep_Dual Skins 或 Joints + Skins 双层叠加

`DualRep_Dual.evaluate --export-legacy` 会直接生成完整 Viewer 目录；需要同屏查看 Joints 与 Skins 相对位置时，用打包器的 `--overlay` 将两层逐帧合并（要求同坐标系、同帧号和同 PLY 属性布局）：

```powershell
$checkpoint = "$run\stage2\checkpoints\step_030000.pt"
$joints = "$run\stage1\joints"
$legacy = "$run\inspect_sibr_18_22"
& $py -m DualRep_Dual.evaluate --checkpoint $checkpoint --joints $joints --output $legacy --device cpu --export-legacy --frames @frames
& $viewer -m $legacy -s $legacy -d "$legacy/ckt/" -start 18 -end 23 --step 1

# 可选：将同一帧段的 Joints 与 Skins 双层叠加查看
$combined = "$run\inspect_sibr_combined_18_22"
& $py .\utils\pack_sibr_viewer.py --model $track --ply "$track\ckt" --overlay "$legacy\ckt" --output $combined --frames @frames
& $viewer -m $combined -s $combined -d "$combined/ckt/" -start 18 -end 23 --step 1
```

### 3.4 Viewer 运镜与逐帧检查要点
- **相机**：在 `Mode` 中选择 `FPS`、`Orbit` 或 `Trackball` 自由移动；`Snap to` 可跳至指定标定机位。
- **时间**：关闭 `Play` 后拖动 `Frame Id` 或点击 `prev` / `next` 逐帧查看（`Frame Id` 从 0 起算，对应导出首帧）；打开 `Play` 循环播放。
- **检查重点**：停在某帧绕看检查局部 3D 结构与飞点，从留出视角播放检查遮挡、重新显露与时序闪烁。

参考源码：[相机控制](../../DynamicGaussianViewer/src/core/view/InteractiveCameraHandler.cpp#L531) · [帧播放](../../DynamicGaussianViewer/src/projects/gaussianviewer/renderer/GaussianView.cpp#L601)

---

## 4. FreeTimeGS++ 逐帧 PLY 导出（供评测与 Viewer 复用）

在 `FreeTimeGSPlusPlus` 环境中执行 [export_ftgspp_ply.py](experiments_v1/scripts/export_ftgspp_ply.py)，指定含 `gaussians.pt` 与 `config.toml` 的训练目录（试看片段可加 `--frames 90 91 92`）：

```powershell
Set-Location 'E:\3dgs-exp\FreeTimeGSPlusPlus'
$exporter = 'E:\3dgs-exp\DuoGS\plans\DualRep_Dual\experiments_v1\scripts\export_ftgspp_ply.py'
$trained = '<包含 gaussians.pt 和 config.toml 的 ftgspp 训练目录>'
$ftgsPly = 'E:\3dgs-exp\DuoGS\output\FreeTimeGSPlusPlus\actor4_bass_v1_074_115\ring8\ply'
uv run --with plyfile python $exporter --run $trained --output $ftgsPly
```

输出 `point_cloud_<frame>.ply` 与时间戳清单 `export.json`，可直接用于 `actor4_bass_v1.py evaluate`、`eval_v1_geometry.py`、SuperSplat 导入或 Dynamic SIBR 打包。

---

## 5. 原生 `DualRep_Dual.evaluate` 评测补充

除 V1 统一评测脚本 `actor4_bass_v1.py evaluate` 外，也可调用 [DualRep_Dual/evaluate.py](../../DualRep_Dual/evaluate.py) 直接从 checkpoint 与 Joints 归档还原 Skins：
- 加 `--render --device cuda:0` 输出 `rgb/<frame>/<camera>.png` 与 `metrics.json`；
- 独立留出集使用 `--source <heldout_root> --split all`；
- 如具备对齐的独立轨迹或表面点云（NPZ 格式），可附加 `--reference-trajectories`、`--surface-prediction` 与 `--surface-reference`。
