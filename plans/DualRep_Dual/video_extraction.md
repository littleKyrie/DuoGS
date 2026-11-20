# 多视角视频抽帧：DuoGS / DualRep_Dual 共用

入口为根目录 [utils/extract_video_frames.py](../../utils/extract_video_frames.py)。它不导入训练模型、不执行训练，也不写入输入视频目录；相机标定、去畸变、帧同步及初始点云由用户另行准备。

## 参数与输出约定

抽帧后的标定与片段首帧点云可以通过根目录 convert.py 的两种模式准备，具体命令见文末“标定与固定相机复用”。

| 参数 | 含义与默认值 |
| --- | --- |
| `-i / --input` | 必填；包含各机位视频的目录，仅扫描当前层。 |
| `-o / --output` | 输出目录；省略或传入空字符串时使用项目根目录下的 `data/test`，不随终端工作目录改变。 |
| `--start` | 原视频的零基帧号，包含，默认 0。 |
| `--end` | 必填；原视频的结束边界，不包含。要求 `0 <= start < end`。 |
| `--mask [true/false]` | 默认 false；只写 `--mask` 等同 true。true 时保存白底合成后的 RGB PNG。 |
| `--mask-method / --mask_method` | 自动分割方法：`rembg` 或 `rvm`，默认 rembg；仅在 mask 开启时加载模型。 |
| `--backend auto/ffmpeg/opencv` | 默认 auto：有 FFmpeg 时优先使用，否则使用 OpenCV。 |
| `--ffmpeg` | FFmpeg 可执行文件名或绝对路径，默认从 PATH 查找 `ffmpeg`。 |
| `--extensions` | 默认 `.mp4`，大小写不敏感；例如 `.mp4 .mov .avi`。同名视频不能产生重复机位名。 |
| `--exclude-camera-indices / --exclude-cameras` | 接受多个从 1 开始的排序索引，在视频检查和抽帧前排除对应机位，例如 `--exclude-cameras 95 121`。 |
| `--keep-frame-ids` | 保留原视频帧号作为时间目录名；默认从 0 重新连续编号。 |
| `--mask-dir` | 可选的现成灰度 mask 根目录，需开启 mask；沿用默认方法时读取外部 mask，与 `--mask-method rvm` 互斥。 |
| `--mask-model` | 两种方法统一的本地模型文件路径，按 `--mask-method` 加载；省略时按下文搜索顺序查找。rembg 使用标准文件名的 ONNX，RVM 使用 FP32 TorchScript。 |
| `--mask-device` | 两种方法共用设备策略，默认 `auto` 优先 GPU；支持 `cpu`、`cuda`、`cuda:N`，兼容旧名 `--rvm-device`。GPU 或后端不可用时回退 CPU，并报告原因。 |
| `--rvm-downsample-ratio` | RVM 内部粗尺度计算比例，范围 `(0,1]`；省略时为 `min(1,512/max(width,height))`。最终输出尺寸不变。 |
| `--rvm-warmup` | RVM 预热帧数，默认 0；从 `max(0,start-warmup)` 处理，但仍只保存 `[start,end)`。 |

以 `start=100, end=200` 为例，读取原视频第 100～199 帧。默认时间目录为 0～99，开启 `--keep-frame-ids` 后为 100～199；两者都提取 100 帧。机位名称保留视频文件名 stem：`001.mp4` 对应 `001.png`，不会自动改为 0 号机位。

```text
输出目录/
├── 0/
│   ├── 001.png
│   ├── 002.png
│   └── ...
├── 1/
├── ...
└── frame_manifest.json
```

清单记录原视频路径、尺寸、容器报告的 FPS/帧数、原始 `[start,end)`、逐帧编号映射、训练输出帧范围和 mask 方式。`calibration_prepared=false` 表示此工具没有准备相机/点云，不表示现有相机文件已经被检查。

## 视频差异告警与机位排除

C017 起，机位之间报告的帧数或 FPS 不一致、请求 end 超过部分视频尾部，以及正常解码提前结束，均打印 WARNING 并继续处理。程序采用用户指定的“缺失发生在尾部”假设，按解码帧编号对应时间目录。差异告警和实际缺失范围会写入 frame_manifest.json，供人工检查同步情况。实际中间丢帧仍可能造成后续机位时间错位，应结合画面或时间戳确认。

例如请求 `[1500,1750)`，某机位只解码到编号 1746，就保存该机位的 1500～1746，在源帧 1747～1749 对应目录中留空该机位图片。帧目录仍按完整请求范围建立，所有机位均缺失的尾部目录可以为空。PNG 文件只覆盖实际解码成功的帧，RVM 预热与状态按该机位实际可用的连续帧推进。读取失败导致 OpenCV 提前停止时，同样记录为假定尾部缺失。FFmpeg 返回失败状态、文件无法打开、非法尺寸、分割错误等仍作为失败终止本次运行。

排除参数的编号与 convert 一样从 1 开始，第 1 个编号对应列表第 0 个位置。抽帧脚本先列出当前层符合 extensions 的全部视频，按视频文件名的不区分大小写字典序排序，建立完整索引，再排除指定项。比如 `001.mp4～130.mp4` 的完整列表中，95 对应 `095.mp4`。数字名称按字典序排列，例如 `1.mp4`、`10.mp4`、`2.mp4`。至少保留一个视频，索引 0、负数、越界或全部排除会报错。排除发生在元数据检查前，因此被排除机位的 FPS、帧数和解码情况不会影响本次提取。

```powershell
uv run python utils/extract_video_frames.py -i "F:/datasets/DanceSmash/0721/2026-07-21-162239" -o "data/DanceSmash/0721/2026-07-21-162239" --start 1500 --end 1750 --mask --mask-method rvm --exclude-cameras 95
```

frame_manifest.json 新增以下信息。

| 字段 | 含义 |
| --- | --- |
| `camera_mapping` | 排除前的完整视频列表，保存 index、video_name、原始 path、image_name 和 excluded。index 始终使用原始排序编号。 |
| `videos[*].camera_index` | 本次保留机位在上述完整列表中的索引。输出图片名称继续使用原视频 stem。 |
| `videos[*].extracted_frame_count` | 该机位实际保存的图片数量，RVM 预热帧另行处理。 |
| `videos[*].extracted_source_start/end_exclusive` | 实际保存图片对应的源帧区间。无图片时区间为空。 |
| `videos[*].missing_source_range` | 假定缺失的尾部源帧 `[start,end)`，没有缺失时为 null。 |
| `warnings` | 元数据差异和实际短帧告警。 |
| `extracted_image_count` | 全部保留机位实际保存的图片总数。 |
| `all_requested_images_present` | 所有保留机位是否都有完整请求区间的图片。 |
| `fps / fps_reference_video` | 第一个保留机位报告的 FPS 及其文件名。各机位自己的 FPS 保存在 videos 中。 |

frame_count 和 frame_mapping 仍描述请求范围，可用 videos 内的实际区间判断各机位图片是否存在。完成后程序打印实际图片数量和请求帧目录数量。清单存在表示本次处理结束，是否齐全请检查 all_requested_images_present。

两个脚本的索引规则一致，各自的排序对象是本次输入列表。抽帧排除后，其余文件的名字与原视频对应。若把这些图片交给 convert，其输入列表已缩小，排序索引可能变化，应按文件名及对照记录核验。人工处理缺失图片和同步后，再将完整的选定机位序列用于训练。

## 保留背景

在项目根目录 PowerShell 中执行：

```powershell
.\.venv\Scripts\python.exe utils/extract_video_frames.py --input "E:\3dgs-exp\datasets\DanceSmash\0722\2026-07-22-213450" --output "data/DanceSmash/0722/2026-07-22-213450/full_scene" --start 100 --end 200 --mask false
```

输出路径完全由 `--output` 决定，不会再自动添加 full_scene 或数据集名称。默认目录的示例：

```powershell
.\.venv\Scripts\python.exe utils/extract_video_frames.py --input "E:\3dgs-exp\datasets\DanceSmash\0722\2026-07-22-213450" --start 100 --end 200
```

没有 FFmpeg 时可直接使用 `--backend opencv`。OpenCV 从视频开头顺序读取，避免关键帧跳转造成所选区间偏移；起始帧很靠后时会耗时更长。FFmpeg 使用解码帧编号过滤并禁止补帧，不通过 `-ss` 或 FPS 重采样近似帧范围。FFmpeg 可从 [官方入口](https://ffmpeg.org/download.html) 获取；脚本不会自动安装它。

## 可选人物 mask

已有分割结果时，使用以下布局；这里的目录号必须是**原视频帧号**，即使输出将从 0 重新编号：

```text
现成mask目录/
├── 100/
│   ├── 001.png
│   └── 002.png
├── 101/
└── ...
```

mask 应为与抽帧图像尺寸一致的灰度图：255 为前景，0 为背景，可以有中间透明度。脚本按 `RGB * alpha + 255 * (1-alpha)` 合成白底 RGB，不缩放 mask，不自动推断黑白反转。

```powershell
.\.venv\Scripts\python.exe utils/extract_video_frames.py --input "E:\3dgs-exp\datasets\DanceSmash\0722\2026-07-22-213450" --output "data/DanceSmash/0722/2026-07-22-213450/foreground_white" --start 100 --end 200 --mask true --mask-dir "E:/path/to/masks"
```

没有现成 mask 时，rembg 默认优先使用 GPU。推荐先移除 CPU 版 ONNX Runtime，再直接安装 GPU 依赖，公共 NumPy 等约束继续生效；GPU 包自身也支持 CPU 推理和回退，不需要同时安装 CPU 包。已删除的两份 mask requirements 文件不再使用：

```powershell
uv pip uninstall --python .venv onnxruntime
uv pip install --python .venv -c requirements.txt "rembg[gpu]==2.0.69" "onnxruntime-gpu>=1.21,<1.27"
```

再使用 `--mask true --mask-method rembg` 即启用自动人物分割；method 和 device 省略时分别默认 rembg、auto。session 在帧间复用，发生设备回退时才重建 CPU session；权重按统一规则从本地加载，不触发 rembg 自动下载。安装示例固定 rembg 2.0.69 的 session 接口，并选择 `onnxruntime-gpu>=1.21,<1.27`，匹配当前 CUDA 12.8 / cuDNN 9.x 环境；不使用新版默认 CUDA 13 GPU 包。兼容规则见 [ONNX Runtime 官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)。

脚本先导入 torch 加载兼容的 CUDA/cuDNN DLL，再尝试 CUDAExecutionProvider。GPU session 显式禁用 ORT 内部隐式回退；缺少 CUDA provider、DLL 不兼容或 GPU 执行错误时，由共享设备策略明确切到 CPU，重新构造 CPU session 并重试当前帧。这样终端和清单记录的设备与实际运行一致。普通抽帧、已有 mask 合成和 RVM 不需要 rembg。

如只需要 CPU rembg，可直接安装以下依赖。两个 ORT 安装包使用同一个 Python 模块，选择其一：

```powershell
uv pip uninstall --python .venv onnxruntime-gpu
uv pip install --python .venv -c requirements.txt "rembg[cpu]==2.0.69"
```

CPU ORT 下可显式使用 `--mask-device cpu`；使用默认 auto 时也会在 GPU 后端不可用后切到 CPU。

## 统一模型路径与本地搜索

两种方法均使用 `--mask-model FILE`，原 `--rvm-checkpoint` 已移除。显式路径按当前终端目录解析，支持 `~`，必须是现有文件；指定不存在或不匹配的文件时直接报错，不再悄悄选择其他权重。省略路径时，按以下根目录顺序递归检索标准文件名：

1. 项目根目录的 `checkpoints/<mask-method>/`，例如 `checkpoints/rembg/` 或 `checkpoints/rvm/`。
2. 项目根目录的整个 `checkpoints/`，包括更深的子目录；项目位置不受终端工作目录影响。
3. rembg 专用缓存：优先 `U2NET_HOME`；未设置时使用 `XDG_DATA_HOME/.u2net`，两者均未设置时为用户目录 `.u2net`。当前机器通常为 `C:\Users\KLYG\.u2net`。RVM 不搜索此目录。
4. 两种方法均检查 Torch Hub 的标准权重目录：`TORCH_HOME/hub/checkpoints`；未设置 TORCH_HOME 时为 `XDG_CACHE_HOME/torch/hub/checkpoints`，再默认至用户目录 `.cache/torch/hub/checkpoints`。此工具独立计算标准位置，不依赖其他进程中调用过的 `torch.hub.set_dir()`。

每个根目录内优先寻找默认变体，再寻找其他支持变体：rembg 顺序为 `u2net_human_seg.onnx`、`u2net.onnx`、`u2netp.onnx`、`isnet-general-use.onnx`、`birefnet-general.onnx`；RVM 顺序为 `rvm_mobilenetv3_fp32.torchscript`、`rvm_resnet50_fp32.torchscript`。同一搜索层出现多份同名文件时，报错要求显式指定路径。没有模型时列出搜索位置和支持名称；不会联网下载、搬移已有缓存或扫描整个 C 盘。

rembg 必须保留上述标准文件名，即使显式传入路径也如此：名称用于选择该架构的归一化、输入尺寸与输出处理，而本地 session 覆盖下载入口，直接加载指定文件。任意重命名的 ONNX 无法可靠推断其预处理，需恢复原名。RVM 显式路径可使用其他文件名，但后缀必须为 `.torchscript`，内容必须兼容 FP32 RVM 六输出接口；普通 `.pth` 不能直接加载。

示例：在原抽帧命令后附加 `--mask true --mask-method rembg --mask-model "C:/Users/KLYG/.u2net/u2net_human_seg.onnx"`，或 `--mask true --mask-method rvm --mask-model "checkpoints/rvm/rvm_mobilenetv3_fp32.torchscript"`；放入默认目录后也可省略 `--mask-model`。`mask=false` 和外部 mask 不查找模型。终端打印最终路径，清单中两种方法均保存 `checkpoint` 绝对路径及 `checkpoint_sha256`。根 `checkpoints/` 已加入 Git 忽略规则。

`u2net_human_seg` 来自 [rembg 的人物分割模型接口](https://github.com/danielgatis/rembg#models)。它是逐图人物分割，不是特定舞者的身份跟踪；画面中的观众也可能被保留，暗光、运动模糊和跨帧一致性需要人工检查。需要严格保留单个舞者时，请提供已经校验的 `--mask-dir`，或后续替换 `create_masker()` 中的自动分割实现。脚本不会把模型失败降级为未分割图像。

## 使用 RVM 时序抠像

RVM 使用 [官方递归状态接口](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md)，本脚本加载官方提供的本地 FP32 TorchScript 文件，使用现有 PyTorch。模型在整个运行中加载一次；每个机位按时间顺序传递四个循环状态，换机位时全部重置。不从 TorchHub 执行远程源码，也不自动下载权重。

从 [官方 v1.0.0 发布页](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0) 下载 `rvm_mobilenetv3_fp32.torchscript`；也可使用该页的 `rvm_resnet50_fp32.torchscript`。例如在项目根目录准备 MobileNetV3 模型：

```powershell
New-Item -ItemType Directory -Force checkpoints/rvm
Invoke-WebRequest -Uri "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.torchscript" -OutFile "checkpoints/rvm/rvm_mobilenetv3_fp32.torchscript"
```

普通 `.pth` 文件只包含 state dict，需要额外网络定义，不能直接传给此入口。请使用 FP32 TorchScript 文件；模型加载到策略选定的 GPU 或 CPU，以 float32 单帧推理。

```powershell
.\.venv\Scripts\python.exe utils/extract_video_frames.py --input "E:\3dgs-exp\datasets\DanceSmash\0722\2026-07-22-213450" --output "data/DanceSmash/0722/2026-07-22-213450/foreground_rvm" --start 100 --end 200 --mask true --mask-method rvm --mask-model "checkpoints/rvm/rvm_mobilenetv3_fp32.torchscript" --rvm-device cuda --rvm-downsample-ratio 0.2 --rvm-warmup 10
```

此例会按各视频原帧号处理 90～199 帧，前 10 帧只建立时序状态，保存的仍是原帧 100～199，对应输出目录 0～99。默认 warmup=0 时从 start 帧以空状态开始。机位之间不共享状态；同一机位的输入必须连续，默认解码流程保证这一点。

默认 auto 优先 GPU；两个模型均可用 `--mask-device cpu` 强制 CPU，或 `--mask-device cuda:N` 选择 GPU，旧的 `--rvm-device` 名称保留为同一参数的别名。RVM 一次只保留当前机位的一张输入图和四个同设备状态，模型权重复用，不同时处理 130 路视频。GPU 推理失败后模型及上一有效帧的四个状态迁移至 CPU，再重试当前帧；不会重置该机位的时序状态或重复推进帧号。未提供比例时，粗尺度长边最多为 512；对于 4K 全身视频，可以像示例一样从 0.2 开始比较，具体取值由片段效果决定，不改变输出分辨率或相机内参。

RVM 的预测包含 foreground 和 alpha；当前工具只使用 alpha，与原始 RGB 合成白底，不用预测的 foreground 替换原始颜色。循环状态用于时间一致性，不会自动建立跨机位约束，也不是指定舞者的身份跟踪。观众、暗光和运动模糊仍需人工检查。

清单额外记录 RVM 权重绝对路径和 SHA-256、设备、缩放规则、实际预热帧数与每机位状态重置策略。使用 `--mask false --mask-method rvm` 不需要提供权重，也不会导入或运行 RVM。`--mask-dir` 与 RVM 互斥，避免用户选择 RVM 后却实际读取了外部 mask。

## 两种方法共用的设备约定

`MaskDevicePolicy` 统一管理设备选择与一次 CPU 重试：auto 优先 GPU；显式 cpu 不探测 GPU；CUDA 或后端不可用及设备执行错误会打印回退原因，后续帧继续使用 CPU。模型损坏、输入错误、非法设备名称或超出可用范围的 GPU 编号仍报错，不降级为未分割图片；CPU 重试失败也会报错。清单的 `requested_device`、`device`、`fallback_reason` 保存请求、最终设备和实际回退原因，rembg 另记 `execution_providers`。未发生回退时 reason 为 null。

后续新增分割算法应复用此策略，处理自身模型和时序状态的设备迁移；约定见 [utils/AGENTS.md](../../utils/AGENTS.md)。设备参数只管理神经网络推理，视频解码、PNG 读写和白底合成仍使用现有流程。

## 完整性、内存和后续训练

- 神经网络 mask 默认优先 GPU，必要时回退或显式使用 CPU。一次处理一路视频、单张图像。临时 PNG 位于输出目录下的 `.extract-*` 中。完成所有机位后再发布帧目录，最后写清单；解码/分割失败会清理临时目录。文件系统故障或发布阶段中断可能留下尚无清单的目录，应人工检查后使用新输出目录重试。
- 输出目录可以已有相机标定等非时间目录文件，但只要存在数字时间目录或 `frame_manifest.json` 就拒绝运行，防止混合两次提取；不提供覆盖选项。输入与输出不能相同或相互嵌套。
- 视频按请求帧编号提取，FPS/帧数差异和尾部不足告警后继续。各机位保存实际可用图片，清单记录缺失区间。训练前由用户检查同步及图片齐全性，mask 尺寸不符等处理错误会终止运行。
- 不改变图像分辨率、不做去畸变，也不生成 `transforms.json`、COLMAP 标定或 PLY。若视频旋转元数据导致解码尺寸与报告值不同，脚本报错，需先明确统一朝向和标定对应关系。
- 当前示例视频为 25 FPS，抽取连续帧后 DualRep_Dual 的 `data.fps` 仍应设置为 25。上述默认重编号例子的训练范围为 `[0,100)`；保留源帧号时为 `[100,200)`。
- `-s` 应指向含数字时间目录及对应相机标定的输出目录。完整场景与人物白底请使用两个不同输出目录。后续模型可以保存到 `output/DanceSmash/0722/2026-07-22-213450/duogs/` 或 `dualrep_dual/` 下各自实验子目录；根 data/output 已被 Git 忽略。

## 逻辑验证

检查脚本为 [tests/test_extract_video_frames.py](../../tests/test_extract_video_frames.py) 和 [tests/test_rvm_masking.py](../../tests/test_rvm_masking.py)，使用临时生成的双机位 MP4。运行方式：

2026-10-30 在 Windows / Python 3.12.15 下实际通过 13 项检查，包括 OpenCV 与临时 FFmpeg 7.1 的帧内容比较。可选 rembg CPU 依赖的 Windows/Python 3.12 解析也通过，选择 rembg 2.0.69 和 NumPy 1.26.4；这只验证依赖约束，不代表分割模型运行已验证。便携 FFmpeg 仅写入系统临时目录，未加入训练环境或仓库。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_extract_video_frames.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rvm_masking.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_mask_gpu_policy.py -v
```

设置 `DUOGS_TEST_FFMPEG` 为可执行文件路径可额外运行 FFmpeg 与 OpenCV 的实际区间结果比较；未设置时相应检查跳过。自动 rembg session 接口使用明确的 mock 检查，现成 mask 合成使用真实灰度图。

2026-11-02 增加 RVM 后，两组检查合计 24 项全部通过（13 项原工具回归、11 项 RVM 集成），包含实际 FFmpeg/OpenCV 预热区间比较。RVM 递归语义检查使用小型 TorchScript 替身验证状态传递和机位隔离；另将官方 MobileNetV3 FP32 权重下载至系统临时目录，在 PyTorch 2.7.0 / CPU 上以合成 RGB 验证真实模型加载、连续推理、alpha 尺寸和状态重置。结果见 [检查记录](changes/V1-C010/pretrained_smoke.json)，不代表舞者分割质量、CUDA 推理或 4K 显存效果已经验证。未抽取用户实际数据、未运行训练。

同日 C011 改为 GPU-only 后，13 项回归、11 项 CUDA RVM 集成与 6 项设备/provider 策略检查共 30 项通过。另以 RTX 5080 实际检查官方 RVM 模型与 rembg 模型的合成图 GPU 推理，rembg 使用临时隔离的 ORT GPU 1.26.0、原 `.venv` 未改动。图 CPU 回退与运行时 fallback 均禁用；此检查验证接口和设备策略，不评价人物质量、4K 显存或训练效果。证据见 [C011 附件](changes/V1-C011/README.md)。

同日 C012 按新约定恢复 CPU 支持并统一 GPU 优先策略，替代 C011 的 GPU-only 运行规则。20 项设备/RVM 检查与 13 项抽帧回归共 33 项通过，包括显式 CPU、CUDA/provider 不可用、GPU 推理失败后重试、RVM 状态连续性以及无关输入错误不回退。另以官方 RVM/rembg 模型分别完成 auto→cuda:0 与显式 cpu 的合成 RGB 推理；使用已有临时 ORT GPU 1.26.0，未更换用户环境。证据见 [C012 附件](changes/V1-C012/README.md)。未抽取实际数据、未训练，也未评价人物分割质量或 4K 显存。

## 标定与固定相机复用

### 按排序索引排除机位

两种模式均接受 `--exclude-camera-indices 1 95`，简写别名为 `--exclude-cameras 1 95`。程序按本次 `-s/input` 下图片的相对文件名进行不区分大小写的字典序排序，编号从 1 开始，编号 1 对应排序列表的第 0 个位置。比如完整文件为 `001.png` 到 `130.png` 时，95 对应 `095.png`。名称为 Alpha、middle、zebra 时，分别对应 1、2、3。数字名称的顺序按字典序确定，例如 `1.png`、`10.png`、`2.png`。

convert 的输入是抽帧图片，图片保留视频文件名 stem 时可对应原机位。图片的 COLMAP image_id/camera_id 由数据库管理，排除参数使用本次输入列表的排序索引。若输入列表缺少或新增文件，排序索引可能改变，请查看终端列出的排除项及输出 `camera_selection.json` 中的完整 index/name/excluded 对照。reuse 另记录 used，表示该机位实际参与本次复用。

```powershell
uv run python convert.py --mode calibration -s "data/DanceSmash/0721/calibration_filtered" --exclude-cameras 95
uv run python convert.py --mode reuse -s "data/DanceSmash/0721/clip_01" --calibration_path "data/DanceSmash/0721/calibration" --exclude-cameras 95 121
```

两条命令的 input 图片应事先放入各自源目录。标定模式通过 `camera_selection_images.txt` 向 feature_extractor 传入保留列表，复用模式在构建新首帧数据库和已知位姿模型前筛选。输入图片仍保留在原位置。至少需要两个保留机位，reuse 还要求至少两个已注册视角实际可用。索引 0、负数或越界索引会报错。

启用排除时，标定输出需要使用含 input 的新工作目录，已有 distorted/sparse/images 等结果会触发检查，以避免旧数据库匹配继续使用被排除机位。`--skip_matching` 不能与标定排除同时使用。reuse 沿用新输出目录要求。抽帧脚本也提供同名排除参数，其排序对象是本次输入视频列表，FPS/帧数差异按前述告警规则处理。

`convert.py --mode calibration` 为默认模式，从 `-s/input` 估计相机并输出去畸变图像、COLMAP 模型和 `sparse/0/points3d.ply`。例如在项目根目录执行以下命令。

```powershell
uv run python convert.py --mode calibration -s "data/DanceSmash/0722/calibration" --camera SIMPLE_RADIAL
```

同一相机布置下的新片段，先把其训练首帧的同步多视角原始图片放入 `clip_01/input`，文件名与标定机位保持一致，然后执行复用模式。

```powershell
uv run python convert.py --mode reuse -s "data/DanceSmash/0722/clip_01" --calibration_path "data/DanceSmash/0722/calibration"
```

`--calibration_path` 指向含 `distorted/sparse/0` 的标定根目录。输入图片使用原始标定尺寸，程序按注册机位名称选择共同视角，缺少的已标定机位打印 warning，至少需要两个有效视角。未注册的机位可在后续补充标定后使用。复用适用于相机位置、镜头参数和输入裁剪保持一致的采集片段。

复用流程先为新首帧提取特征并生成新数据库，再按名称把标定内参写入数据库，为新的 image_id/camera_id 建立对应的已知位姿文本模型，重置全部旧点观测，进行匹配与固定内参的 point_triangulator 三角化。输出内外参与原标定逐项校验后，执行首帧去畸变，写出含零法线的彩色 PLY。几何关系保持在标定世界坐标系。流程依据 COLMAP 的已知相机位姿重建接口。[官方流程](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses)

主要输出如下。

```text
clip_01/
  input/                         原始首帧多视角图片
  distorted/database.db          新首帧特征及匹配
  distorted/sparse/0/            新首帧三角化模型
  images/                        首帧去畸变图片
  sparse/0/                      去畸变后的模型
  sparse/0/points3d.ply           训练初始化点云
```

把 `images/` 中的首帧图片放入训练序列的起始数字目录，例如 `0/`。后续帧继续使用同一标定和相同去畸变设置，组织为 `1/`、`2/` 等，再将 `-s` 指向 `clip_01` 训练。模式 reuse 当前准备一个首帧，多帧图片准备按前述逐帧去畸变流程执行。

复用要求输出位置尚无 distorted/sparse/images 或缩放图片目录，`input/` 和已有数字帧目录可以存在。重建阶段在临时目录执行，子命令失败或固定参数校验失败时清理临时结果，可修正后重试。发布阶段的文件系统错误可能留下部分目录，需检查后换新输出位置。`--skip_matching` 与 reuse 互斥，`--resize` 在两种模式均可使用。COLMAP 不在 PATH 时，通过 `--colmap_executable` 指定程序路径。

C015 的 12 项合成转换检查覆盖旧流程结束统计、复用 CLI、数据库 ID 重映射、固定内参写入、位姿变化拒绝、缺少机位/尺寸错误、空点云和失败重试。COLMAP 命令使用替身，实际 COLMAP 版本和重建质量需在用户环境验证。
