# 多视角视频抽帧：DuoGS / DualRep 共用

入口为根目录 [utils/extract_video_frames.py](../../utils/extract_video_frames.py)。它不导入训练模型、不执行训练，也不写入输入视频目录；相机标定、去畸变、帧同步及初始点云由用户另行准备。

## 参数与输出约定

| 参数 | 含义与默认值 |
| --- | --- |
| `-i / --input` | 必填；包含各机位视频的目录，仅扫描当前层。 |
| `-o / --output` | 输出目录；省略或传入空字符串时使用项目根目录下的 `data/test`，不随终端工作目录改变。 |
| `--start` | 原视频的零基帧号，包含，默认 0。 |
| `--end` | 必填；原视频的结束边界，不包含。要求 `0 <= start < end`。 |
| `--mask [true/false]` | 默认 false；只写 `--mask` 等同 true。true 时保存白底合成后的 RGB PNG。 |
| `--backend auto/ffmpeg/opencv` | 默认 auto：有 FFmpeg 时优先使用，否则使用 OpenCV。 |
| `--ffmpeg` | FFmpeg 可执行文件名或绝对路径，默认从 PATH 查找 `ffmpeg`。 |
| `--extensions` | 默认 `.mp4`，大小写不敏感；例如 `.mp4 .mov .avi`。同名视频不能产生重复机位名。 |
| `--keep-frame-ids` | 保留原视频帧号作为时间目录名；默认从 0 重新连续编号。 |
| `--mask-dir` | 可选的现成灰度 mask 根目录，需同时开启 `--mask true`。 |
| `--mask-model` | 未提供现成 mask 时使用的 rembg 模型，默认 `u2net_human_seg`。 |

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

没有现成 mask 时，可选安装 rembg CPU 依赖，公共依赖约束继续生效：

```powershell
uv pip install --python .venv -c requirements.txt "rembg[cpu]"
```

再使用 `--mask true`，省略 `--mask-dir` 即启用自动人物分割。模型在一次运行中只创建一个 session，CPU 推理；首次使用可能下载模型权重到 rembg 的本地缓存。普通抽帧和已有 mask 合成不需要 rembg。本次开发没有安装 rembg 或下载分割模型。

`u2net_human_seg` 来自 [rembg 的人物分割模型接口](https://github.com/danielgatis/rembg#models)。它是逐图人物分割，不是特定舞者的身份跟踪；画面中的观众也可能被保留，暗光、运动模糊和跨帧一致性需要人工检查。需要严格保留单个舞者时，请提供已经校验的 `--mask-dir`，或后续替换 `create_masker()` 中的自动分割实现。脚本不会把模型失败降级为未分割图像。

## 完整性、内存和后续训练

- 一次处理一路视频，图像逐张处理，默认不占用训练 GPU；临时 PNG 位于输出目录下的 `.extract-*` 中。完成所有机位后再发布帧目录，最后写清单；解码/分割失败会清理临时目录。文件系统故障或发布阶段中断可能留下尚无清单的目录，应人工检查后使用新输出目录重试。
- 输出目录可以已有相机标定等非时间目录文件，但只要存在数字时间目录或 `frame_manifest.json` 就拒绝运行，防止混合两次提取；不提供覆盖选项。输入与输出不能相同或相互嵌套。
- 不对齐视频、不推断偏移、不插帧或截短不同机位。FPS 不一致、已知帧数不足、实际解码数量不足、mask 尺寸不符都会报错；容器元数据检查不能替代用户对同步和缺帧的校验。
- 不改变图像分辨率、不做去畸变，也不生成 `transforms.json`、COLMAP 标定或 PLY。若视频旋转元数据导致解码尺寸与报告值不同，脚本报错，需先明确统一朝向和标定对应关系。
- 当前示例视频为 25 FPS，抽取连续帧后 DualRep 的 `data.fps` 仍应设置为 25。上述默认重编号例子的训练范围为 `[0,100)`；保留源帧号时为 `[100,200)`。
- `-s` 应指向含数字时间目录及对应相机标定的输出目录。完整场景与人物白底请使用两个不同输出目录。后续模型可以保存到 `output/DanceSmash/0722/2026-07-22-213450/duogs/` 或 `dualrep/` 下各自实验子目录；根 data/output 已被 Git 忽略。

## 逻辑验证

检查脚本为 [tests/test_extract_video_frames.py](../../tests/test_extract_video_frames.py)，使用临时生成的双机位 MP4。运行方式：

2026-10-30 在 Windows / Python 3.12.15 下实际通过 13 项检查，包括 OpenCV 与临时 FFmpeg 7.1 的帧内容比较。可选 rembg CPU 依赖的 Windows/Python 3.12 解析也通过，选择 rembg 2.0.69 和 NumPy 1.26.4；这只验证依赖约束，不代表分割模型运行已验证。便携 FFmpeg 仅写入系统临时目录，未加入训练环境或仓库。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_extract_video_frames.py -v
```

设置 `DUOGS_TEST_FFMPEG` 为可执行文件路径可额外运行 FFmpeg 与 OpenCV 的实际区间结果比较；未设置时该项跳过。自动 rembg session 接口使用明确的 mock 检查，不代表实际模型质量已经验证；现成 mask 合成使用真实灰度图。未抽取用户实际数据、未运行训练。
