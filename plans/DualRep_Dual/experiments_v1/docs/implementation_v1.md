# DualRep_Dual v1 实现、运行与逻辑检查

使用文档更新：2026-11-26，V1-C026 将训练显存记录设为按需开启。V1-C025 将实验包、输出和计划目录统一命名为 DualRep_Dual。使用入口见 [DualRep_Dual README](../../../../DualRep_Dual/README.md)。

文档补充：2026-11-09，V1-D007 记录[训练恢复基础设施重构方案](plan_train_v1.md#training-resume-design)，V1-D008 补充[阶段归档、验证与结果使用的命名和边界](plan_train_v1.md#stage-handoff-design)。两项已按 V1-C018 实施，当前入口见第 9.13 节；C019 已统一检查点命名且拒绝旧格式，详见第 9.14 节。

更新时间：2026-11-13。依据 `plan_train_v1.md` 实现 A：稳定 owner、逐帧局部邻居、有界细节修正。按最新约定，原 DuoGS 训练源码保持不变；joints 训练循环复制到 `DualRep_Dual/joints/training_loop.py`，checkpoint、恢复和阶段调度的改动全部位于 DualRep_Dual 内。此前添加到根目录 `train.py` 的 hook 已移除，该文件已恢复为原始版本。根 README 与新增 uv 依赖清单提供环境安装入口；共享视频抽帧工具位于 `utils/extract_video_frames.py`，支持 rembg 与 RVM 可选 mask。

## 改动记录与功能恢复索引

本记录长期保留各次变更的动机、功能边界、涉及代码及验证证据，供后续 review、调整和恢复功能时检索。第 0—9 节描述**当前实现**；这里保存**实现如何演进及为什么演进**。后续功能被替换或移除时，保留原条目，通过新条目说明替代关系和恢复条件。

### 编号、当前状态与历史依据

- `V1-Cxxx` 标识一次代码、配置或测试变更（包括修复、重构及代码注释修改），`V1-Dxxx` 标识一次独立文档或维护约定变更。它们与 A/A0/B/C 实验方案、checkpoint 的 `version=1` 分开使用。
- 当前代码记录更新至 **V1-C026**。下一次代码或配置变更使用 `V1-C027`。独立文档仍为 **V1-D009**，下一次独立文档变更使用 `V1-D010`。
- 下列历史条目于 **2026-10-28 补录**，依据已保留的会话需求、当前源码、第 8/9 节验证记录及 `baseline_provenance.json`，按能够确认的功能批次归并。过去没有逐次保存的编辑顺序、精确时间和中间 diff 不作推断；日期未单独记录的条目明确标为“历史补录”。
- 记录建立时，Git HEAD 为 `8962272`；`DualRep_Dual/` 与本 implementation 文档尚未作为独立改动提交。因此，下面的逻辑编号**不是可直接 checkout 的 Git revision**，也不代表已经保存了各批次的完整历史源码。原 DuoGS 来源 revision/blob/hash 可查 [baseline_provenance.json](../../DualRep_Dual/joints/training_provenance.json)，该文件用于原训练副本溯源，不能替代整个 DualRep_Dual 的版本历史。

| 编号 | 范围与意图 | 当前状态 |
| --- | --- | --- |
| [V1-C001](#v1-c001) | 首次实现两阶段 DualRep_Dual：冻结 joints 轨迹、A/A0 时域 skins、检查及结果查看能力。 | 主体保留；阶段一启动和恢复由 C002/C003 演进。 |
| [V1-C002](#v1-c002) | 增加阶段一完整恢复，以及 3DGS 风格 `-s/-m` 输入输出别名。 | 恢复和 CLI 功能保留；当时放在根 train.py 的 hook 已由 C003 迁移。 |
| [V1-C003](#v1-c003) | 将 joints 训练循环和恢复 hook 隔离到 DualRep_Dual，恢复原 DuoGS 源文件。 | 当前代码组织方式。 |
| [V1-C004](#v1-c004) | 按语义整理 26 个模块的函数分组空行，补充简短中文注释；保存整理前源码与可逆补丁。 | 分组保留；注释语言由 C005 更新，历史源码依据继续保留。 |
| [V1-C005](#v1-c005) | 将 147 条中文代码注释改为英文，更新开发约定，并提供基于指定 3DGS 目录的风格建议。 | 英文注释保留，其余风格参考由 C006 采用。 |
| [V1-C006](#v1-c006) | 将风格参考写入 AGENTS，手动整理 20 个模块的参数、状态、返回值和公式排版。 | 当前约定；不设强制行长、不引入格式工具，运行语义与签名保持不变。 |
| [V1-C007](#v1-c007) | 增加 uv 依赖文件、根 README 安装步骤及虚拟环境忽略规则。 | uv 入口保留；默认依赖组合由 C008 更新，旧解析证据保留。 |
| [V1-C008](#v1-c008) | 核对用户填写的 cu128 三件套，同步公共依赖、uv 注释和 README。 | 当前默认依赖；Windows/Linux Python 3.10 解析通过，未实际安装或编译。 |
| [V1-C009](#v1-c009) | 新增共享抽帧脚本：原始视频区间、逐时间多机位 PNG、可选白底 mask、清单与防覆盖。 | 13 项合成视频检查通过；不改变训练逻辑，不处理实际视频。 |
| [V1-C010](#v1-c010) | 增加 RVM/rembg 方法选择、RVM 时序状态及可选预热，保留原抽帧接口。 | 24 项工具检查及官方 TorchScript CPU 合成输入检查通过；实际分割质量由用户验证。 |
| [V1-C011](#v1-c011) | 两种神经网络 mask 强制 CUDA、统一设备参数、禁用 rembg CPU 回退。 | 历史策略由 C012 替代；30 项检查及官方模型 GPU 检查证据保留。 |
| [V1-C012](#v1-c012) | 统一 GPU 优先、显式 CPU 和设备失败后 CPU 重试，补充未来算法约定。 | 当前策略；33 项检查及两种官方模型 GPU/CPU 合成推理通过。 |
| [V1-C013](#v1-c013) | 统一模型文件参数与本地 checkpoints/库缓存检索，停用独立 mask 依赖文件。 | 40 项检查通过；两种官方模型 GPU/CPU 合成推理通过。 |
| [V1-C014](#v1-c014) | convert.py 在程序结束时输出特征与几何验证匹配的最大、最小和平均数量。 | 5 项结束流程检查通过，并只读验证现有 COLMAP 数据库。 |
| [V1-C015](#v1-c015) | convert.py 增加固定标定复用、首帧重新三角化、去畸变和训练 PLY 输出。 | 12 项合成转换检查通过，真实 COLMAP 重建待用户验证。 |
| [V1-C016](#v1-c016) | calibration/reuse 按输入排序索引排除机位并记录文件名对照。 | 17 项合成转换检查通过。 |
| [V1-C017](#v1-c017) | 抽帧差异告警后继续，允许缺尾帧并支持排序机位排除及映射清单。 | 合成抽帧、FFmpeg/OpenCV、模型策略与 RVM 回归检查，见本条结果。 |
| [V1-C018](#v1-c018) | 实施 TrainingResume 基类/阶段子类，区分训练恢复、归档策略和阶段二轨迹输入。 | 54 项 CPU 合成检查及新旧源码状态/归档等价核对通过；未训练。 |
| [V1-C019](#v1-c019) | 统一两阶段检查点 format，删除旧名称及旧源码签名兼容。 | 55 项 CPU 合成检查通过；旧格式文件直接拒绝。 |
| [V1-C020](#v1-c020) | 测试目录统一为 tests，更新命名约定并忽略本地测试包。 | `python -m DualRep_Dual.tests` 的 55 项 CPU 合成测试通过，训练源码不变。 |
| [V1-C021](#v1-c021) | joints 训练接口按阶段命名，与 skins 对称，保留独立来源映射。 | 56 项 CPU 合成测试通过；原版文件及命名还原后的训练 AST 保持一致。 |
| [V1-C022](#v1-c022) | 将 joints 的三个全局训练对象改为逐帧函数的显式参数。 | 57 项 CPU 合成测试通过；训练函数体及恢复边界不变。 |
| [V1-C023](#v1-c023) | 为 initialize_skins 的七步初始化流程补充阅读注释。 | 仅注释；AST、可执行 token 和阶段一签名输入保持一致。 |
| [V1-C024](#v1-c024) | Review 基准脚本迁入 `DualRep_Dual/tests/bench_mapping.py`；策略私有检查保持原位。 | 57 项测试通过；训练逻辑与检查点兼容性不变。 |
| [V1-C025](#v1-c025) | 实验包、模块、计划和已有输出统一命名为 DualRep_Dual。 | 57 项测试通过；32 个检查点显式迁移，模型数值及 PLY/冻结帧分片保持不变。 |
| [V1-C026](#v1-c026) | 显存统计改为按需开启；动态 Viewer 打包器移到共享工具目录。 | 两种采集口径见 V1 实验说明，检查点格式不变。 |
| [V1-D001](#v1-d001) | 补充模块职责、调用链及实现 report。 | 已融入第 9 节。 |
| [V1-D002](#v1-d002) | 增加 A0/A/B/C 编号与实现状态说明。 | 已保留在方案编号说明中。 |
| [V1-D003](#v1-d003) | 补充配置注释、参数计算及与 ftgspp 的来源关系。 | 已保留在第 2 节。 |
| [V1-D004](#v1-d004) | 在文档开头补充完整流程、公式与代码入口。 | 已保留在第 0 节。 |
| [V1-D005](#v1-d005) | 将 0.1 改为可独立阅读的完整方案描述。 | 当前 0.1 表述方式。 |
| [V1-D006](#v1-d006) | 建立本改动日志、恢复索引与后续同步维护约定。 | 持续沿用的维护约定。 |
| [V1-D007](#v1-d007) | 补充训练恢复基类、阶段子类、命名、兼容与迁移方案。 | 设计见方案第 10.5 节，已由 C018 实施。 |
| [V1-D008](#v1-d008) | 区分训练恢复、阶段一归档、已有归档处理和阶段二验证与读取。 | 设计见方案第 10.6 节，已由 C018 实施。 |
| [V1-D009](#v1-d009) | 新增独立 DualRep_Dual README，说明训练、恢复、输入输出及评估导出。 | 独立于根 DuoGS README；运行代码、配置及检查点签名不变。 |

### 代码变更

<a id="v1-c001"></a>

#### V1-C001：首次实现两阶段训练与 A/A0（历史补录）

- **需求与意图：** 以 DuoGS joints 表示和原训练逻辑为 baseline，先捕获整段几何/形变，再以冻结轨迹支撑时域 skins 的外观细化；控制修改范围和显存，真实训练由用户手动执行。
- **功能内容：** 建立阶段调度、首帧点云准备、逐帧 joints PLY 的冻结 CPU 归档及完整性检查；多时刻预算播种；稳定 owner、首帧参考候选池、A 动态邻居与 A0 固定邻居对照；有界空间修正和时间 opacity/gate；随机帧单视角 skins 训练、阶段二完整状态保存/恢复；CPU 诊断、逐帧渲染及 legacy 序列导出。relocation 保持关闭。
- **代码检索：** [train.py](../../DualRep_Dual/train.py)、[baseline_runner.py](../../DualRep_Dual/joints/trainer.py)、[storage.py](../../DualRep_Dual/joints/storage.py)、[sequence.py](../../DualRep_Dual/joints/sequence.py)；[initialization.py](../../DualRep_Dual/skins/initialization.py)、[local_anchor/manifest.json](../../DualRep_Dual/skins/positions/local_anchor/manifest.json)、[temporal.py](../../DualRep_Dual/skins/temporal.py)、[skins/trainer.py](../../DualRep_Dual/skins/trainer.py)、[checkpoint.py](../../DualRep_Dual/utils/checkpoint.py)、[evaluate.py](../../DualRep_Dual/evaluate.py)、[legacy_export.py](../../DualRep_Dual/utils/legacy_export.py)、`DualRep_Dual/tests/`。这些链接指向当前文件，其中阶段一部分已包含后续修改。
- **验证证据：** 第 8 节记录首次实现于 2026-10-27 通过 28 项合成逻辑检查；后续验收扩充到 40 项。没有真实训练、CUDA rasterization 或实验质量结论。现有材料不足以把所有配套文件的编辑进一步拆成独立历史批次。
- **恢复/替换边界：** A/A0 可通过配置切换。若替换整套 skins 位置策略，按 manifest 同步处理策略私有目录、工厂分支、默认配置、测试 fixture 和 checkpoint 构造状态，保留公共接口及 joints 轨迹。恢复特定初始化/损失行为应限定到对应函数和配置，不覆盖后续的阶段一恢复或 CLI 能力。该批次没有独立 Git commit/中间源码快照，精确逐字恢复需要另有源码依据。

<a id="v1-c002"></a>

#### V1-C002：阶段一完整恢复与输入输出别名（历史补录）

- **需求与意图：** 支持 joints 阶段在单帧迭代中途、帧提交边界恢复，并让输入/输出参数与原版 3DGS 一致。
- **前后变化：** 从已有 joints 训练桥接，扩展为恢复 GS、Adam、增密统计、图/warp、RNG、相机顺序/未消费栈、帧游标及已完成输出前缀的完整状态；支持 `all` 恢复调度和归档续接。CLI 增加 `-s/--source_path`、`-m/--model_path`，保留 `--source/--run`。当时 checkpoint hook 加在根目录 `train.py`，wrapper 执行该根入口。
- **代码检索：** [joints/resume.py](../../DualRep_Dual/joints/resume.py) 的 `JointCheckpoint`、[joints/stage1.py](../../DualRep_Dual/joints/stage1.py)、[baseline_runner.py](../../DualRep_Dual/joints/trainer.py)、[train.py](../../DualRep_Dual/train.py)、[storage.py](../../DualRep_Dual/joints/storage.py)、[test_stage1_resume.py](../../DualRep_Dual/tests/test_stage1_resume.py)；当前 hook 位于 C003 的本地副本，原根入口已恢复。完整状态字段及调用边界见第 9.12 节。
- **验证证据：** 第 8 节记录加入恢复后 39 项合成检查通过，覆盖状态/RNG/Adam、帧边界、归档续接、CLI 和调度等；没有执行 optimizer.step 或真实训练。
- **恢复/替换边界：** CLI 别名与阶段一恢复可以分别调整。恢复逻辑涉及 hook、控制器、wrapper、runner、输出前缀和归档联动，不能只恢复一个函数。后续恢复该批次的功能意图时，沿用 C003 的源码隔离约定，将相应行为放在 DualRep_Dual 内。该批次根 hook 版本的源码签名与 C003 不同，旧阶段一 checkpoint 不会被当前代码自动接受；转换需单独核对模型、状态和签名。未保存该中间实现的完整源码快照。

<a id="v1-c003"></a>

#### V1-C003：joints 训练副本隔离，保持原 DuoGS 源码不变（历史补录）

- **需求与意图：** 用户明确要求保留原 DuoGS 代码，通过复制必要 joints 训练代码，在 DualRep_Dual 内实现训练重启与恢复。
- **前后变化：** 将根入口中的 joints 训练函数、必要 logger/report 复制到 [baseline_train.py](../../DualRep_Dual/joints/training_loop.py)，保留许可与训练算法，在本地副本加入 joints-only 调度和 checkpoint hook；[stage1.py](../../DualRep_Dual/joints/stage1.py) 改为 runpy 执行本地副本；[resume.py](../../DualRep_Dual/joints/resume.py) 的代码签名改为引用本地训练源。根 `train.py` 恢复到原 Git 基线。未修改的 GaussianModel、Scene、loss、图约束、Warpper 和 renderer 继续只读复用。
- **来源与验证：** [baseline_provenance.json](../../DualRep_Dual/joints/training_provenance.json) 记录原源码 revision `8962272d2447e3b69ef3aa6030ceb11cd175012b`、blob、LF 内容 hash、复制函数与依赖。最新完整检查为 40 项合成检查通过，并检查原文件按 LF/CRLF 归一后的基线一致性、本地 joints 函数去除 hook 后的 AST 一致性及 wrapper 执行目标；原根文件 Git diff 为空。没有真实训练。
- **接口与状态：** 外部启动、`-s/-m`、`--resume` 参数保留；恢复能力沿用 C002。阶段一代码签名变化，C002 根 hook 版本 checkpoint 不自动兼容；阶段二读取路径保持，但仍校验自身配置与 joints 来源。
- **恢复/替换边界：** 当前可据此定位训练算法副本、调度、checkpoint 控制器和来源记录。以后调整其中任一项，应同步检查 wrapper 目标、源码签名、恢复状态和 AST 验证。恢复旧功能时默认保留“原 DuoGS 源码不变”的约定，将功能迁回本地副本；原 baseline 的 revision 仅能恢复原 DuoGS 文件，不能据此恢复过去整个 DualRep_Dual。完整当前运行方式见第 0、3、9.12 节。

<a id="v1-c004"></a>

#### V1-C004：函数语义分组与中文注释整理（2026-10-28）

- **需求与意图：** 用户希望函数内部按模块语义穿插空行，并补充简短注释，便于从入口跟读配置、数据交接、初始化、局部映射、训练和结果查看。
- **前后变化：** 在 26 个模块添加职责说明及步骤注释，用空行分隔参数处理、输入校验、状态构造、数学计算、读写和阶段衔接。只改注释与空行，保留原 docstring、函数签名、表达式、控制流、导入顺序和异常文本；配置、随机采样、loss、梯度路径及训练行为均未改变。
- **代码范围：** `DualRep_Dual/train.py`、`evaluate.py`、`core/types.py`；`joints/baseline_runner.py`、`storage.py`、`sequence.py`；`skins/initialization.py`、`temporal.py`、`render_adapter.py`、`trainer.py`；`skins/positions/base.py`、`factory.py`、`local_anchor/config.py`、`mapping.py`、`model.py`、`losses.py`；`utils/config.py`、`io.py`、`checkpoint.py`、`data.py`、`geometry.py`、`legacy_export.py`、`memory.py`；`evaluation/geometry.py`、`diagnostics.py`、`trajectories.py`。完整逐文件清单及 before/after 校验值见 [manifest.json](changes/V1-C004/manifest.json)。
- **兼容与边界：** `joints/baseline_train.py`、`resume.py`、`stage1.py` 参与阶段一原始源码 hash 签名，保留其原有排版、注释和文件字节，防止纯可读性改动使旧快照失配。全部 14 个签名输入及原根 `train.py` 校验值与整理前一致。checkpoint schema、算法/配置签名、构造状态、optimizer 与缓存接口保持原样；C003 已有的来源和兼容检查继续生效。
- **本次验证：** 对整理前捕获的全部 46 个 Python 文件进行 AST 与可执行 token 序列比较，全部一致；语法检查通过；现有 **40 项 CPU 合成检查通过**。以 `git apply --reverse --check` 验证本次补丁可反向匹配。没有新增测试函数，也没有执行真实训练、参数优化或 CUDA rasterization。
- **源码依据：** [整理前源码快照](changes/V1-C004/before_sources.zip) 保存当时工作区的 46 个 Python 文件原始字节；[readability.patch](changes/V1-C004/readability.patch) 保存 26 个模块的真实增量；[manifest.json](changes/V1-C004/manifest.json) 记录源码、AST、补丁及快照校验值。它们是 C004 相对修改前工作区的依据，不代表其他历史批次都有源码快照。
- **恢复说明：** 可根据清单选择某个模块，仅恢复该次空行/注释风格。先核对当前内容与补丁/after hash；若已有后续逻辑修改，按意图合并而不整文件覆盖。恢复也追加新的 C 编号，保留算法与后续功能。使用说明见 [本次变更附件](changes/V1-C004/README.md)。
- **文档同步：** 更新当前编号、此条记录及第 8/9.1 节，在 `DualRep_Dual/AGENTS.md` 补充后续采用语义分组和简短注释的风格约定。

<a id="v1-c005"></a>

#### V1-C005：英文注释与原版 3DGS 风格参考（2026-10-28）

- **需求与意图：** 用户要求将 DualRep_Dual 代码注释统一为英文，将“函数代码模块之间空行并添加简短英文注释”写入 AGENTS，并在后续决定整体风格前，参考 `E:/3dgs-exp/gaussian-splatting` 的实际代码提出建议。
- **前后变化：** 将 V1-C004 在 26 个 Python 模块添加的 147 条中文注释逐条转换为简短英文，保留语义分组空行、已有英文注释、docstring、许可头、函数签名、表达式、导入顺序、异常文本和配置值。该批次只改代码注释，训练行为、数学计算和接口均未改变。
- **约定与建议：** [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md) 将注释语言改为英文并保留语义空行规则；Python/YAML 的新注释与 docstring 使用英文，说明文档可继续使用中文。用户指定的 3DGS 源码目录作为只读风格参考；整体行长、格式化工具、导入重排和命名整理等建议见第 0.11 节，尚未执行全目录格式化或批量重命名。
- **代码范围：** `train.py`、`evaluate.py`、`core/types.py`；`joints/baseline_runner.py/storage.py/sequence.py`；skins 初始化、位置策略、时域表示、训练与渲染适配；配置、IO、数据、checkpoint、几何、导出和缓存工具；`evaluation/` 指标模块。完整 26 文件清单见 [manifest.json](changes/V1-C005/manifest.json)。检查范围还覆盖其余 Python 文件及 YAML 配置注释。
- **兼容与验证：** 46 个 Python 文件 AST 和可执行 token 序列与修改前一致，现有 40 项 CPU 合成检查及语法检查通过。14 个阶段一源码签名输入保持原样，其中三个 DualRep_Dual 签名文件原本已为英文注释，本次无需修改。原根 `train.py` 和 3DGS 参考目录保持原样；未执行训练、参数优化或 CUDA rasterization。
- **源码依据与恢复：** [修改前源码及约定快照](changes/V1-C005/before_sources.zip)、[真实变更补丁](changes/V1-C005/english_comments.patch)、[校验清单](changes/V1-C005/manifest.json) 与 [使用说明](changes/V1-C005/README.md) 保存本次依据。恢复中文注释时可以按文件或补丁有范围处理，同时核对英文注释开发约定；后续已有逻辑改动时避免整文件覆盖。恢复也登记新的 C 编号，保留旧条目。
- **文档同步：** 更新顶部版本指针和本记录，新增第 0.11 节的风格观察/建议，补充第 8/9.1 节验证及当前注释状态；保留 C004 的历史记录、快照与补丁。

<a id="v1-c006"></a>

#### V1-C006：采用 3DGS 风格参考并手动整理排版（2026-10-28）

- **需求与意图：** 用户同意由代码撰写与 review 维护风格，将第 0.11 节除强制行长/自动格式化之外的标准作为参考写入 AGENTS，并整理 DualRep_Dual 当前代码。
- **约定内容：** [AGENTS.md](../../DualRep_Dual/AGENTS.md) 明确四空格缩进、语义分组和简短英文注释，新代码的 snake_case/CamelCase 命名、既有 3DGS 接口兼容、参数/返回值换行、公式间距及新增导入分组。当前不设强制行长，不引入 Black/Ruff 等格式依赖；既有导入顺序和有意的惰性导入保留。
- **代码变化：** 按具体代码块展开训练入口参数、默认配置字典、PLY/相机转换、种子属性、checkpoint 构造、局部映射、优化器日程、导出元数据和评估返回值；整理数学运算与路径运算的空格，并补充训练日志步骤的英文注释。仅修改空白、换行和注释，函数签名、名称、表达式结构、执行顺序、随机采样、loss 和状态字段均未改变。
- **范围：** 共 20 个模块：`train.py`、`evaluate.py`、`core/types.py`；`joints/storage.py/sequence.py`；`skins/initialization.py/temporal.py/trainer.py`、`skins/positions/local_anchor/model.py/mapping.py/config.py`；`utils/config.py/io.py/checkpoint.py/geometry.py/data.py/legacy_export.py`；`evaluation/geometry.py/trajectories.py/diagnostics.py`。完整清单及逐文件前后校验值见 [manifest.json](changes/V1-C006/manifest.json)。
- **验证与兼容：** 现有 40 项 CPU 合成检查及语法检查通过；全部 46 个 Python 文件的 AST、可执行 token 序列与整理前一致。14 个阶段一源码签名输入及根 `train.py` 保持原始字节，三个 DualRep_Dual 签名文件不参与本次排版；YAML 配置值和文件保持不变。未修改原 DuoGS/3DGS 目录，未新增测试函数、依赖或 formatter 配置，未执行训练及参数更新。
- **源码依据与恢复：** [修改前源码及约定快照](changes/V1-C006/before_sources.zip)、[真实排版补丁](changes/V1-C006/manual_style.patch)、[校验清单](changes/V1-C006/manifest.json) 及 [说明](changes/V1-C006/README.md) 保存本批次依据。可按文件/代码块恢复布局，并同步核对 AGENTS；已有后续逻辑修改时按意图合并，不整文件覆盖。恢复另记新的 C 编号，历史 C004/C005 附件继续保留。
- **文档同步：** 更新顶部版本指针、本记录、第 0.11 节适用状态以及第 8/9.1 节验证和代码范围说明。

<a id="v1-c007"></a>

#### V1-C007：uv 依赖配置与安装说明（2026-10-29）

- **需求与意图：** 用户希望将原 Conda 环境配置迁移到 uv，并提供对应 requirements 与根 README 安装命令；保留原训练实现及 Conda 路线供对照。
- **配置变化：** 新增根 [requirements-uv.txt](../../requirements-uv.txt)，复用原 `requirements.txt` 的运行依赖，固定 `torch==2.1.2+cu118`、`torchvision==0.16.2+cu118`、`torchaudio==2.1.2+cu118`；沿用 NumPy 1.26.4，限制 `opencv-python<4.12`，加入兼容旧 PyTorch 扩展构建的 setuptools/wheel/packaging/ninja。原 requirements 文件保持原样，清单是直接依赖配置，不是跨平台全量锁文件。
- **安装流程：** 根 [README 的 uv 章节](../../README.md#setup-with-uv-alternative) 包含 Windows/Linux uv 安装、子模块初始化、Python 3.10 环境、指定 `cu118` 后端的依赖安装、系统 CUDA_HOME/nvcc 和编译器要求。先安装 torch 与构建工具，再分别用 `--no-build-isolation --no-deps` 构建三个本地 CUDA 扩展，最后检查依赖和导入。所有包安装显式指定 `--python .venv`；`.gitignore` 增加 `.venv/`。
- **兼容与范围：** 运行源码、算法、配置 YAML、loss、checkpoint schema 和源码签名均未修改。uv 管理 Python 包，不安装系统 CUDA Toolkit、GPU 驱动、C++ 编译器或原生 viewer。迁移已有实验应维持其原 Python/PyTorch/CUDA 和扩展组合；现有恢复版本检查保留，不承诺跨 PyTorch 版本恢复。
- **本次验证：** uv 0.13.5 的 `uv pip compile` 在 `--python-version 3.10 --python-platform windows/linux --torch-backend cu118 --no-build --no-python-downloads` 下均解析成功，并检查三个 CUDA torch 包、NumPy 和构建工具版本。另在已有临时 CPU 检查环境执行 `uv pip install --python <env-dir> --dry-run --no-deps numpy==1.26.4 --offline`，验证目录形式的 Python 参数可用且计划不改变环境。仅解析/静态检查，没有运行包安装、GPU 导入、扩展编译、训练或参数更新；没有重跑与此变更无关的 40 项合成检查。
- **当前安装边界：** 工作区中 `simple-knn` 与 `fused-ssim` 子模块未初始化，本次不执行拉取；三个扩展的实际构建和 GPU 验证由用户按 README 在目标机器完成。两个目标平台的解析结果仅作为本次证据，不替代硬件/编译验证。
- **源码依据与恢复：** [变更附件](changes/V1-C007/README.md) 保存修改前源码/文档、真实补丁、校验清单及 Windows/Linux 依赖解析证据。可以有范围恢复根 README、忽略规则或移除新增 uv 清单；保留原 Conda requirements 与全部 DualRep_Dual 运行代码。恢复另记新的 C 编号。
- **文档同步：** 更新本条、当前版本指针和第 1/8/9.1 节；未改动既有训练流程公式与算法说明。

<a id="v1-c008"></a>

#### V1-C008：同步 PyTorch 2.7.0 / CUDA 12.8（2026-10-29）

- **需求与意图：** 用户需要 Windows + RTX 50 系显卡安装路线，并要求检查两份已部分修改的 requirements。此次直接更新现有 uv 清单，不另建新清单；保留原 Conda 路线与 C007 历史。
- **配置变化：** 用户填写的 `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128`、`torchaudio==2.7.0+cu128` 与 [PyTorch 官方组合](https://pytorch.org/get-started/previous-versions/#v270) 一致，原样保留。公共 `requirements.txt` 恢复 NumPy 1.26.4 与 `opencv-python<4.12`，用于减少本次迁移变量，不表示 PyTorch 2.7 必须使用 NumPy 1.x。uv 清单引用公共清单，移除重复 OpenCV 项、修正 cu118/旧 PyTorch 注释，保留构建工具约束。PyTorch 选择仍由安装路线控制，公共清单不强行升级旧 Conda 的 torch。
- **安装流程：** README 的 uv 默认后端改为 `cu128`，CUDA_HOME 改为 12.8，预期输出改为 `2.7.0+cu128 12.8 True`。补充新环境、RTX 50 系背景、系统 Toolkit/驱动/编译器和三个扩展重新构建要求；保留用户其他 README 改动。
- **兼容与范围：** 仅调整依赖及安装/实现文档。DualRep_Dual Python/YAML、原 DuoGS 源码、loss/梯度、checkpoint schema、归档及源码签名保持不变；升级 PyTorch 不代表旧 checkpoint 自动兼容，续训应保留原实验环境。uv 不安装系统 Toolkit、驱动、MSVC 或 viewer。
- **实际验证：** uv 0.13.5 分别以 `--python-version 3.10 --python-platform windows/linux --torch-backend cu128 --no-build --no-python-downloads` 执行 `uv pip compile requirements-uv.txt`，均成功；确认 cu128 三件套、NumPy 1.26.4、OpenCV 4.11.0.86 及构建工具约束。另核对文件完整性、文档及补丁。未创建环境、安装包、编译扩展、执行 GPU 导入或训练，也未在新环境重跑旧 40 项合成检查；解析成功不代表 RTX 50 系扩展构建已验证。
- **源码依据与恢复：** [变更附件](changes/V1-C008/README.md) 保存本任务开始时的工作区快照、补丁、校验清单和两平台解析证据。快照已包含用户填写的 cu128 三件套和当时未完成的其他修改，不是 C007 原版；恢复旧 cu118 路线应结合 C007 附件按功能合并。恢复另记 C 编号，保留后续代码。
- **文档同步：** 更新当前编号、索引及第 1/8/9.1 节；训练算法、公式和模型 YAML 未改变。

<a id="v1-c009"></a>

#### V1-C009：共享多视角视频抽帧与可选 mask（2026-10-30）

- **需求与意图：** 用户手动准备相机参数、同步与片段范围，需要一份位于根 utils 的独立脚本，供原 DuoGS 和 DualRep_Dual 共用；原视频只读，mask 可选，同时保留带背景场景的使用方式。
- **入口与布局：** 新增 [utils/extract_video_frames.py](../../utils/extract_video_frames.py)，参数为输入目录、默认 `data/test` 的输出目录、零基 `[start,end)`、默认 false 的 mask。仅扫描当前层 MP4，允许扩展后缀；同一时刻写入 `<frame>/<video_stem>.png`。默认从 0 重编号，可用 `--keep-frame-ids` 保留原帧号；`frame_manifest.json` 保存源帧映射、FPS、输出范围和 mask 信息。
- **解码与失败边界：** auto 优先 FFmpeg，无可执行文件时使用现有 OpenCV。FFmpeg 按解码帧号过滤，OpenCV 顺序读取，均不重采样或补帧。一次处理一路相机、单张图像；暂存在输出目录下，全部相机解码/分割成功后发布帧目录并最后写清单。已有数字目录或清单时拒绝覆盖；输入输出不能相同或嵌套。文件系统错误或发布阶段中断仍可能留下未完成目录，需要人工检查后换新输出。
- **mask 方式：** false 保留 RGB 背景，不导入分割模型；true 可以读取 `<mask-dir>/<原视频帧号>/<机位>.png`，或通过可选 rembg 的本地 CPU 模型生成人物 mask，最终写白底 RGB。自动模型 session 复用，首次使用可能下载权重；通用人物分割不保证只选择舞者或跨帧一致性。需要单人精确结果时使用校验后的外部 mask。核心 requirements 不加入分割依赖，安装示例保留现有公共约束。
- **训练接口与兼容：** 未改变原 DuoGS/DualRep_Dual Python 训练源码、YAML、loss、梯度、checkpoint、归档或恢复签名。此工具只准备图片，不运行 COLMAP、去畸变、标定或点云生成。DualRep_Dual 的 fps 应取清单值，训练范围应取输出帧号；RGB/白底使用不同输出目录。根 data/output 的既有 Git 忽略规则保持。
- **实际验证：** Windows Python 3.12.15 下，新增 [tests/test_extract_video_frames.py](../../tests/test_extract_video_frames.py) 的 13 项检查通过，使用临时双机位 MP4 验证 `[start,end)` 内容、布局、RGB/白底合成、源文件 hash 不变、编号保留、默认参数、独立工作目录 CLI、FPS/名称冲突、防覆盖和失败清理。额外通过临时 FFmpeg 7.1 可执行文件验证实际提取结果与 OpenCV 一致。rembg 接口为 mock，不代表模型推理已验证；真实外部 mask 合成已验证。uv 对 Windows/Python 3.12 的可选 `rembg[cpu]` 与公共约束解析成功，选择 rembg 2.0.69 / NumPy 1.26.4。未安装分割包、下载分割模型、提取实际视频、运行训练或重跑既有 40 项算法检查。
- **来源与恢复：** [附件](changes/V1-C009/README.md) 保存文档修改前快照、新工具及测试的真实补丁、源码 hash 和检查摘要；编号不是 Git commit。删除工具、对应测试、README/本指南入口即可取消这项预处理能力，不需要改变训练模块；后续已有改动时按功能合并，恢复另记 C 编号。
- **说明同步：** 增加 [完整抽帧说明](video_extraction.md)，更新 README、当前索引和第 1/8/9.1 节。

<a id="v1-c010"></a>

#### V1-C010：增加 RVM 时序 mask 后端（2026-11-02）

- **需求与意图：** 用户希望在启用 mask 后，通过输入参数选择 rembg 或 RVM；此处只扩展共享预处理工具，不修改 DuoGS/DualRep_Dual 的训练算法。
- **CLI 与兼容：** [抽帧脚本](../../utils/extract_video_frames.py) 新增 `--mask-method`，兼容别名 `--mask_method`，可选 rembg/rvm，默认 rembg，旧命令继续有效。RVM 使用 `--rvm-checkpoint` 的本地 FP32 TorchScript 文件、默认 cpu 的 `--rvm-device`、可选内部缩放比例和默认 0 的 `--rvm-warmup`。mask=false 时不加载任何分割方法，也不要求 RVM 权重；已有 mask 方式继续保留，但与显式选择 RVM 互斥。
- **RVM 设计：** `RvmMasker` 使用现有 torch 加载本地模型，不复制上游网络源码；模型只加载一次，按同一机位连续帧传递四个循环状态，换机位时重置。使用 inference_mode、float32、单帧和当前机位状态；可指定 CUDA，默认 CPU。默认内部粗尺度长边不超过 512，原始输出尺寸不变。使用预测 alpha 与原 RGB 合成白底，不使用预测 foreground 替换颜色。
- **预热与输出：** warmup>0 时每个视频从 `max(0,start-warmup)` 处理，预热帧只更新状态，不发布图片；保存帧仍严格为 `[start,end)`，重编号/保留原 ID、FPS 和清单的既有语义不变。清单新增 RVM 模型路径/SHA-256、设备、缩放、实际预热和状态重置策略。外部 mask 与 rembg 不预热；错误不会降级为未分割结果。
- **训练与依赖边界：** 原 DuoGS/DualRep_Dual 训练 Python、YAML、loss/梯度、checkpoint、归档及恢复签名保持不变；两份核心 requirements 未改动。FP32 TorchScript 模型由用户显式下载并指定，脚本不自动下载权重。RVM 与 rembg 都不保证只选舞者或跨机位一致性，数据质量仍需人工检查。
- **实际验证：** 原工具 13 项回归与新增 [RVM 集成检查](../../tests/test_rvm_masking.py) 11 项，共 24 项通过；使用实际合成 MP4 验证 OpenCV/FFmpeg 预热一致性，使用小型 TorchScript 替身验证四状态传递、机位隔离、连续性、mask=false 不加载模型、非法权重/比例/CUDA 与输出维度错误。另用官方 MobileNetV3 FP32 TorchScript 权重在 PyTorch 2.7.0 / CPU 下执行合成梯度图的连续推理和机位重置，alpha 尺寸/模式及状态接口通过，结果见 [pretrained_smoke.json](changes/V1-C010/pretrained_smoke.json)。该输入不含真实人物，不是分割质量评估。未做 CUDA 推理、4K 显存测试、真实视频分割、训练或参数优化，也未重跑无关的 40 项算法检查。
- **来源与恢复：** API 依据 [RVM 官方推理说明](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md) 与 [v1.0.0 权重](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0)。[本次附件](changes/V1-C010/README.md) 保存修改前工具/文档快照、真实补丁、训练源码校验和验证摘要，编号不是 Git commit。移除 RVM 时按 C010 补丁处理类、方法分发、预热分支、专用测试和说明；保留 C009 抽帧/rembg 功能及训练模块，后续变更按意图合并并另记 C 编号。
- **说明同步：** 更新 README、[抽帧指南](video_extraction.md)、当前索引和第 8/9.1 节。
- **测试文件管理：** 沿用用户当前 `.gitignore` 对 `tests` 的忽略规则，新增检查仅保存在本地；完整新增内容同时保存在本次恢复补丁中。未修改用户的忽略偏好。

<a id="v1-c011"></a>

#### V1-C011：rembg/RVM 强制 GPU 推理（2026-11-02）

- **需求与意图：** 用户明确要求两种神经网络分割都使用 GPU，完全取消 CPU 推理模式；不改变抽帧范围、输出目录或训练模型。
- **接口与运行：** 统一新增 `--mask-device cuda|cuda:N`，默认 cuda，旧 `--rvm-device` 为别名；CPU/auto/MPS 设备选择不再接受。`require_cuda()` 检查 PyTorch CUDA 与设备索引，RVM 模型直接映射至 CUDA，输入和递归状态均驻留同一设备。原帧区间、RVM 预热、每机位状态重置、白底合成与清单保持；mask=false 和外部 mask 文件不调用神经模型。
- **rembg 严格策略：** 导入 torch 预加载 CUDA/cuDNN DLL，通过 rembg 的 session registry 直接构造 session，以便设置 `session.disable_cpu_ep_fallback=1`。仅请求 CUDA EP，禁用运行时 fallback，并核对实际 session 的 CUDA 优先级与禁用回退选项。ORT 仍可能将 CPU EP 列为已注册能力；禁用图回退配置保证不支持的节点不能转到 CPU，运行时也不能降级。缺少 GPU/provider/DLL 或图算子不兼容均报错。
- **依赖与环境：** 新增 `requirements-mask-gpu.txt`（历史文件，C013 已停用），复用公共约束，选定 rembg 2.0.69 和 CUDA 12.x GPU 包族 `onnxruntime-gpu>=1.21,<1.27`，避免新版默认 CUDA 13 包；两份核心 requirements 不变。当前用户 `.venv` 仍为 CPU ORT，文档给出先移除 onnxruntime、再安装 GPU profile 的命令；本任务未更换用户环境中的包。模型推理使用 GPU，视频解码、PNG IO 和合成仍沿用原图像流程。
- **实际验证：** 13 项抽帧回归、11 项 RVM 集成和 6 项 [GPU 策略检查](../../tests/test_mask_gpu_policy.py)，合计 30 项通过。RVM 集成在真实 CUDA 上使用小型 TorchScript 替身；另外官方 MobileNetV3 FP32 权重在 RTX 5080 / PyTorch 2.7.0+cu128 上完成合成图连续推理与机位重置，四状态均为 CUDA。rembg 使用临时 target 安装的 ORT GPU 1.26.0 和已缓存的官方 u2net_human_seg 权重，禁用 CPU 图回退后完成合成图真实 GPU 推理。结果见 [RVM GPU 检查](changes/V1-C011/gpu_smoke.json) 和 [rembg GPU 检查](changes/V1-C011/rembg_gpu_smoke.json)。可选依赖 Windows/Python 3.12 解析通过；无实际视频、训练、参数更新或 4K 质量/显存结论。
- **兼容与来源：** 原 DuoGS/DualRep_Dual 训练 Python、YAML、loss/梯度、checkpoint、归档和源码签名保持原样；旧 CPU 推理命令不再兼容。CPU 版本能力与检查事实继续保留在 C009/C010 历史中。ORT 配置依据 [官方 CUDA 说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 和官方 session 配置定义。rembg registry 用于传入自定义 SessionOptions，GPU profile 固定其已核对接口版本。
- **恢复与说明：** [附件](changes/V1-C011/README.md) 保存 C011 前的代码/说明、真实补丁、校验和实际检查结果；恢复 CPU 支持时按 C011 范围处理，不覆盖 C010 时序状态或后续逻辑，恢复另记 C 编号。更新 README、[抽帧指南](video_extraction.md) 及第 8/9.1 节；测试沿用用户现有 Git 忽略规则，本地保存。

<a id="v1-c012"></a>

#### V1-C012：GPU 优先并保留 CPU 选择与回退（2026-11-02）

- **需求与意图：** 按用户最新约定恢复 CPU 支持：默认优先 GPU，GPU 不可用或显式指定 CPU 时使用 CPU；rembg、RVM 和后续新增分割方法共用此原则。C011 的严格 GPU-only 要求作为历史保留，本条取代其运行规则。
- **共享接口：** [抽帧脚本](../../utils/extract_video_frames.py) 的 `MaskDevicePolicy` 管理 `--mask-device auto|cpu|cuda|cuda:N`，默认 auto，保留 `--rvm-device` 别名。显式 CPU 不探测 CUDA；无 CUDA、无对应推理 provider 或 GPU 设备执行失败时打印原因，切到 CPU 并重试当前帧一次，后续继续 CPU。非法输入、无效模型和越界 GPU 编号仍报错；CPU 重试失败正常终止。
- **后端适配：** rembg 保留 GPU session 内部禁用隐式 ORT 回退的设置，由公共策略显式重建 CPU session，避免实际设备与日志不一致。RVM 将模型与上一有效帧的四个循环状态迁移 CPU，重试同一帧而不重复推进状态；换机位仍重置。预热、帧区间、编号、白底合成与发布流程不变。清单记录 requested_device、最终 device 和 fallback_reason，rembg 同步实际 provider。
- **依赖及后续接入：** 保留 GPU profile（历史文件，C013 已停用），新增互斥的 CPU profile（历史文件，C013 已停用）。GPU ORT 自带 CPU provider，不安装两个同名模块的 ORT 发行包；核心 requirements 不变。新增 [utils/AGENTS.md](../../utils/AGENTS.md) 要求未来神经分割后端复用设备策略、处理时序状态迁移并记录回退。未更换用户环境。
- **实际验证：** 20 项设备/RVM 检查和 13 项抽帧回归共 33 项通过，包括实际 FFmpeg/OpenCV 合成视频、显式 CPU、CUDA/provider 不可用、运行中 GPU 失败重试、RVM 连续状态及普通输入错误不回退。另以官方 RVM FP32 和 rembg u2net_human_seg 权重分别完成 auto→cuda:0 与显式 cpu 的合成 RGB 推理；RTX 5080、PyTorch 2.7.0+cu128、临时隔离 ORT GPU 1.26.0，记录见 [device_smoke.json](changes/V1-C012/device_smoke.json)。不涉及实际视频、训练、优化器更新或质量/4K 显存评估。
- **范围与恢复：** 原 DuoGS/DualRep_Dual 训练 Python/YAML、核心依赖、checkpoint 与恢复签名保持不变；52 个保护文件逐一校验。修改前快照、补丁与检查日志见 [C012 附件](changes/V1-C012/README.md)。如要回到 C011，只按此条恢复设备策略及专用说明，保留后续变更并新增 C 编号；本地测试与附件继续遵循用户现有 Git 忽略规则。
- **文档同步：** 更新 README、抽帧指南、版本指针、索引及第 8/9.1 节；C009—C011 的历史需求和证据不改写。

<a id="v1-c013"></a>

#### V1-C013：统一模型路径与离线缓存发现（2026-11-02）

- **需求与意图：** 用户要求通过一个 `--mask-model` 文件参数配合 `--mask-method` 选择权重；省略路径时先查项目 checkpoints 及子目录，再查该模型常用缓存。原 `--rvm-checkpoint` 移除，两份已由用户删除的 mask requirements 不恢复。
- **解析规则：** `resolve_mask_model()` 优先使用显式文件；否则依次递归查项目 `checkpoints/<method>`、整个 `checkpoints`、rembg 的 U2NET_HOME/默认 .u2net、Torch Hub 标准 checkpoints。环境变量 TORCH_HOME/XDG_CACHE_HOME/XDG_DATA_HOME 参与标准路径计算；不扫描整个用户目录、不自动下载或搬移模型，也不读取其他进程中的 hub.set_dir 状态。每层按支持变体顺序选择，同名多份要求显式指定；缺失、错误格式或明确路径失效直接报错。
- **后端与记录：** rembg 根据标准文件名选对应架构 session，再用本地子类覆盖 download_models 直接返回所选路径，保留原归一化和输出处理，无全局环境变量或第三方文件修改。RVM 接收同一参数的 FP32 TorchScript。两者均打印绝对路径并记录 checkpoint/SHA-256；GPU 优先、CPU 回退、RVM 连续状态、帧区间、预热与发布流程不变。具体支持文件名和优先级见 [抽帧指南](video_extraction.md)。
- **依赖与范围：** README/指南改为直接安装命令并沿用公共依赖约束；历史 C011/C012 文件记录保留，明确已停用。根 checkpoints 加入 Git 忽略规则，utils/AGENTS 补充统一模型入口约定。原 DuoGS/DualRep_Dual 训练 Python/YAML 与两份核心 requirements 未改动，不涉及模型训练或 checkpoint 格式。
- **实际验证：** 27 项模型检索/设备/RVM 检查与 13 项抽帧回归，共 40 项通过，包括嵌套目录、搜索优先级、环境变量缓存、显式路径覆盖、重复/缺失/格式错误和旧参数移除；使用 FFmpeg/OpenCV 合成视频。官方 rembg 从实际 C 盘 .u2net 缓存发现、RVM 从明确文件加载，均完成 auto→CUDA 和显式 CPU 的合成 RGB 推理，验证本地 rembg 子类确实加载指定 ONNX。未运行真实数据、训练或参数更新。
- **恢复依据：** [C013 附件](changes/V1-C013/README.md) 保存修改前快照、真实补丁、保护文件哈希和验证日志。编号不是 Git commit；恢复 C012 接口时按此范围合并，不自动恢复用户主动删除的依赖文件，不覆盖后续修改。检查与附件继续遵循本地 Git 忽略规则。
- **文档同步：** 当前索引、README、抽帧指南、第 8/9.1 节及工具维护约定已同步。

<a id="v1-c014"></a>

#### V1-C014：转换结束时输出特征与匹配统计（2026-11-03）

- 用户希望查看最终匹配特征的最大、最小和平均数量，新增根目录 convert.py 的 `print_feature_statistics()`，在 Done 前调用。
- 统计读取 `distorted/database.db`。每图提取数来自 keypoints.rows，每图匹配特征数为 two_view_geometries 中通过几何验证的特征索引并集，同一特征跨多个图像对只计一次。两项按数据库内全部图片汇总，包括零特征或零匹配图片。图像对统计按数据库内全部 two_view_geometries 条目汇总，包括 rows=0，并打印有匹配的图像对数量和总条目数。
- 使用 SQLite 只读连接、逐图像对读取匹配数组和每图 bytearray 标记。数据库缺失、空表或不合法匹配数据会给出明确提示，统计失败记录 warning。统计指标对应数据库几何验证结果，三角化点观测数需从稀疏模型另行统计。
- 5 项针对正常结束入口的检查通过，覆盖跨机位特征去重、零匹配、空表、缺失数据库及损坏匹配数据。COLMAP 调用使用测试替身，另只读检查现有 calibration 数据库，结果见 [C014 附件](changes/V1-C014/README.md)。该数据库有 130 张图，每图去重验证匹配特征 min=0、max=4206、mean=3377.14。匹配数统计未执行重建计算。
- 本条仅增加转换统计及本地检查。用户开始本次任务前已将默认 camera 改为 SIMPLE_RADIAL、single_camera 改为 0，修改前快照包含这些设置，恢复本条时按统计功能范围合并。

<a id="v1-c015"></a>

#### V1-C015：标定与固定相机复用模式（2026-11-03）

- 用户需要使用每日标定初始化不同片段的首帧点云。convert.py 增加默认 `--mode calibration` 和 `--mode reuse --calibration_path ROOT`，前者沿用相机估计流程，后者从参考 `distorted/sparse/0` 读取原始成像内外参，为 `-s/input` 的新首帧生成几何。两种模式均可导出带零法线的 `sparse/0/points3d.ply`。
- 复用模式按注册机位名称匹配输入，检查尺寸，要求至少两个视角。新数据库逐图生成 camera_id/image_id，再按名称写入原标定内参，并以新 ID 写出已知位姿模型及空点云/观测。调用 exhaustive_matcher 与固定内参 point_triangulator，输出的旋转、平移和内参逐项与参考核验，保持同一世界坐标系。
- 新流程复用 scene/colmap_loader.py 的二进制/位姿/点云读取器，通过独立模块加载避免初始化训练包。转换器补充可解析畸变相机的文本相机读取，适配 SIMPLE_RADIAL 等标定输入。首帧重新去畸变并导出训练 PLY，支持 resize 和原有统计。
- 重建过程使用源目录中的独立临时工作区，子命令失败时清理，已有输出目录会被拒绝。发布阶段按 distorted、sparse、images 等目录依次移动，文件系统错误可能留下部分目录，处理方式见 [使用说明](video_extraction.md#标定与固定相机复用)。片段与标定使用独立、互不嵌套的目录。
- 12 项检查通过，覆盖旧统计、复用 CLI、原始畸变相机文本、新 ID/固定内参、输出位姿核验、PLY 属性、空点云、输入尺寸、已有结果和失败后重试。使用合成图片/模型与 COLMAP 命令替身，真实 COLMAP 版本兼容性与重建质量仍由用户验证。[源码快照与检查附件](changes/V1-C015/README.md)
- 此模式准备片段首帧，后续各帧按相同参数去畸变并组织为数字目录，再调用 DuoGS/DualRep_Dual 训练。恢复本条时按模式、PLY 和测试范围合并，另记新编号。

<a id="v1-c016"></a>

#### V1-C016：按输入索引排除机位（2026-11-03）

- 用户要求两种转换模式均能按原机位文件名顺序排除若干编号。新增 `--exclude-camera-indices`，别名 `--exclude-cameras`，接受多个整数。按 source/input 图片相对文件名进行不区分大小写的字典序排序，编号从 1 开始。筛选前建立完整列表，输入列表变化会影响索引。
- calibration 将保留列表传给 feature_extractor 的 image_list_path，并要求使用新工作目录，以防旧数据库继续参与匹配。reuse 在生成新数据库与已知位姿模型前按输入文件名筛选，仅使用剩余注册视角。0、负数、越界和不足两个机位的参数会报错。
- 终端打印排除项，camera_selection.json 保存 index/name/excluded，reuse 还记录实际 used。输入图片保留，排序索引在本次输入列表内定义。功能作用于 convert，视频抽帧阶段的 FPS 校验需在抽帧入口处理。[操作说明](video_extraction.md#按排序索引排除机位)
- 17 项逻辑检查通过，包括两种模式入口、排序和 1-based 对应、重复索引、越界/零值、剩余机位数、注册视角筛选、映射输出及旧数据库拒绝。COLMAP 调用为合成替身，未运行实际重建。[本次附件](changes/V1-C016/README.md)
- 恢复时按排除参数、辅助函数及两处模式分支合并，保留 C015 的固定标定流程，并登记新编号。

<a id="v1-c017"></a>

#### V1-C017：允许缺尾帧并按索引排除抽帧机位（2026-11-03）

- 用户要求抽帧阶段对不同帧数告警后继续，按丢尾帧理解并留待人工处理。此前报错实际还涉及 FPS 差异，因此帧数差异、FPS 差异、请求区间超过视频尾部和解码提前结束均改为 WARNING。输出保留完整请求帧目录及实际可读图片，缺少图片的机位尾部由清单记录。OpenCV 读取提前停止按尾部缺失解释，FFmpeg 子进程失败、无效视频和分割错误继续作为失败处理。
- 新增与 convert 同名的 `--exclude-camera-indices / --exclude-cameras`。基于当前层符合 extensions 的完整视频列表按文件名 casefold 字典序生成 1-based 编号，在元数据检查前排除。camera_mapping 保留完整原始索引和视频到图片文件名对应，videos 记录保留机位 camera_index 及实际保存区间。两个脚本分别针对其本次输入列表编号，列表缩小后通过文件名对照核验。
- 清单新增 warnings、synchronization_policy、extracted_image_count、all_requested_images_present、fps_reference_video 和各机位 missing_source_range。frame_mapping/frame_count 继续表示请求区间，fps 使用第一个保留机位的元数据。尾部缺失假设和跨机位同步由用户人工核验。[详细说明](video_extraction.md#视频差异告警与机位排除)
- 检查覆盖短视频、请求越尾、起始帧已超尾、排除先于检查、原始索引保留、无效索引、实际 FFmpeg/OpenCV 短视频比较及 RVM 预热时序。最终结果与补丁保存在 [C017 附件](changes/V1-C017/README.md)，实际数据和训练由用户执行。
- 恢复时按视频校验、解码早停、排除参数和清单字段合并，保留后续改动并另记新编号。

<a id="v1-c018"></a>

#### V1-C018：训练恢复与冻结轨迹交接重构（2026-11-09）

- **需求与关联：** 按方案第 10.5/10.6 节实施 D007/D008，继承 C002/C003 的完整恢复能力。训练中断恢复、阶段一归档、阶段二验证/读取分别命名，公共工具不再依赖另一阶段的模型。
- **代码与行为：** 新增 `training_resume/{base,dispatch,state_utils,joint_resume,skin_resume}.py` 和 `signature_compat.json`，两阶段继承 `TrainingResume`；新增 `joints/joint_archive.py`、`joint_trajectory.py`、`skins/joint_input.py`。入口、runner、wrapper、trainer、evaluate 及检查调用迁移。`resume_checkpoint` 与 `joints_archive/joint_trajectory` 分离；归档使用 `error/reuse_or_rebuild`。旧 resume/storage/sequence/checkpoint 模块保留显式兼容转发。未知已有归档内容拒绝覆盖；所属临时文件可随未提交归档重建。
- **算法与接口：** 原 DuoGS 文件保持原样；第一阶段训练副本仅更新运行源码留存列表。loss、梯度、优化器算法、帧/视角采样、恢复顺序及输出路径不变。CLI `--resume/--joints/-s/-m` 保留；dry-run 保留 `resume_format/joints` 并新增 `resume_stage/joints_archive`。完整续训与评估仅加载模型分开验证，RNG 仍在各阶段原生命周期位置恢复。
- **状态与兼容：** 现有 format/version、字段、轨迹分片及索引序列化不变。新旧 builder 的索引字节/分片 hash 完全一致。stage1 新签名覆盖迁移后的恢复模块、状态工具、wrapper、runner、IO 及兼容清单；旧签名仅接受本次保存的精确前版本，且当前源码必须匹配迁移清单，其他历史版本继续拒绝。数据、参数、PLY、PyTorch 和 CUDA RNG 布局校验保留。具体限制见第 9.13 节。
- **实际验证：** 现有 40 项基线中 39 项通过，1 项因 CUDA-only fused SSIM 接收 CPU 张量失败；该合成梯度检查改为显式调用原项目已有 CPU SSIM，生产 loss 不变。重构后新增 14 项检查，总计 **54 项 CPU 合成检查通过**，包含未知格式/版本、阶段矩阵、惰性导入、原子保存/归档、来源与签名拒绝、两阶段恢复和旧 API。额外对照真实修改前源码验证快照字段/张量、旧文件恢复与归档字节，9 个 stage1 状态辅助函数 AST 一致；12 个原项目来源文件 hash 不变。未启动真实训练、执行 optimizer.step 或 CUDA 渲染。
- **源码依据：** 修改前 HEAD 为 `828e00c99d1b886e49d58ba6db7f39431c0084f3`，工作区已含用户在 `DualRep_Dual/train.py` 的三处注释，均保留。原始字节快照、签名清单、用户初始 diff、迁移检查和最终补丁见 [C018 附件](changes/V1-C018/README.md)。附件按已有 gitignore 留在本地，不表示已提交。运行必需的 signature_compat.json 位于代码目录。
- **恢复范围：** 回退时按附件的实施前快照与最终增量联动处理入口、恢复子类、公共状态工具、归档/读取、调用者和策略依赖清单，保留用户初始修改；不得只恢复某一 shim 或修改签名字符串。后续源码已有变化时按功能合并，另记新编号，不覆盖用户训练数据、checkpoint 或归档。
- **文档同步：** 更新方案状态/目录、第 0/3/8/9 节入口和调用说明，新增第 9.13 节。公式与训练配置不变。
- **后续变更（2026-11-10）：** C019 按用户要求撤销本条的旧格式/旧源码签名接受路径，删除运行时 signature_compat.json；上述清单和验证仅描述 C018 当时状态，当前规则见 C019。

<a id="v1-c019"></a>

#### V1-C019：统一检查点命名，移除旧格式兼容（2026-11-10）

- **需求与关联：** 用户明确不希望保留旧名称或双模式，覆盖 C018 及 D007 的旧格式兼容决定。format 统一为 `DualRep_Dual-stage1-joints`、`DualRep_Dual-stage2-skins`，均采用项目、阶段、表示顺序。
- **行为与代码：** `training_resume/dispatch.py` 只识别新名称，两个阶段自动写入新常量；旧格式在公共读取、阶段模型加载、旧 API 转发入口及保存头部校验时均拒绝。`joint_resume.py` 直接比较当前源码签名，删除历史签名匹配函数及 `signature_compat.json`；训练副本的源码留存列表同步移除该 JSON。更新相关 fixture 与严格拒绝检查。
- **状态和影响：** 不提供别名、自动转换或已有文件改写。旧格式训练 checkpoint 无法直接用于当前恢复或评估；stage1 还要求当前源码摘要完全匹配。version=1、状态字段/张量布局、CLI、输出路径、冻结轨迹归档及其 hash 不变；loss、梯度、优化器和恢复顺序不变。旧 Python 函数转发不意味着接受旧磁盘名称。
- **验证：** **55 项 CPU 合成检查通过**，覆盖新命名保存/识别、旧命名在读取/写入/评估路径中的拒绝、当前签名恢复与不同签名拒绝，以及原阶段交接、数据/状态恢复和导出回归；未运行真实训练、optimizer.step 或 CUDA 渲染。语法、文档链接、补丁和源码差异检查见附件。
- **依据与恢复：** 基线为 `828e00c99d1b886e49d58ba6db7f39431c0084f3` 加任务开始时未提交的 C018 工作区。修改前 65 个源码/文档的原始字节快照、清单、最终增量及检查日志保存在 [C019 附件](changes/V1-C019/README.md)，沿用本地忽略规则；不覆盖 C018 附件。需要回退时按对应快照联动恢复格式常量、签名实现、被删除的 JSON、源码留存列表和检查，保留其他用户修改并另记新编号，不操作训练产物。
- **文档同步：** 更新方案第 10.5.5 节及当前命名/验收要求，实现第 9.13 节的当前签名边界和新增第 9.14 节；C018 历史条目保留，其旧格式接受能力已被本条撤销。

<a id="v1-c020"></a>

#### V1-C020：公共测试目录统一为 tests 并保留为本地脚本（2026-11-12）

- **需求与范围：** 用户确认公共检查目录属于测试脚本，要求改名为 `tests`，以后测试子目录统一命名，并进一步明确不需要把 DualRep_Dual 测试包用于发布提交。原目录的 9 个 Python 文件整体迁移到 `DualRep_Dual/tests/`，更新 fixture 导入、local_anchor 私有检查引用及策略 manifest。没有保留旧公共包别名。
- **命名与忽略：** 新增根目录 AGENTS.md 并补充 DualRep_Dual/AGENTS.md：测试目录统一使用 tests、测试文件使用 test_*.py、训练不依赖测试包。`.gitignore` 使用通用 `tests/` 目录规则并显式列出 `/DualRep_Dual/tests/`；不强制加入被忽略文件，不改动 Git 索引或创建提交。旧已跟踪路径显示为删除，新本地包被忽略。
- **行为与兼容：** 本地测试入口变为 `python -m DualRep_Dual.tests`。真实训练、评估、状态格式、loss、梯度、优化器、CLI 和输出目录不变。测试路径不在阶段一源码签名输入中；原有测试安全保护继续禁止真实训练入口、训练子进程与 optimizer.step。模块私有单文件检查保留所属关系，不改成训练依赖。
- **实际验证：** 新入口执行 **55 项 CPU 合成测试，全部通过**，没有增加重复测试或执行训练；核对 `.gitignore` 命中且新目录没有已跟踪文件、公共旧包引用已更新。语法、文档链接、生产模块不依赖测试包及签名相关源码/用户修改的字节核对见 [C020 附件](changes/V1-C020/README.md)。真实训练未执行。
- **源码依据与恢复：** 基线为 `828e00c99d1b886e49d58ba6db7f39431c0084f3` 加任务开始时的 C018/C019 与用户未提交修改。修改前 69 个文件的原始字节 ZIP、清单、移动路径和最终增量保存在本地附件；Notes、根/实验训练入口及 utils/loss_utils.py 的已有修改保留。回退时在工作区核验源目标后联动恢复目录、导入、manifest、忽略规则和约定，避免覆盖已存在目录，不操作训练数据或模型输出，并另记新编号。
- **文档同步：** 更新目录示意、当前测试入口和链接、模块 report 与本条记录。历史快照/补丁保持原样；当前文档中指向公共测试文件的链接转到新目录。

<a id="v1-c021"></a>

#### V1-C021：joints 训练接口与来源命名明确化（2026-11-12）

- **需求与关联：** 用户认为以 baseline 代指 joints 训练含义模糊，要求与 skins 阶段对应，并确认是否影响外部原版训练。继承 C003 的源码隔离、C018 的恢复分层和 C019 的严格状态校验。
- **命名与范围：** `joints/baseline_runner.py` 改为 `joints/trainer.py`，run_baseline 改为 train_joints，baseline_command 改为 build_joint_training_command，prepare_initial_ply 改为 prepare_joint_initial_ply；`baseline_train.py` 改为 training_loop.py，复制函数使用 train_joint_frame/prepare_joint_output_and_logger/report_joint_training；provenance 文件改为 training_provenance.json，并新增来源名到本地名的映射。wrapper、恢复签名、调用者和本地测试全部同步，旧训练文件/函数不设置别名。
- **配置与元数据：** joints.baseline_args 改为 joints.extra_args，预览字段改为 joint_training_command，checkpoint 参数字段为 joint_args，manifest 使用 joint_rng_seed，归档 metadata 使用 joint_training。COLMAP 工具改为 load_colmap_parser。baseline_xyz 等几何参考量保持原义。
- **算法与外部边界：** 对外为 DualRep_Dual.joints.trainer.train_joints 与 DualRep_Dual.skins.trainer.train_skins，Python 完整模块路径不同，不覆盖根 train.py 或其训练函数。原 DuoGS 文件和用户 utils/loss_utils.py、Notes 修改保留，训练循环的表达式、loss/梯度、优化器、采样顺序与恢复时机不变，原 CLI 及输出路径不变。
- **兼容限制：** 本次改变受签名源码及签名输入路径，之前 stage1 checkpoint 按 C019 的严格校验拒绝。旧 YAML/保存配置使用 joints.baseline_args 时应更新为 joints.extra_args；旧 skins checkpoint 的内嵌配置若包含旧键也不能直接读取。训练 checkpoint 的 format/version、模型张量布局与冻结归档 schema 不变；新的参数/manifest/归档元数据字段采用新名称，已有训练产物不改写、不自动迁移。
- **验证：** **56 项 CPU 合成测试通过**，新增 extra_args 配置契约检查；同时覆盖新接口命令/恢复调度、子进程替身及失败路径、禁止真实训练保护和复制函数名称还原后的原版 AST 等价性。额外与本次快照核对 3 个复制函数的完整 AST、用户文件字节和生产引用，见附件。未启动真实训练、运行 optimizer.step 或 CUDA 渲染。
- **源码依据与恢复：** 基线为 `828e00c99d1b886e49d58ba6db7f39431c0084f3` 加任务开始时的未提交工作区，修改前 70 个文件原始字节、三个已核验移动路径和最终增量见 [C021 附件](changes/V1-C021/README.md)。回退需联动三个文件路径、函数和配置/元数据名、wrapper、恢复签名及测试/文档，不覆盖用户后续修改，不操作模型、数据或归档；恢复另记代码编号。
- **文档同步：** 更新当前目录和调用链、配置/预览/状态说明，新增方案第 10.7 节与 report 第 9.16 节；历史条目保留原命名，指向当前源文件的链接目标随移动更新。命名约定同步写入 DualRep_Dual/AGENTS.md。

<a id="v1-c022"></a>

#### V1-C022：joints 训练状态使用显式函数参数（2026-11-13）

- **需求与关联：** 用户要求直接调整 DualRep_Dual 内复制的训练函数，将 main 的 global 表示改为函数参数；沿用 C003 的源码隔离、C019 的严格签名及 C021 的阶段命名。
- **前后变化：** training_loop.py 删除模块级 joint_checkpoint 默认值及 main 的 global 声明。joint_graph、warpDQB、joint_checkpoint 保持原初始化顺序，成为 main 局部变量，通过关键字参数传给 train_joint_frame；graph/warp 必填，checkpoint 默认 None。同一次序列共用同一组实例，多次 main 调用不在模块中遗留它们。
- **行为边界：** 逐帧函数体、loss、梯度、采样、优化器和 checkpoint hook 顺序不变；子进程、runpy 工厂注入、safe_state、CLI、配置和输出路径保持现状。原版根 train.py 及用户已有修改不动。training_provenance.json 的 local_changes 补充参数适配说明，原来源 revision/blob/hash 保留。
- **状态兼容：** 没有 checkpoint schema、format/version 或张量布局变化，但 training_loop.py/provenance 属于 stage1 的签名输入，因此修改前保存的 stage1 checkpoint 按严格校验拒绝；不增加签名例外，不自动改写模型或已有归档。
- **验证：** **57 项 CPU 合成测试通过**；新增 main 的替身调度检查，验证恢复先于逐帧调用、跳帧、跨帧实例共享、多次调用隔离及无控制器路径。静态检查约束关键字参数和移除 global，复制函数还原参数/本地名称并去除已有恢复适配后与原版 AST 一致。没有真实训练、optimizer.step 或 CUDA 渲染。
- **源码依据与恢复：** 基线为 `828e00c99d1b886e49d58ba6db7f39431c0084f3` 加修改前未提交工作区；原始字节快照、真实补丁和核对清单见 [C022 附件](changes/V1-C022/README.md)。回退需联动函数签名、main 调用和初始化作用域、来源说明及测试；保留后续修改，恢复另记新编号。
- **文档同步：** 方案第 10.8 节、report 第 9.17 节和当前记录同步更新，历史条目及附件保留。

<a id="v1-c023"></a>

#### V1-C023：skins 七步初始化阅读注释（2026-11-16）

- **需求与范围：** 用户要求对照七步解释，在 initialize_skins 对应位置添加注释。仅修改 [skins/initialization.py](../../DualRep_Dual/skins/initialization.py) 内的英文注释，不改函数签名、表达式、语句顺序或已有用户逻辑。
- **内容：** 编号说明播种帧选择、全局预算分配、owner 分配、局部间距、球内均匀采样、属性初始化、身份/参考帧/时间中心记录与种子合并；补充独立 CPU RNG、缺少 SH 通道补零、体积均匀采样及预算不是逐帧预算等阅读要点。
- **行为与兼容：** loss/梯度、随机采样顺序、参数值、配置、模型和归档格式均不变；不新增训练或状态兼容分支。该文件不属于 stage1 的 20 个签名输入，全部签名输入字节保持原样。
- **验证与依据：** 对照修改前原始字节执行 AST、可执行 token 及编译检查；不运行训练迭代或参数优化，不重跑合成训练套件。修改前快照、签名摘要及最终补丁/核对清单位于 [changes/V1-C023](changes/V1-C023/README.md)，基线为任务开始时 Git HEAD 加未提交工作区，不以当前 HEAD 冒充完整历史版本。
- **恢复范围：** 仅按本次补丁调整初始化注释及相关文档记录，保留后续逻辑；恢复另记新编号。第 9.5 节同步提供编号注释的阅读入口。

<a id="v1-c024"></a>

#### V1-C024：Review 基准脚本迁入 DualRep_Dual/tests（2026-11-19）

- **需求与意图：** 用户要求本次 review 产生的测试/测量脚本统一放到 `DualRep_Dual/tests/`，不要在 `plans/` 下留一次性脚本。
- **前后变化：** `plans/DualRep_Dual/review_v1_bench.py` 迁到 [DualRep_Dual/tests/bench_mapping.py](../../DualRep_Dual/tests/bench_mapping.py)；`ROOT` 仍为 `parents[2]`，支持 `python -m DualRep_Dual.tests.bench_mapping` 与按文件路径两种运行方式；不命名 `test_*.py`，避免被 `unittest discover` 收进常规套件。
- **范围排除（同一任务内回滚）：** 迁移过程中曾把 `skins/positions/local_anchor/checks.py` 并入 `tests/test_local_anchor.py`。用户确认该文件是「策略私有检查」的有意设计（策略 manifest 的 `owned_paths` 亦如此定义），不属于本次统一范围；已按原内容放回原处，`tests/test_local_anchor.py` 恢复为 2 行转发。
- **行为与兼容：** 训练、配置、checkpoint/归档 schema、阶段一签名输入均未改动；`bench_mapping.py` 不在 `SIGNATURE_INPUTS` 内，旧 stage1/stage2 检查点继续有效。
- **验证：** `python -m DualRep_Dual.tests` 仍为 **57 项通过**，其中 `LocalAnchorChecks` 的 5 项经转发壳收集，数量与迁移前一致；`python -m DualRep_Dual.tests.bench_mapping` 在新位置运行成功（mapping 冷构建 1.71–1.76 s、随机帧 1.42 s/步、120k 检查点 113.5 MB、50 帧归档校验折算 ≈0.13 s）。未运行真实训练、optimizer.step 或 CUDA 渲染。
- **文档同步：** [review_v1.md](review_v1.md) 的 §8.3、§12 链接指向新路径；I-13 由「建议迁移」改为「按设计保留」的确认项。

<a id="v1-c025"></a>

#### V1-C025：实验命名统一为 DualRep_Dual（2026-11-20）

- **需求与范围：** 为后续实验区分名称，统一包、导入、子进程入口、源码路径、测试、说明及根配置引用；移动源码目录、plans 同名目录及 output 同名目录。不提供旧包别名，原版 DuoGS 算法与用户其他修改保留。
- **磁盘状态：** 冻结归档格式为 `DualRep_Dual-joints`，训练格式为 `DualRep_Dual-stage1-joints` / `DualRep_Dual-stage2-skins`，version 保持 1。已有输出的字符串引用及 32 个检查点显式迁移；归档索引改名后的 hash 同步到对应 skins 检查点。stage1 旧签名与迁移前源码完全匹配时，才重绑定改名后的签名，不修改运行时严格校验。
- **数值与边界：** 所有模型张量、优化器和 RNG 状态核对一致；51 个 PLY 与 50 个冻结帧分片原始字节不变。原 stage1 检查点中两个 NumPy float64 标量无损转为 Python float，以便标准 weights_only 读取，数值不变。历史 ZIP、补丁、原文件备份保留原字节及原名称作为证据；现行历史正文中的实验名及链接统一更新，不代表改写当时的真实源码。
- **验证：** 57 项 CPU 合成测试通过；真实归档完整性检查、最终 step=30000 skins 模型 CPU 重建及配置/来源校验、stage1 标准受限读取和新源码签名匹配检查通过。仅改名后的 AST 与原源码按名称替换后的 AST 一致。未运行真实训练、optimizer.step 或 CUDA 渲染。
- **依据与恢复：** [迁移附件](changes/V1-C025/README.md) 保存真实基线、修改前文本、原始检查点、逐项摘要、迁移脚本和验证结果。恢复需联动源码、计划、输出、格式和归档/源码摘要，核对当前文件后按范围处理，避免覆盖后续实验；不以新签名强行接受其他旧状态，恢复另记新编号。

<a id="v1-c026"></a>

#### V1-C026：按需记录训练显存（2026-11-26）

- **行为。** 旧版 Skins 始终重置并在训练日志中读取 PyTorch CUDA 峰值。现在 `DualRep_Dual.train --record-vram` 显式传给 `train_skins`，从本次 Skins 优化循环开始收集并写入既有两个峰值字段。默认关闭。`-RecordVram` 单独控制 V1 PowerShell 的整卡采样，ftgspp 一键命令块用 `$recordVram` 选择同一个采样器。
- **兼容。** CUDA 采集开关是进程参数，loss、梯度、优化器、YAML、归档和 checkpoint 格式及恢复校验保持原样。既有日志保留，关闭时新日志行省略显存字段。
- **验证。** 核对 CLI 和 PowerShell 的默认及显式开启分支。用短时空载命令验证实际整卡采样、基线和退出码传递，用合成文件验证动态序列打包。未运行真实训练、CUDA 光栅化或 Viewer。
- **依据与恢复。** `train.py`、`skins/trainer.py` 的改动基线为 `a7c3b92`。若恢复原有日志行为，只需在这两个文件恢复默认启用的峰值采集范围。整卡采样器和 Viewer 打包器是独立辅助工具。[V1 实验命令](actor4_bass_h0_h1_v1.md#optional-vram)

### 文档与维护约定变更

<a id="v1-d001"></a>

#### V1-D001：增加实现 report（历史补录）

为 review 新模块补充职责、接口、调用链、数据流、设计理由、验证范围和已知边界，形成第 9 节。只改文档；后续 C002/C003 的恢复和隔离细节又同步补入该节。恢复旧说明时以目标代码批次为准，避免将 report 的历史措辞当作当前行为。

<a id="v1-d002"></a>

#### V1-D002：说明 A0/A/B/C 编号（历史补录）

在方案编号说明中明确空间学习策略的差异、owner/邻居关系、配置入口与实现状态。只改文档，A/A0 是已有配置，B/C 是后续候选，未据此新增可运行算法。

<a id="v1-d003"></a>

#### V1-D003：补充参数注释及来源（历史补录）

第 2 节加入 budget、keyframe_stride、邻居模式、参考图/候选池、播种及修正半径、学习率/损失权重说明，以及与本地 ftgspp 配置的对照。只改文档，配置值和运行代码不变。完成 Markdown 格式及链接检查。

<a id="v1-d004"></a>

#### V1-D004：增加完整流程、计算公式和代码入口（2026-10-28）

按用户对整套实验流程的 review，在开头新增第 0 节，记录阶段一 warp 外推、原 loss/梯度边界、预算/spacing/球形采样、候选与 A/A0 映射、空间修正、时间 opacity、二阶段 loss、跨帧身份和代码对应。保留原有后续 idea 段落。只改文档，检查代码链接与 Markdown 格式；没有新增训练验证。

<a id="v1-d005"></a>

#### V1-D005：将 0.1 改写为完整方案（2026-10-28）

用户要求文档能脱离会话独立阅读，因此把 0.1 从针对讨论的“校正”改为“总体方案与模块职责”，直接完整陈述输入、两阶段职责、交接、播种、映射、学习与工程约定。只改文档，格式检查通过；运行代码仍对应 C003。

<a id="v1-d006"></a>

#### V1-D006：建立可检索的变更历史与同步维护规则（2026-10-28）

按用户要求，在大标题与第 0 节之间建立本记录，为已知代码批次和文档变更分配稳定编号，补充需求意图、文件/函数、验证证据、依赖及恢复边界。新增 [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md)，约定后续修改 v1 代码时在同一任务中同步此文档。此次只修改文档与开发约定，不修改训练运行代码；验证范围为 Markdown、链接、编号及章节完整性。

<a id="v1-d007"></a>

#### V1-D007：训练恢复基础设施与阶段子类设计（2026-11-09）

- **需求与意图：** 用户认可通用恢复基础设施与阶段专用实现分离，要求补充基类/子类职责，并消除 `checkpoints` 代码目录与训练产物、`joints/skins` 文件名与模型定义的歧义。方案写入 [plan_train_v1.md 第 10.5 节](plan_train_v1.md#training-resume-design)。
- **方案内容：** 提议 `training_resume/`、`TrainingResume`、`JointTrainingResume`、`SkinTrainingResume`，独立阶段分发与状态工具；以 `resume_stage` 分离运行阶段和已有磁盘格式；保留阶段生命周期、RNG 时机、评估仅加载模型及来源校验边界。列明旧格式、阶段一源码签名迁移、实施步骤和后续 CPU 合成验收要求。
- **范围与状态：** 本次只更新方案及此索引，未创建恢复代码目录，未修改运行代码、CLI、loss/梯度、checkpoint、归档或签名。第 0—9 节仍描述当前实现；新命名为设计提议，不表示已经可用。保留实施前用户在 `DualRep_Dual/train.py` 中的修改。
- **验证与恢复：** 检查本次文档的章节、链接、编号、差异和空白；未运行训练或代码重构验收。此次未另存源码快照，恢复方案说明可按第 10.5 节和索引增量处理，不回退当前运行代码；后续代码实施另记 C 编号。

<a id="v1-d008"></a>

#### V1-D008：训练恢复与阶段结果交接的语义区分（2026-11-09）

- **需求与意图：** 用户进一步要求区分训练中断恢复、正常完整训练中 skins 使用 joints 结果，并细分阶段一归档、阶段二验证和读取，避免各处共用 resume 造成歧义。方案写入 [plan_train_v1.md 第 10.6 节](plan_train_v1.md#stage-handoff-design)，补充并细化 D007。
- **方案内容：** resume 仅表示训练恢复；提议 `build_joint_archive`、`existing_archive_policy`、`FrozenJointTrajectory.verify_integrity()`、`validate_joint_input()`、`load_joint_trajectory()`，区分路径 `joints_archive`、读取对象 `joint_trajectory` 和恢复来源 `resume_checkpoint`。归档策略分为 `error/reuse_or_rebuild`，准确说明当前未提交归档会重新构建分片。分开归档完整性、阶段二输入适用性与恢复 checkpoint 来源一致性检查，补充正常两阶段、外部轨迹新实验和两阶段恢复的调用流程。
- **范围与兼容：** 仅更新方案、目录说明、决策条目及此索引；命名和模块迁移尚未实施。保留磁盘格式/路径、索引字节与来源 hash、原 CLI 及 D007 的源码签名约束；运行代码、loss/梯度、用户在 `DualRep_Dual/train.py` 中的修改均未改动。
- **验证与恢复：** 检查文档章节、锚点、链接、编号、空白与变更范围；未执行新接口验收或真实训练。此次未另存源码快照；可按方案第 10.6 节及相关交叉引用有范围调整说明，保留 D007 的恢复基础设施方向，不回退运行代码。

<a id="v1-d009"></a>

#### V1-D009：独立 DualRep_Dual 使用说明（2026-11-16）

- **需求与范围：** 用户要求补充 DualRep_Dual 实验训练命令、与 DuoGS 一致的输入布局以及实验输出格式。新增 [DualRep_Dual/README.md](../../DualRep_Dual/README.md)，复用根 README 的环境入口，根 README 和原训练说明保持原样。
- **内容：** 覆盖 COLMAP/transforms、初始化及时间约定、YAML、dry-run/all/stage1/stage2/prepare、已有归档新实验、两阶段训练恢复、PLY/冻结归档/完整状态的区别、目录保护边界和评估导出。
- **行为与兼容：** 仅新增使用文档并更新本索引；无运行代码、配置、loss/梯度、数据/模型、归档 schema 或签名输入变化。原有 C022 状态与兼容约束保留。
- **依据与恢复：** 内容以当前 CLI、配置、数据读取、归档、训练器及评估导出实现为依据；不把文档当作新的训练验证结果。本次未另存源码快照；调整时仅修改新 README 与 D009 索引，保留历史和运行代码。
- **验证：** README 的 8 条训练示例以 dry-run 实际执行，3 条评估示例仅执行参数解析；2 条恢复示例使用临时合成检查点头部，只验证阶段分发。示例 YAML 经实际配置加载校验，10 个相对链接及 Markdown 围栏检查通过。未执行真实训练、优化器更新、完整检查点恢复、评估或渲染；本次文档改动不重跑训练合成测试套件。

### 后续每次修改的记录规则

1. 修改 v1 代码前，先读本索引和涉及的 C 条目，确认相关用户意图、当前约束和模块依赖；不要只根据最新一条对话推断整个功能历史。
2. 完成一次 v1 代码、配置或测试变更时（含修复、重构和代码注释修改），在同一任务中追加下一个 `V1-Cxxx` 条目，写明日期、需求/意图、变更前后的行为、相对路径/函数、配置或 CLI、loss/梯度影响、checkpoint/归档/缓存兼容性、依赖/移除范围、实际验证结果及恢复目标。行为未改变时明确注明。同时更新当前版本指针和正文中受影响的说明、公式、示例与 report。
3. 保留原条目及其原有意图；后续修复或替代以新编号关联旧编号。历史事实确需订正时，在原条目追加有日期的订正说明并注明依据。独立文档变更使用 D 编号，不把纯说明修改标为新算法。
4. 记录可核对的源码依据：若有对应 Git commit，写入真实 revision；若另存了 patch/源码快照，记录其实际路径与适用基线。没有留存就明确标注，不把编号或文件 hash 当作可恢复的源码副本，也不以训练 checkpoint 替代源码备份。
5. 后续请求恢复时，可直接引用“目标编号 + 功能/意图 + 要保留的后续功能”，例如“基于 V1-C003，替换 V1-C001 的 skins 邻居策略，保留现有阶段一恢复和 -s/-m”。恢复应按依赖做有范围的修改，并另记新的 C 条目，避免整目录覆盖掉无关后续功能。
6. 每条验证记录区分实际运行的逻辑检查、静态检查、mock 和未执行的训练/质量实验；不沿用旧测试数量冒充本次结果。真实训练实验继续由用户手动完成。

新增代码条目可使用以下模板：

```text
V1-Cxxx：变更标题（日期）
关联：继承/替换/修复 V1-Cxxx；当前算法配置 A/A0/其他
需求与意图：为什么改；哪些现有能力需要保留
行为变化：修改前 -> 修改后；涉及空间/时间/外观/数量/监督的内容
代码范围：文件、函数、配置、CLI、公共与私有依赖
状态兼容：checkpoint、轨迹归档、来源签名、optimizer、缓存
验证：本次实际执行的检查及结果；未覆盖内容
源码依据：真实 commit，或 patch/快照路径与适用基线；未留存则注明
恢复说明：可恢复的目标行为、需要联动的模块及后续能力保留范围
文档同步：已更新的正文、公式、示例与 report 章节
```

## 0. 完整训练流程、计算细节与代码导读

本节按当前代码梳理两阶段实验，先说明与 DuoGS/ftgspp 的关系，再给出初始化、映射、求值和训练步骤。后文第 2 节提供配置说明，第 9 节提供模块级 report。这里描述的是已实现行为；B/C、relocation、拓扑变化等后续设想不属于当前训练流程。

### 0.1 总体方案与模块职责

DualRep_Dual 使用 joints 与 skins 两层 GS 表示，按“先完成整段 joints 轨迹，再冻结轨迹训练共享时域 skins”的顺序执行。joints 负责提供跨帧几何和形变轨迹，skins 在这些轨迹驱动的局部空间内学习外观、时间可见性和有界细节修正。实现以 DuoGS 的 joints 训练为 baseline，结合 ftgspp 的多时刻初始化及 time-conditioned GS 表示，在 `DualRep_Dual/` 内组织训练、恢复与评估模块。

| 环节 | 方案内容 |
| --- | --- |
| 输入与帧范围 | 输入为已准备的相机标定、逐帧图像和首帧点云；真实点云优先，缺失时可启用备用随机初始化。处理帧由 `range(frame_st, frame_ed, frame_step)` 确定，时间使用秒单位。 |
| 阶段一：整段 joints 训练 | 在 DualRep_Dual 内复制并复用 DuoGS 的 joints 训练逻辑，按处理帧顺序完成整段序列。首帧优化 GS 属性并执行原增密、裁剪与数量控制；后续固定数量、行身份、SH、scale 和 opacity，优化位置与旋转。图像监督、图正则及其开关沿用原实现。 |
| 阶段一帧间传递与恢复 | `Warpper.xyz_velocity` 保存相邻处理帧的位置增量，用于下一处理帧的位置外推；帧末更新参考状态。DualRep_Dual 内的 checkpoint 控制器记录模型、optimizer、随机状态、图、warp 上下文和训练游标，以支持帧内及帧间恢复。 |
| 两阶段交接 | 整段 joints 完成后，校验每帧数量、行身份、SH 布局和冻结属性，写入 CPU 分帧归档。阶段二将归档作为只读轨迹，按需加载各帧的位置与旋转。 |
| 阶段二：共享时域 skins | 参考 ftgspp 的多时刻播种、全局数量预算、时间中心、duration、gate 和随机帧监督，将各播种时刻生成的 skins 合并为一套整段序列共享的模型。skins 的空间位置由 joints 轨迹与局部映射持续驱动。 |
| 播种与 owner | 按 `keyframe_stride` 选择处理帧并补上实际末尾帧，将 `budget` 分配到这些时刻。按随机排列抽取 owner，以其在播种帧的位置为球心，在半径 `seed_radius * spacing` 的球内均匀采样中心，并继承相关 GS 属性。每个 skin 保存稳定 owner 和播种参考帧，一个 joint 可对应多个 skins。 |
| 参考图与候选池 | 使用序列首个处理帧的 joints 构建 KNN 参考图；从 owner 沿图扩展 `candidate_hops` 跳，按首帧到 owner 的距离排序并截取到 `candidate_limit`，构成固定局部候选池。播种尺度 `spacing` 使用参考图直接邻居在播种帧中的距离估计。 |
| A/A0 局部映射 | A 在候选池内按目标帧距离与运动一致性重新选择最多 `k` 个贡献 joints；A0 固定播种参考帧选出的贡献 joint 身份。两者都保留 owner，并逐帧计算有效性、归一化权重及参考帧到目标帧的相对变换，形成 skin 的基础位置与旋转。映射按几何规则在 no-grad 下计算。 |
| 空间细节学习 | `LocalAnchor` 为每个 skin 设置跨时间共享的位置、旋转和尺度修正参数。位置修正半径由 `offset_radius * spacing` 控制，旋转和尺度也采用有界参数化。基础运动由冻结 joints 提供，optimizer 更新局部修正参数。|
| 时间与外观学习 | `TemporalAppearance` 学习共享 SH、基础 opacity、时间中心、duration 和 gate，求得目标时刻的有效 opacity；再与空间状态组合为 `GaussianView`，调用原 renderer 渲染 skins。 |
| 二阶段监督与优化 | 每步随机选取一个处理帧和一个训练视角，采用 L1、SSIM、可选 LPIPS，以及 opacity、scale、gate 正则；增加 local、shape、temporal 项约束空间修正的幅度、形状和局部时序一致性。warmup 后联合优化 skins 的空间、外观和时间参数，joints 始终冻结。 |
| 数量与跨帧身份 | skins 初始化总数为 `budget`，当前训练保持数量并关闭 relocation。joints 通过持久行身份和帧间继承建立对应；skins 通过共享参数、固定 owner 和播种参考帧维护身份。A 的邻居切换和时间可见性变化均沿用同一 skin 身份。实际物理跟踪精度由后续实验评估。 |
| 工程与验证 | 原 DuoGS 源码保持原样，训练调度及新增逻辑位于 `DualRep_Dual/`。采用 CPU 分帧 joints、有限缓存和单帧单视角按需读取，优先控制显存；代码验证覆盖逻辑与状态正确性，真实训练和质量评估由用户手动完成。 |

### 0.2 入口与两阶段数据流

```text
已有相机标定、图像和首帧点云
  -> DualRep_Dual.train：解析配置、-s/-m、阶段及恢复参数
  -> baseline_runner：检查数据、准备真实/转换/备用 PLY
  -> joints.stage1：向本地 baseline_train 注入完整 checkpoint 控制器
  -> baseline_train：依次训练全部处理帧的 joints，保存每帧 PLY
  -> build_joint_archive：校验 joint 身份与冻结属性，写 CPU 分帧归档
  -> load_joint_trajectory / validate_joint_input：加载并验证冻结轨迹
  -> FrozenJointTrajectory：按需读取冻结轨迹，构建二阶段参考图
  -> initialize_skins：选播种帧、分预算、选 owner、生成共享 skins
  -> LocalMapping：构建候选池，按目标帧计算 A/A0 映射
  -> LocalAnchor + TemporalAppearance：求值空间状态和时间 opacity
  -> GaussianView + 原 renderer：随机帧/视角渲染并优化 skins
  -> 保存 stage2 checkpoint；后续 evaluate 渲染、诊断或导出
```

帧列表严格为 `range(frame_st, frame_ed, frame_step)`，不含 `frame_ed`；时间为 `(frame_id-frame_st)/fps` 秒。“补末尾帧”只补实际处理列表的最后一项，不读取范围外的帧。相机标定和图像准备由用户预先完成，训练入口不会自动运行 COLMAP。

### 0.3 阶段一：保持 DuoGS joints 训练语义

**首个处理帧。** 从真实点云初始化 joints；缺少点云时可按配置使用备用随机点云。保留原 GS 外观、位置、旋转、尺度和 opacity 优化，并执行原有首帧增密、裁剪、opacity reset 和数量控制。`joint_gs_num` 是原数量控制的目标参数，其按行间隔抽样的实现不保证最终数量精确等于该值。首帧结束后才固定后续帧使用的 joint 集合和行身份。

**后续处理帧。** 读取上一处理帧的 joints，利用 `warpDQB.xyz_velocity` 做位置外推，再按当前帧图像优化。这里的 velocity 是相邻处理帧的位置增量，不是除以秒时间得到的物理速度；首帧结束时该增量为零。后续锁定 SH、scale、opacity 的梯度，允许位置和旋转更新，不进行增密或裁剪。帧末更新上一帧参考状态和位置增量，再进入下一处理帧。

| 阶段一 loss | 当前计算与开关 |
| --- | --- |
| 首帧图像项 | `(1-lambda_dssim)*L1 + lambda_dssim*(1-SSIM)`，沿用原训练函数。 |
| 后续帧图像项 | `L1`，不是把首帧 L1/SSIM 配比直接复制到所有帧。 |
| rigid/ARAP 类项 | 后续帧在原参考图上约束局部相对位移与旋转，默认 `graph_term=true`；具体计算及归约保持 `node_graph.compute_rigid_loss()` 原实现。 |
| scale/isotropic 项 | 沿用原 `scaling_term/isotropic_term` 开关，默认启用。后续帧尺度梯度锁定，因此不能将其理解为后续仍在优化尺度。 |
| 属性保持项 | 原 `regular_term` 默认关闭，开启时惩罚 opacity、scale 和 SH 相对上一帧的变化；代码中 `reg_pos` 命名不代表世界位置差损失。 |

因此阶段一没有新增 loss。图正则及其默认系数来自原 `LossParamsS1`，没有根据 ftgspp 改写。原 joints ARAP 图在首帧结束时调用 `graph_init(..., k=8)`；二阶段另建参考图，其邻居数量才由 `joints.graph_k` 控制，不能混为一张可共同配置的图。

归档会检查每帧数量、行 ID/SH 布局、有限值及冻结的 SH/scale/opacity；位置和旋转允许变化。读取采用 CPU 分片与容量受限缓存。阶段一完整恢复包含 GS、optimizer、随机状态、视角抽样栈、图和 warp 上下文及帧/迭代游标，细节见第 3 节和第 9.12 节。

### 0.4 阶段二初始化：关键帧、预算、owner 与球形采样

设处理帧列表为 `F`，播种帧列表由 `F[::keyframe_stride]` 加上尚未选中的 `F[-1]` 构成；设播种时刻数为 `M`，总预算为 `B`。第 `b` 个时刻的分配数量为：

```text
n_b = B // M + int(b < B % M)     # b 从 0 开始，sum(n_b) == B
```

预算必须至少覆盖每个播种时刻。每帧通过随机排列抽取 owner；若分配数量超过 joints 数，则拼接新的随机排列。因此每个 skin 恰有一个稳定 owner，一个 owner 可对应多个 skins；不是先生成 skin 后再寻找所属 joint。

**参考邻居和 spacing。** 用首个归档帧的位置构建 KNN 图 `G0`，邻居数由 `joints.graph_k` 控制。对在播种帧 `r`、owner 为 `a` 的 skin，保留 `G0[a]` 的邻居 ID，但使用这些 joints 在播种帧的位置计算局部间距：

```text
s_i = max(median_j ||p_j(r)-p_a(r)||, 1e-5),  j 属于 G0[a]
```

若没有参考图邻居，则用 owner 的线性尺度均值估计间距并设置下限。这里的距离两端都来自同一个播种帧，不是借助相邻时刻点云估计初速度；也不是每个播种帧重新做 KNN。它使用参考图的直接邻居，没有经过 `candidate_hops` 扩展。

**中心采样。** 对每次 owner 抽取，以 `p_a(r)` 为球心，生成随机方向 `u_i` 和均匀随机数 `U_i`：

```text
u_i = normalize(Normal(0, I))
R_i = seed_radius * s_i
x_i^0 = p_a(r) + u_i * U_i^(1/3) * R_i
```

该方式在球体体积内均匀采样；一次抽取生成一个 skin 中心，重复 owner 可生成不同中心。它不自动保证新中心位于真实物体表面。`seed_radius` 控制初始中心扰动，`offset_radius` 控制训练中的额外位置修正，两者独立。

**其他初始属性。** 每个 skin 继承 owner 的旋转、opacity logit 和可用 SH 系数，未覆盖的 SH 通道置零。各轴线性尺度为 `min(owner_scale, s_i) * scale_factor`。时间中心初始化为播种帧的秒时间，时间宽度由 `sigma_init` 初始化。合并全部播种帧，得到恰好 `B` 个共享 skins；不为每个训练帧另建一套参数。

`ref_frame=r` 是固定空间参考帧，`times` 是可学习的时间可见性中心。训练改变 `times` 不会改写 owner、ref_frame 或原始种子位置。

### 0.5 局部映射：候选池、A/A0 与 joints 驱动位置

**候选池。** 从 owner 出发，沿 `G0` 的近邻连接扩展 `candidate_hops` 跳并去重。按首帧中候选 joint 到 owner 的欧氏距离排序，强制保留 owner，再截取至 `candidate_limit`。参数名是单数 `candidate_limit`。一个 owner 的多个 skins 共用这个候选池。

此处首帧提供稳定参考结构，减少运动中临时接触引起的跨部位绑定；它不是物体表面的真实拓扑保证。首帧已有接触仍可能引入错误邻接，后续新出现的合理邻居若在池外也无法加入。当前 A 不是完整的动态拓扑方案。

**当前帧粗预测。** 记 joint `j` 在帧 `f` 的位置、旋转为 `p_j(f), R_j(f)`，skin 的初始中心、参考帧为 `x_i^0, r`。每个候选对 skin 的搬运预测为：

```text
D_j(f,r) = R_j(f) * R_j(r)^T
y_ij(f) = p_j(f) + D_j(f,r) * (x_i^0-p_j(r))
q_i(f) = y_ia(f)                         # owner 单独驱动的查询位置
d_ij(f) = ||p_j(f)-q_i(f)||
```

按 `d_ij <= support_radius*s_i` 和 `||y_ij-q_i|| <= max_blend_drift*s_i` 筛选有效贡献，owner 始终有效。随后 A/A0 的区别为：

| 内容 | A：`dynamic` | A0：`fixed` |
| --- | --- | --- |
| 最终邻居身份 | 在固定候选池中按当前帧有效性及 `d_ij(f)` 重选。 | 在固定候选池中按 `||p_j(r)-x_i^0||` 确定，后续帧不替换身份。 |
| 数量 | 最多 `skins.position.k` 个，包含 owner；无效/补齐项不产生额外贡献。 | 相同；当前帧失效的固定邻居贡献被屏蔽。 |
| 权重与相对变换 | 每个目标帧重新计算。 | 同样每个目标帧重新计算。 |

权重及基础中心为：

```text
w_ij(f) ∝ exp(-(d_ij(f)/(weight_radius*s_i))^2)
sum_j w_ij(f) = 1                       # 无效项权重为 0
b_i(f) = sum_j w_ij(f) * y_ij(f)
```

若混合中心偏离 owner 查询位置过远，则回退为 owner 单独驱动。上述过程在 CPU、no-grad 下执行，并按帧缓存；查询不依赖训练所得 skin offset，邻居、权重与基础运动均不属于 optimizer 参数。“动态”是随帧变化，不是随 optimizer step 学习连接。

**可学习修正。** 每个 skin 仅有一组跨时间共享的 `offset/rotation/scale` 参数，初始为零。令 `o_i` 为 offset 内部参数：

```text
rho_i = offset_radius * s_i
delta_i = rho_i/sqrt(3) * tanh(o_i)
T_i(f) = [sum_j w_ij(f)*D_j(f,r)] * R_a(r)
x_i(f) = b_i(f) + T_i(f)*delta_i
```

这等价于将参考中心 `x_i^0 + R_a(r)*delta_i` 经邻居相对刚性变换混合。额外位移相对同一映射的 `b_i(f)` 不超过 `rho_i`；该界不约束 joints 本身的运动，也不约束离散邻居切换引起的基础中心变化。

基础旋转由混合相对旋转投影到 SO(3) 后与种子旋转组合，再叠加有界旋转向量修正，默认最大 15 度。尺度为 `exp(base_log_scales + max_log_scale*tanh(scale))`；默认 `max_log_scale=ln(2)`，各轴相对初始尺度的倍率范围约为 `[0.5, 2]`。当前没有自由速度参数、独立逐帧残差表或形变网络。

### 0.6 时间参数、一次训练迭代与实际 loss

**时间可见性。** 每个 skin 保存可学习的 SH、基础 opacity、`times`、`durations` 和 `gates`。时域求值为：

```text
t_f = (f-frame_st)/fps
g_i = sigmoid(20*gates_i)
sigma_i = exp(durations_i)                         # max_duration=null
sigma_i = max_duration/6 * sigmoid(durations_i)     # max_duration 有限
alpha_i(f) = sigmoid(opacity_i) *
             [g_i + (1-g_i)*exp(-0.5*((t_f-times_i)/sigma_i)^2)]
```

代码为 sigma 设置下限，并在更新后限制 times/durations 的数值范围。gate 接近 1 表示跨时间持续可见，位置仍随 joints 运动。SH 系数本身跨时间共享；不同播种时刻 skins 的时空贡献叠加形成时变细节，没有额外 `SH(t)` 网络。

**一次迭代。** 从全部处理帧随机抽取 `f`，再随机抽取一个训练相机，按需读图；计算映射、空间修正和时间 opacity，仅将 skins 的 `GaussianView` 送入原 renderer，不把 joints 与 skins 拼接后共同渲染。需要局部时序项时额外求值相邻处理帧的空间状态。反向传播只更新 skins 的空间修正、SH、opacity 和时间参数，不更新 joints、相机及映射权重。

默认前 500 步冻结空间修正，之后联合优化；SH 使用阶数每 1000 步提高一级。空间学习率指数衰减，外观/时间学习率当前恒定。默认不会执行增密、裁剪或 relocation，`relocation=true` 在配置校验时明确拒绝。

| loss | 默认权重 | 实际对象 |
| --- | --- | --- |
| L1 / `1-SSIM` | `0.8` / `0.2` | 当前帧渲染图像与真实图像。 |
| LPIPS | `0` | 可选感知监督，默认不构建网络。 |
| opacity | `0.001` | `mean(sigmoid(opacity)*temporal_opacity(t).detach())`，只在该正则项内停止时间权重梯度。 |
| scale | `0.001` | 求值后的线性尺度均值，抑制过大 GS。 |
| gate | `0.001` | 启用可学习门控时为 `mean(1-g)`，倾向更持久的时间支持。 |
| local | `0.001` | `mean(||tanh(offset)/sqrt(3)||^2)`，惩罚归一化局部位置修正。 |
| shape | `0.001` | scale 内部参数经 tanh 后的平方均值，加 rotation 经 tanh/sqrt(3) 后的平方范数均值。 |
| temporal | `0.001` | 相邻处理帧中，owner 当前局部坐标下的学习位移修正的均方差。 |

总损失为这些已加权项之和，位置策略项只乘一次私有权重。temporal 比较的是修正而非完整世界轨迹：`local_residual(f)=R_a(f)^T*(x_i(f)-b_i(f))`，不除以时间间隔或 spacing，不能视为速度/加速度监督，也不能保证基础映射切换连续。没有新增深度、光流、轨迹真值或二阶段 joints ARAP loss。

### 0.7 与 ftgspp 的差异、跨帧身份与验证边界

下表的 ftgspp 指本地 `E:/3dgs-exp/FreeTimeGSPlusPlus` 中已核对的实现。对应入口为 `ftgspp/init/__init__.py`、`ftgspp/models/gaussians.py`、`ftgspp/train/train.py` 和 `ftgspp/train/relocation.py`。

| 环节 | 本地 ftgspp | 当前 DualRep_Dual |
| --- | --- | --- |
| 初始化输入 | 各关键帧 PLY 点云；点云重建是初始化 GS 之前的步骤。 | 训练好的各播种帧 joints，不调用 RoMa 等点云重建流程。 |
| 中心坐标 | `means=xyz[mask]`，有放回采样已有坐标，没有局部球形扰动。 | 按随机排列选 owner，在其局部球内生成新坐标。 |
| 初始化数量 | 总预算整除关键帧数，再限制到相关两帧点云数量以内；实际总量可能低于预算。 | 分配整除余数，必要时重复 owner，生成恰好 budget 个 skins。 |
| 初始时间中心 | 在关键帧时刻附近随机扰动。 | 直接等于播种时刻，随后可学习。 |
| 空间运动 | 从相邻关键帧估计初速度，再训练相应运动参数/场；不是固定 owner 的持续驱动。 | 冻结 joints 轨迹 + A/A0 局部映射 + 有界共享修正。 |
| 数量管理 | 主训练不做增加/删除数量的致密化和裁剪，定期 relocation 回收低基础 opacity 槽位。 | 保持初始化数量，关闭 relocation；也不做增密或裁剪。 |
| 优化和损失 | 时域表示与图像/opacity/scale/gate 等损失提供参考。 | 新增 local/shape/temporal 修正约束，学习率、权重、warmup、renderer 等也有差异，不是原训练器的完整复现。 |

ftgspp relocation 的 low-opacity 判断使用基础 opacity，不是某帧时间窗口外的低有效 opacity；它不减少总数，但会替换槽位对应的时空参数。若后续迁入 DualRep_Dual，必须同步重置 owner、参考帧、种子和相关 optimizer/缓存，不能直接只移动中心。

当前 joints 的跨帧身份来自首帧完成后的持久行顺序及帧间继承；skins 的身份来自一套共享参数和固定构造上下文。A 的邻居切换与时间 opacity 开关不更换 skin 身份。这是结构上的对应，不保证每个 GS 始终跟踪真实物体的同一表面点；固定总数也不是这种保证的充分条件。

显存策略为 CPU 分帧 joints、有限映射缓存、单帧单视角按需读图；skins 参数、梯度和 Adam 状态仍常驻训练设备。当前没有 optimizer offload 或分块 rasterization。完整 checkpoint 和逻辑检查见后文；**这里的源码核对与既有逻辑测试不等于真实训练验证，训练、渲染质量及几何轨迹实验由用户手动完成。**

### 0.8 步骤与代码对应

| 步骤 | 代码与主要入口 |
| --- | --- |
| 配置、-s/-m、阶段调度 | [DualRep_Dual/train.py](../../DualRep_Dual/train.py) 的 `main()`；[utils/config.py](../../DualRep_Dual/utils/config.py) 的配置数据类与 `load_config()`。 |
| 输入检查、初始点云、子进程 | [joints/trainer.py](../../DualRep_Dual/joints/trainer.py) 的 `prepare_joint_initial_ply()`、`build_joint_training_command()`、`train_joints()`。 |
| joints 逐帧训练与恢复注入 | [joints/stage1.py](../../DualRep_Dual/joints/stage1.py)、[joints/training_loop.py](../../DualRep_Dual/joints/training_loop.py) 的 `train_joint_frame()/main()`、[training_resume/joint_resume.py](../../DualRep_Dual/training_resume/joint_resume.py) 的 `JointTrainingResume`。 |
| 原 joints 图正则、外推与参数开关 | 只读复用 [utils/graph_utils.py](../../utils/graph_utils.py) 的 `node_graph`、[scene/__init__.py](../../scene/__init__.py) 的 stage=1 分支、[utils/warp_utils.py](../../utils/warp_utils.py) 的 `Warpper`、[arguments/__init__.py](../../arguments/__init__.py) 的 `LossParamsS1`。 |
| 冻结归档与二阶段参考图 | [joints/joint_archive.py](../../DualRep_Dual/joints/joint_archive.py) 的 `build_joint_archive()`、[joints/joint_trajectory.py](../../DualRep_Dual/joints/joint_trajectory.py) 的 `FrozenJointTrajectory.frame()/graph()`。 |
| 预算、owner、spacing、球形播种 | [skins/initialization.py](../../DualRep_Dual/skins/initialization.py) 的 `initialize_skins()`。 |
| 候选池、A/A0、逐帧权重和基础变换 | [skins/positions/local_anchor/mapping.py](../../DualRep_Dual/skins/positions/local_anchor/mapping.py) 的 `LocalMapping.__init__()/get()`。 |
| 有界空间参数及局部损失 | [local_anchor/model.py](../../DualRep_Dual/skins/positions/local_anchor/model.py) 的 `LocalAnchor.evaluate()/regularizers()/temporal_regularizers()`；[local_anchor/losses.py](../../DualRep_Dual/skins/positions/local_anchor/losses.py)。 |
| 时间 opacity、共享 SH、渲染视图 | [skins/temporal.py](../../DualRep_Dual/skins/temporal.py) 的 `TemporalAppearance/SkinSystem`；[skins/render_adapter.py](../../DualRep_Dual/skins/render_adapter.py) 的 `GaussianView`。 |
| 随机监督、优化器、总损失与保存 | [skins/trainer.py](../../DualRep_Dual/skins/trainer.py) 的 `build_system()/make_optimizers()/regularization_losses()/weighted_loss()/train_skins()`；[training_resume/skin_resume.py](../../DualRep_Dual/training_resume/skin_resume.py)。 |
| 逻辑检查和后续结果查看 | [tests/__main__.py](../../DualRep_Dual/tests/__main__.py)、[evaluate.py](../../DualRep_Dual/evaluate.py)，使用方式见第 4—8 节。 |

### 0.9 方案编号说明：A0、A、B、C

这些编号用于区分 **skins 初始化之后的空间位置学习方式**，不代表训练阶段。各方案都可以使用多时刻 joints 附近的种子，以及时间中心、duration 等时域参数；主要区别在于 skins 如何持续受到 joints 的运动与几何约束。

| 编号 | 方案含义 | owner 与邻居关系 | 空间学习自由度 | 当前状态 |
| --- | --- | --- | --- | --- |
| **A0：固定邻居对照** | 固定参考帧选出的邻居身份，逐帧更新有效性、权重和相对变换 | owner 固定；邻居身份固定，无效影响可被过滤 | joints 驱动，加有界局部位置、尺度和旋转修正 | 已实现，对应 `configs/fixed_neighbors.yaml` |
| **A：局部锚定主方案** | 在可信局部候选池中，逐帧重新选择邻居及权重 | owner 固定；参与驱动的局部邻居可随帧变化 | joints 驱动，加有界局部位置、尺度和旋转修正 | **当前 v1 主方案**，对应 `configs/local_anchor.yaml` |
| **B：动态软局部场** | 放宽永久 owner 绑定，通过当前附近 joints 构造软局部映射，允许更换参考局部 | owner 不必永久固定；重绑定需要保持空间连续性 | 比 A 更灵活，同时保留从附近 joints 推导位置的结构 | 后续候选，尚未实现 |
| **C：自由运动与软几何先验** | 用 joints 播种并提供初速度，再学习更接近 ftgspp 的自由位置/速度，以局部几何或运动一致性作为软约束 | 不要求固定 owner；joints 主要提供初始化与软先验 | 更接近 ftgspp 的运动自由度，不再具有 A 的局部位移硬上界保证 | 后续候选，尚未实现 |

这里的 **owner** 是 skin 的稳定所属 joint，用于确定参考局部坐标和异常回退；**邻居** 是当前参与混合驱动的 joints 集合。因此 A 中“owner 固定”与“邻居逐帧变化”可以同时成立。A0/A 共用 `local_anchor` 实现，通过 `skins.position.neighbor_mode=fixed/dynamic` 区分；B/C 尚无对应代码或可执行配置。

后文未特别注明时，模型公式、训练流程和实现 report 均以 **A** 为准。A0 用于隔离动态邻居带来的影响；B/C 的目标、取舍及迁移条件详见 `plan_train_v1.md` 第 8.6、8.7 节。

### 0.10 关于DualRep_Dual后续还可能尝试的idea

可以进一步对照两条baseline：原版DuoGS(DualGS)和FreetimeGSPlusPlus(ftgspp)的训练步骤和代码细节与当前已实现方案之间的差异尝试寻找idea。例如当前skins阶段在选择种子初始化时，对比ftgspp仍然有两个区别。一个是数量分配：ftgspp 使用整除，并限制采样数量不超过相关点云数量，因此实际初始化数量可能少于指定预算；DualRep_Dual 分配余数，按当前实现生成恰好 budget 个种子。另一个区别是时间中心：ftgspp 会在关键帧时刻附近随机扰动初始时间中心；当前 DualRep_Dual 直接用播种帧的时间初始化，之后允许学习。这些差异都可以通过对照源码实现进行分析，从而添加到未来实验测试中。

### 0.11 原版 3DGS 风格参考与适用约定

用户指定的参考目录是 `E:/3dgs-exp/gaussian-splatting`。本次只读核对 [原版 train.py](E:/3dgs-exp/gaussian-splatting/train.py)、[原版 GaussianModel](E:/3dgs-exp/gaussian-splatting/scene/gaussian_model.py) 和 [原版 loss_utils.py](E:/3dgs-exp/gaussian-splatting/utils/loss_utils.py)。以下是基于这些文件的观察与建议，不将个人偏好表述为 3DGS 的官方格式标准。

原训练函数直接按准备、随机相机、渲染、loss、反向传播、日志/保存、增密和 optimizer step 等步骤排列，用空行与 `# Render`、`# Loss`、`# Optimizer step` 等短英文注释划分。GaussianModel 使用类封装 GS 张量和训练状态，用属性提供渲染接口；loss 工具则以短小、直接的 PyTorch 表达式为主。其函数名多采用 snake_case，同时保留 `oneupSHdegree`、`FoVx`、`Ll1` 等项目习惯；空格和长行写法存在差异。

DualRep_Dual 采用“贴近 3DGS 的步骤组织，保留现有模块契约”的方式。以下参考原则已写入 AGENTS，代码通过撰写和 review 维护：

| 项目 | 参考原则与当前适用状态 |
| --- | --- |
| 注释与空行 | **已确认并实施：** 代码注释使用简短英文，函数内按语义步骤留空行；复杂位置补充形状、单位、坐标系或梯度边界，简单语句无需逐行注释。 |
| 缩进与流程 | 保持现有四空格缩进、显式张量计算和清楚的训练步骤；沿用当前模块边界和恢复接口。 |
| 新代码命名 | 新函数/变量优先使用 snake_case、类使用 CamelCase；数学量允许 `R/T/xyz/t` 等清楚的符号。既有 3DGS 接口名、配置键及 checkpoint 字段继续保持兼容，不批量重命名。 |
| 长调用与公式 | 参数、构造状态与返回值按语义换行，公式使用清楚的间距。新复杂计算可用少量有意义的中间量，帮助对应文档/论文；当前纯排版整理保留原运算顺序和表达式结构。 |
| 导入 | 新导入区分标准库、第三方、项目内模块；设备/可选依赖相关的惰性导入保留原位置。此次保留现有导入执行顺序。 |
| 行长 | **不设强制上限。** 根据语义、参数结构和阅读需要换行，不按 120 等固定字符数机械拆分。 |
| 自动格式化 | **当前不引入格式化工具。** 由代码撰写和 review 遵守约定，保留必要语法/逻辑检查；未添加 Black/Ruff 依赖或运行全目录自动格式化。 |

V1-C006 已按这些原则手动整理入口、配置、初始化、训练、映射、归档与评估中的密集代码块，未改变运行语义。原 DuoGS 及指定的原版 3DGS 目录保持原样；参与阶段一源码签名的三个 DualRep_Dual 文件沿用原有排版，保持既有 checkpoint 的签名边界。

## 1. 从项目根目录启动

自定义多视角视频可先用共享 [抽帧工具](../../utils/extract_video_frames.py) 生成数字时间目录，参数、mask 和帧映射见 [抽帧说明](video_extraction.md)。抽帧本身不准备相机或初始点云，不能直接替代完整训练数据准备；同步、去畸变、主点居中、标定与 PLY 仍需完成。清单中的 FPS 和输出帧范围应同步到本节训练配置。

安装环境可选择根 [README 的 uv 方案](../../README.md#setup-with-uv-alternative)：在项目根目录创建新的 `.venv`，通过 `uv pip install --python .venv --torch-backend cu128 -r requirements-uv.txt` 安装 Python 3.10 / PyTorch 2.7.0 / CUDA 12.8 依赖，再使用系统 CUDA 12.8 Toolkit 构建本仓库的三个 CUDA 扩展。已有旧环境时请改用新目录并统一替换全部命令。原 Conda 方案继续保留。下面命令中的 `python` 必须指向所选训练环境；未激活 uv 环境时，Windows 使用 `.\.venv\Scripts\python.exe`，Linux 使用 `.venv/bin/python`。

激活你原本能够运行 DuoGS 的 CUDA 环境，在 `E:/3dgs-exp/DuoGS` 执行模块入口。不要进入 `DualRep_Dual/` 后直接运行 `python train.py`，否则包导入和原项目相对路径可能不正确。

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/local_anchor.yaml -s E:/path/to/data -m output/dualrep_dual_v1 --dry-run
```

`--dry-run` 只打印配置和拟执行的 DualRep_Dual joints 训练命令，不读取训练数据、不建输出目录、不运行训练。确认配置后由用户手动运行：

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/local_anchor.yaml -s E:/path/to/data -m output/dualrep_dual_v1
```

默认 `--stage all`，执行顺序为：`DualRep_Dual.joints.stage1` 包装器执行本地 `joints/training_loop.py` 副本，按 DuoGS 的训练逻辑完成整段 joints；转换、校验并分片归档；初始化共享的时域 skins；进入新二阶段训练。模块使用当前 Python 解释器，因此应在已有的 DuoGS 环境启动，不使用本次临时 CPU 检查环境进行训练。整个流程不执行根目录 `train.py`。

输入/输出参数采用 3DGS 命名：`-s` 与 `--source_path` 等价，`-m` 与 `--model_path` 等价。旧 `--source`、`--run` 仍是兼容别名；CLI 输入路径优先于配置中的 `data.source_path`，输出目录仍为整次实验根目录，下面保存 `stage1/` 和 `stage2/`。

## 2. 用户配置

配置支持 `extends`。建议在 `DualRep_Dual/configs/` 新建自己的配置，例如：

```yaml
extends: local_anchor.yaml
data:
  frame_st: 0
  frame_ed: 100           # 不包含该帧
  frame_step: 1
  fps: 30.0              # 原始帧率；时间=(原帧号-frame_st)/fps
  format: colmap         # 或 transforms；auto 遇到两种标定并存会报错
  resolution: 1          # 1/2/4/8，图像降采样因子
  eval: false
joints:
  iterations: 30000
  subseq_iters: 6000
  joint_gs_num: 15000
  checkpoint_every: 1000 # 阶段一每完成多少次当前帧迭代保存完整状态
  extra_args: []         # 可传额外 joints 优化参数，不能覆盖受管的帧/路径/阶段等参数
skins:
  budget: 120000        # 整段序列共享的 skin GS 总数，不是每帧数量
  keyframe_stride: 1    # 在已处理帧列表中每隔多少项播种（ftgspp中的关键帧选择）；不改变训练帧范围
  sh_degree: 3
  sigma_init: 0.1
  max_duration: 1.0      # 秒；null 选择 exp duration；有限值需满足 6*sigma_init<max_duration
  position:             # A/A0 的私有配置；公共训练器不解读这些字段
    neighbor_mode: dynamic # dynamic=A：逐帧重选邻居；fixed=A0：固定邻居身份
    offset_radius: 0.25 # 学习位置修正的半径 / 播种时局部 joints 间距
    k: 8               # 最多参与混合驱动的 joints 数量，包含 owner
    candidate_hops: 2   # 从 owner 沿首帧参考 KNN 图扩展的跳数
    candidate_limit: 64 # 每个 owner 的候选池上限，包含 owner
    lrs:                # 新增局部修正参数的初始学习率，不是外观/时间学习率
      offset: 0.01      # 有界位置修正的内部参数
      rotation: 0.001   # 有界旋转修正的内部参数
      scale: 0.005      # 有界对数尺度修正的内部参数
    loss_weights:       # DualRep_Dual 新增的局部约束权重，并非 ftgspp 原有权重
      local: 0.001      # 惩罚归一化位置修正
      shape: 0.001      # 惩罚尺度和旋转修正
      temporal: 0.001   # 惩罚相邻处理帧的局部位置修正差异
train:
  device: cuda           # 或 cuda:0、cuda:1
  iterations: 30000
  warmup_steps: 500      # 此期间冻结空间参数，只更新外观/时间参数
  seed: 0
  relocation: false
```

`configs/fixed_neighbors.yaml` 是 A0 对照：邻居身份在参考帧选定，权重和相对变换随帧更新。A 的邻居在更大的可信候选池中逐帧选择。B/C、自由速度场、增密/剪枝、relocation 和完整 TaoGS 拓扑扩展未作为 v1 实验实现。

### 2.1 skins 数量与播种时刻

`skins.budget` 是整段序列共享的 skin GS 总数量。初始化时，该预算近似均分到选中的播种时刻；例如选中 100 个时刻且预算为 120000，则每个时刻分配约 1200 个 skin。当前没有增密、剪枝或 relocation，训练期间 GS 数量保持不变，但各帧的有效 opacity 可以不同，因此预算不等于某一帧可见或有效的 GS 数量。

`skins.keyframe_stride` 作用于阶段一已处理的帧列表：`1` 表示每个处理帧都参与播种，`2` 表示每隔两项选取一次。代码额外保证末帧参与。它只控制初始化的时间分布，不改变 `data.frame_step`，也不缩小阶段二随机采样的训练帧范围。增大该值会减少播种时刻，在总预算不变时，每个时刻分到的 skin 会更多；预算不足以为每个选中时刻分配至少一个 skin 时会报错。

### 2.2 邻居选择与局部位置修正

| 字段 | 含义与当前实现 |
| --- | --- |
| `neighbor_mode` | 在 `local_anchor` 策略下，`dynamic` 对应 A，`fixed` 对应 A0。两者都固定每个 skin 的 owner；区别是参与驱动的其他邻居身份是否逐帧重选。 |
| `candidate_hops` | 从 owner 出发，在首帧构建的 joints 参考 KNN 图中扩展指定跳数。`2` 表示沿图最多经过两条边，不是欧氏距离半径，也不是在每帧重建候选图。 |
| `candidate_limit` | 每个 owner 的候选池最多保留的 joints 数量，包含 owner。超出时按首帧中到 owner 的距离截取；实际候选数也可能少于该上限。 |
| `k` | 从候选池中选择最多多少个 joints 参与混合驱动，包含始终保留的 owner。无效贡献可被屏蔽，实际有效贡献者可能少于 `k`。配置要求 `candidate_limit >= k`。 |
| `offset_radius` | 相对于播种时局部 joints 间距的无量纲系数，用于确定 skin 的可学习位置修正半径。 |

A 的映射流程为：稳定 owner → 固定的局部候选池 → 当前帧按距离、支持范围和运动一致性筛选 → 选择最多 `k` 个贡献者并计算权重 → 得到 joints 驱动的基础位置 → 叠加有界局部修正。候选池固定，但池内最终邻居可以逐帧变化，因此 `dynamic` 不表示对全场 joints 无限制重新绑定。邻居和权重由几何规则计算，当前不属于通过梯度学习的参数。

A0 在每个 skin 自身的播种参考帧选定邻居身份；后续仍更新有效性、权重和相对变换，因此 `fixed` 不表示 skin 静止或权重固定。

对于 `offset_radius`，实现使用 `rho = spacing * offset_radius`，其中 `spacing` 是播种时 owner 到参考图邻居的距离中位数，退化情况下使用初始化尺度估计。例如局部间距为 `0.02`、系数为 `0.25` 时，修正半径为 `0.005` 个场景单位。该上界只约束 skin 相对当前 joints 映射基础位置的学习修正，不限制 joints 带来的整体运动，也不限制动态邻居切换引起的基础位置变化。它与播种扰动参数 `skins.seed_radius` 是两个独立配置。

### 2.3 学习率、损失权重与 ftgspp 的关系

`skins.position.lrs` 只控制局部空间修正；`train.lrs` 控制外观和时间参数。`skins.position.loss_weights` 是局部约束；`train.losses` 是图像重建及公共正则项。修改其中一组不会自动修改另一组。

| 局部配置 | 默认值 | 优化或约束对象 |
| --- | --- | --- |
| `lrs.offset` | `0.01` | 经 `tanh` 限幅的位置修正内部参数；不代表每步移动 `0.01` 个场景单位。 |
| `lrs.rotation` | `0.001` | 有界旋转修正的内部参数。 |
| `lrs.scale` | `0.005` | 有界对数尺度修正的内部参数。 |
| `loss_weights.local` | `0.001` | 归一化位置修正的平方范数均值，鼓励 skin 接近 joints 映射的基础位置。 |
| `loss_weights.shape` | `0.001` | 归一化尺度、旋转修正的平方惩罚，避免过度改变初始化形状。 |
| `loss_weights.temporal` | `0.001` | 相邻处理帧的局部位置修正差异的均方值，用于减少修正闪烁；不直接惩罚 joints 的正常运动。 |

上述局部配置是 DualRep_Dual A/A0 的初始实验设置。旋转、尺度学习率的数值与已核对 ftgspp 配置中的对应值相同，但这里优化的是有界修正参数，参数化和实际更新幅度均不同。局部损失及其权重是为 joints 驱动的细节修正新增的，并非 ftgspp 原有配置。

当前空间学习率按 `train.final_lr_ratio` 指数衰减，默认训练结束时降至初值的 `0.01` 倍；默认前 `train.warmup_steps=500` 步冻结空间参数，只更新外观与时间参数。当前实现的外观、时间学习率保持恒定。

外观与时间部分更直接参考 ftgspp，默认值定义在 `DualRep_Dual/utils/config.py`，可在用户 YAML 的 `train` 下覆盖：

| `train.lrs` 字段 | DualRep_Dual 默认值 | 与已核对 ftgspp 配置的关系 |
| --- | --- | --- |
| `sh_dc` / `sh_rest` | `0.0025` / `0.000125` | 对应 ftgspp 的 `sh_0` / `sh_n`，数值一致。 |
| `opacity` | `0.025` | 已核对 ftgspp 配置中的 `opacities` 为 `0.05`，本版使用其一半。 |
| `times` | `0.00016` | 对应时间中心，数值一致。 |
| `durations` | `0.005` | 对应时间宽度的内部参数，数值一致。 |
| `gates` | `0.001` | 对应 marginal gate 的内部参数，数值一致。 |

核对来源为 `E:/3dgs-exp/FreeTimeGSPlusPlus/configs/selfcap/ftgspp/dance1.toml` 及其继承的 `../ftgs/dance1.toml`。数值一致不等于整套优化过程完全复现；本版空间模型、学习率调度等均按 DualRep_Dual 的约束重新组织。

`train.losses` 默认使用 `l1=0.8`、`ssim=0.2`、`perceptual=0.0`、`opacity=0.001`、`scale=0.001`、`gate=0.001`。L1/SSIM 配比，以及 opacity、scale、gate 正则的形式参考 ftgspp；整套权重并非原样迁移。局部正则在位置策略内已乘 `skins.position.loss_weights`，公共训练器不会再次对其乘权重。

**这些超参数目前是可运行的实验起点，尚未经过真实数据训练调优。逻辑测试只验证参数计算、约束和恢复等行为，不验证收敛效果或最佳取值；训练实验由用户后续手动完成。**

### 2.4 数据准备与兼容条件

相机/图像必须已准备好且采用固定阵列。当前适配器支持原项目的 COLMAP PINHOLE/SIMPLE_PINHOLE 和逐相机 `transforms.json` 格式，要求主点居中，与现有 FoV renderer 的约定一致。若显式选择 COLMAP 但同目录存在 `transforms.json`，原 Scene 仍会优先选择后者，阶段一会要求先整理成无歧义的数据目录。

真实 PLY 优先；只有 COLMAP `points3D.bin/txt` 时可转换；缺失时按 `allow_random_init` 生成备用点云。新产生的初始点云写入 run 下，不写入原始数据目录。损坏的已有 PLY 明确报错，不静默覆盖。`eval=true` 的 COLMAP 留出划分沿用原项目的每 8 个相机留出一个；原 transforms reader 没有留出划分，该格式使用 `eval=false`。

本地训练副本保留原 CLI 的 `white_background` 默认行为，阶段一暂要求 `white_background=true`。只读复用的原 `safe_state()` 将训练 RNG 设为 0，此行为保留；`train.seed` 控制新备用点云和二阶段 RNG，manifest 同时记录两者。

## 3. 分阶段运行与恢复

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/dualrep_dual_v1 --stage stage1
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/dualrep_dual_v1 --stage stage2
```

已有原 joints 结果可单独归档，不启动训练：

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -m output/imported --stage prepare --motion-folder E:/path/to/existing/track
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/skins_trial --stage stage2 --joints output/imported/stage1/joints
```

导入要求所有目标帧齐全、joint 数量与排序一致、颜色/尺度/opacity 保持冻结。PLY 的行顺序作为已有 DuoGS 的持续身份；导入器不能从没有 ID 的任意 PLY 自动证明物理对应，用户不能在导入前独立重排各帧。失败归档没有完成的 `index.json`，不能当作可用轨迹。

二阶段恢复：

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/dualrep_dual_v1 --stage stage2 --resume output/dualrep_dual_v1/stage2/checkpoints/step_010000.pt
```

恢复保存参数、Adam 状态、scheduler、RNG、位置策略版本及 joints 来源校验值；要求原算法、数据与总迭代日程一致。可调整日志/保存频率和缓存容量。CUDA RNG 恢复要求兼容的可见设备布局；不承诺原生 CUDA rasterizer 的逐位确定性。

### 阶段一完整中途恢复

DualRep_Dual 的阶段一默认在每帧初始化后、每隔 `joints.checkpoint_every` 次迭代、当前帧最后一次迭代后，以及帧结果和图/速度状态提交完成后，原子保存 `stage1/checkpoints/latest.pt`。默认只保留一份滚动完整快照，避免长序列存下大量 Adam 副本；需要保留历史节点时，可在训练停止后另行复制该文件。

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/dualrep_dual_v1 --stage stage1 --resume output/dualrep_dual_v1/stage1/checkpoints/latest.pt
```

它根据快照状态，从当前帧的下一次迭代继续，或在已完成帧后衔接下一帧。省略 `--stage stage1` 而使用默认 `all`，会在恢复并完成 joints 后继续归档和新的 skins 阶段。传入 skins checkpoint 时，默认 `all` 则自动跳过 joints，只恢复 skins；显式指定冲突阶段会报错。

恢复使用最近一次完整提交的快照，未提交的迭代需要重算。程序不会在一次 backward、增密或 Adam 更新的中间状态截取快照；写入失败时保留前一份完整 `latest.pt`。

恢复旧的手动保存快照，或原输出中已经存在更新的帧/skins 结果时，使用新的输出目录分支恢复：

```powershell
python -m DualRep_Dual.train --config DualRep_Dual/configs/my_sequence.yaml -s E:/path/to/data -m output/dualrep_dual_branch --resume E:/saved/stage1_checkpoint.pt
```

新分支会校验并复制此前已完成的 joints PLY 和初始化点云，恢复当前帧模型/Adam/图/速度/RNG；不会删除旧实验。需要保留 checkpoint、原始数据、初始化点云及已完成帧 PLY，checkpoint 本身不是数据备份。原 PLY 序列或旧的模型参数 tuple 不能替代这一完整状态。具体字段和边界见第 9.12 节。

恢复要求第一阶段优化参数、帧范围、数据身份、受校验代码和 PyTorch 版本一致；可改变输出目录及 checkpoint 保存间隔。数据图像采用文件路径、大小和修改时间检查，标定及初始点云采用内容校验。阶段一恢复的 CUDA RNG 布局需要兼容，仍不承诺原生 CUDA 核逐位确定性。

本次隔离迁移改变了阶段一训练源文件和代码签名，因此此前“根目录 hook 版本”的阶段一 checkpoint 不会被自动接受。代码不会通过放宽校验静默跨实现恢复；若已有这类历史文件，需要另行评估转换。阶段二 checkpoint 的读取路径未改变，仍须匹配其 joints 归档和配置。

归档中断后可随阶段一恢复继续：没有完成索引的分片可以重建；已有完整归档仅在帧、fps、支撑图设置和源 PLY 校验一致时复用，不会静默替换成另一段轨迹。

## 4. 直接渲染 DualRep_Dual 结果

新 checkpoint 包含时间参数与局部驱动，原根目录 `render.py` 不能直接读取。使用：

```powershell
python -m DualRep_Dual.evaluate --checkpoint output/dualrep_dual_v1/stage2/checkpoints/step_030000.pt --joints output/dualrep_dual_v1/stage1/joints --output output/dualrep_dual_v1/rendered --device cuda --render --split train
```

输出为 `rgb/<frame>/<camera>.png` 与 `metrics.json`，按帧/视角处理，报告 PSNR/SSIM。加 `--lpips` 可计算 LPIPS，需要原环境的 `lpips` 依赖和可用权重；未启用时记录为 null。默认评估 split 是 `eval`；若训练未留出相机，应明确使用 `--split train` 或 `--split all`，不会静默把训练视角冒充留出视角。

`--frames 0 1 2` 可选择部分观测帧；`--source` 可覆盖搬移后的原图路径。图像渲染仍需要原 CUDA rasterizer；普通诊断和 PLY 导出支持 CPU。当前没有自由相机轨迹视频录制入口；交互新视角可使用下一节的 viewer。

## 5. 原版 render.py 与动态 viewer

### 导出兼容序列

```powershell
python -m DualRep_Dual.evaluate --checkpoint output/dualrep_dual_v1/stage2/checkpoints/step_030000.pt --joints output/dualrep_dual_v1/stage1/joints --output output/dualrep_dual_v1/viewer --device cpu --export-legacy
```

这会在每个观测帧求值时域模型，将当前空间属性和已经乘上时间权重的 opacity 烘焙成普通 3DGS PLY，并生成：

```text
viewer/
  ckt/point_cloud_<frame>.ply
  cfg_args
  cameras.json
  input.ply
  point_cloud/iteration_0/point_cloud.ply
  sequence.json
  metrics.json
```

其中静态首帧 PLY 仅用于原 viewer 启动时的目录查找。`sequence.json` 记录实际帧列表、步长、原始 fps 和右开 end。导出要求选择递增且等间隔的观测帧；普通 `--export-ply` 只生成 `ply/` 中的切片，不生成完整兼容目录。

### 使用原版逐帧渲染

原数据仍在配置路径、标定/图片准备正确，且已导出对应帧时，可使用：

```powershell
python render.py -m output/dualrep_dual_v1/viewer --frame_st 0 --frame_ed 100 --views 0
```

原脚本没有 frame_step 参数，非连续帧序列建议仍用 `DualRep_Dual.evaluate` 渲染，或分别指定单帧范围。它也沿用原 Scene 的初始点云读取/回退行为；尤其随机初始化数据没有默认源 PLY 时，推荐使用新 evaluate 避免原 reader 的额外初始化副作用。

### 使用仓库自带的体积视频 viewer

`DynamicGaussianViewer/` 中已有可交互移动视角的动态 3DGS viewer。需先按仓库 README 编译，下面的 exe 路径是默认安装位置示例：

```powershell
& ".\DynamicGaussianViewer\install\bin\SIBR_gaussianViewer_app_rwdi.exe" -m "./output/dualrep_dual_v1/viewer" -d "./output/dualrep_dual_v1/viewer/ckt/" -start 0 -end 100 --step 1
```

这里 `-d` 后必须保留末尾 `/`，因为当前 C++ 实现直接拼接 `point_cloud_<frame>.ply`；`end` 不包含该帧。帧号范围应以导出的 `sequence.json` 为准，不能请求未导出的帧。

该 viewer 当前会预加载指定帧段及其 GPU 数据，和训练的按需读取策略不同。建议先导出/打开较短区间，再根据显存扩大范围。它查看的是烘焙后的离散体积视频，不直接解析 DualRep_Dual 的时间参数，也不代表已经实现可靠的连续时间插值。此次未编译或实际运行 viewer。

## 6. 几何、轨迹与无真值诊断

不加 `--render` 时，evaluate 可在 CPU 逐帧输出时间 opacity 活跃数、门控/时宽、局部位移相对上界、尺度比和映射回退率。时间 opacity 活跃数不是遮挡、实际贡献或“无用 GS”的结论；relocation 决策还需后续用户实验统计。

有独立 3D 参考轨迹时：

```powershell
python -m DualRep_Dual.evaluate --checkpoint <checkpoint.pt> --joints <archive> --output <metrics_dir> --reference-trajectories <tracks.npz> --distance-threshold 0.01
```

NPZ 字段为 `frames[T]`、`joint_ids[N]`、`xyz[T,N,3]`、可选 `valid[T,N]`。参考轨迹要已建立与持续 joint ID 的正确关联，坐标/单位统一；输出端点误差、PCK、末帧漂移和速度误差。`evaluation/trajectories.py` 的函数同样支持外部已对齐的 2D 轨迹，但 CLI 当前的归档关联是 3D joints。

表面几何可传 `--surface-prediction <prediction.npz> --surface-reference <reference.npz>`，两者字段均为独立准备的 `points[N,3]`。报告双向平均欧氏 Chamfer（未平方）及距离阈值下的 precision/recall/F-score。必须使用统一的表面提取/采样方式；不会将稀疏 joint 或 skin 中心自动冒充重建表面。深度误差与轮廓 IoU 提供独立函数；当前 renderer 的 per-Gaussian depth 不是每像素深度图，未伪造对应监督指标。无独立参考的准确性项为 null。

## 7. 显存与模块替换

Skins 的 `--record-vram` 仅控制 PyTorch 峰值日志，默认关闭。跨方法的整卡占用采样也默认关闭，按 [V1 命令](actor4_bass_h0_h1_v1.md#optional-vram) 显式开启。

图像按一帧/一视角进入 GPU；joints 按帧分片在 CPU 读取；局部映射在 CPU 分块计算、按容量缓存，GPU 不保存整个序列。所有空间修正保留梯度，冻结的驱动变换不保留计算图。代价是 CPU 计算和分片 IO 较多，实际性能尚待用户训练测量。

共享 skins 参数、梯度和 Adam 状态仍常驻训练设备，主要由 `skins.budget` 控制；本版未实现 optimizer CPU offload、透明度顺序正确的分块 rasterization 或自动 OOM 重试。不要把调小图像缓存当成可解决任意规模模型显存问题的保证。

A 的配置、loss、optimizer 参数组、KNN 与 owner/ref 状态均在 `skins/positions/local_anchor/` 内定义，公共配置只保存不透明的 `skins.position`。删除/替换时依据该模块 `manifest.json` 核对所属文件、工厂分支、默认配置和检查 fixture；保留共有代码和用户历史结果。checkpoint 带策略 ID/版本，不支持静默跨策略恢复。B/C 当前没有预先实现空分支。

## 8. 本次逻辑检查与未覆盖部分

2026-11-12 C021 完成 joints 阶段命名整理，`python -m DualRep_Dual.tests` 的 **56 项 CPU 合成测试通过**；原版训练文件不变，3 个复制函数还原名称后的 AST 与原逻辑一致，未训练或参数更新。

2026-11-13 C022 将 joints 图、warp、checkpoint 改为显式逐帧参数，**57 项 CPU 合成测试通过**，覆盖 main 的状态共享、恢复顺序及调用隔离；无真实训练或参数更新。

2026-11-12 C020 完成公共测试目录迁移，本地运行 `python -m DualRep_Dual.tests`，**55 项 CPU 合成测试通过**。测试包按用户要求忽略，不作为真实训练的运行依赖；未执行训练或参数更新。

2026-11-10 C019 执行 **55 项 CPU 合成检查，全部通过**；新格式保存和旧格式拒绝均覆盖，不保留历史签名迁移。以下 C018 与更早批次结果保留为历史，不代表当前接受旧 checkpoint。

2026-11-09 C018 重构后执行 **54 项 CPU 合成检查，全部通过**；另完成新旧状态和归档等价核对。当前完整命令为 `python -m DualRep_Dual.tests`，不执行训练或参数更新。修改前 40 项中的 CPU fused SSIM 环境问题及处理见 C018。以下旧批次的测试数量保留为历史结果。

检查环境：Windows，独立临时 Python 3.12.15、PyTorch 2.6.0+cpu、NumPy 1.26.4、SciPy/Pillow/plyfile/PyYAML；未替换用户原训练环境。

2026-10-27 初次实现执行了 28 项合成逻辑检查；加入恢复后执行了 39 项。本次将训练副本隔离到 DualRep_Dual 后，最新完整结果为 **40 项合成检查全部通过**，包括原文件与 Git 基线的内容校验（遵循 LF/CRLF 转换规则）及训练函数 AST 一致性检查，语法检查通过。没有执行任何训练迭代或参数更新。

2026-10-28 的 V1-C004 可读性整理后，重新执行现有 **40 项合成检查，全部通过**，并完成语法检查。额外对快照中的全部 46 个 Python 文件比较 AST 和可执行 token 序列，均未改变；14 个阶段一源码签名输入保持原样。本次源码快照、真实补丁及结果清单保存在 `changes/V1-C004/`，未运行真实训练或参数更新。

同日 V1-C005 将 147 条中文注释改为英文后，重新执行现有 **40 项合成检查和语法检查，全部通过**；全部 46 个 Python 文件的 AST、可执行 token 序列及 14 个源码签名输入保持不变。Python 与 YAML 代码注释检查覆盖 DualRep_Dual 当前源码；历史文档/源码快照仍保留原语言。检查、补丁与来源记录见 `changes/V1-C005/`，未执行真实训练或参数优化。

同日 V1-C006 手动整理 20 个模块的排版后，现有 **40 项合成检查和语法检查全部通过**；全部 46 个 Python 文件的 AST、可执行 token 序列，以及 14 个阶段一签名输入与修改前一致。YAML 配置保持原样，未运行训练、参数优化或自动格式化工具；源码快照、补丁及结果见 `changes/V1-C006/`。

2026-10-29 的 V1-C007 只增加依赖配置与安装文档，实际验证为 uv 0.13.5 对 Python 3.10 的 Windows/Linux CUDA 11.8 依赖解析、环境目录参数的离线 dry-run，以及文件/链接/源码完整性检查。未实际创建 `.venv`、安装包或编译 CUDA 扩展，也未重新执行训练或合成算法检查；原有 40 项结果仍归属于前述代码批次。

2026-10-29 的 V1-C008 完成 Python 3.10 / Windows 与 Linux 的 cu128 依赖解析，确认三件套及 NumPy/OpenCV/构建工具约束。源文件、文档与补丁检查见 `changes/V1-C008/`；未安装包、编译扩展、运行 GPU 导入或训练，原 40 项结果不代表新环境已经执行这些检查。

2026-10-30 的 V1-C009 单独执行了 13 项视频工具检查，全部通过，包括临时 MP4 的 OpenCV 解码与便携 FFmpeg 7.1 的真实帧内容比较。原训练源码保持不变，未重跑既有 40 项算法检查。自动分割仅检查 mock session 接口，实际模型推理和数据质量未验证；用户实际视频未执行抽帧。

2026-11-02 的 V1-C010 通过 24 项视频工具检查（13 项原检查与 11 项 RVM 检查），实际运行 OpenCV/FFmpeg 合成 MP4；RVM 状态语义使用小型 TorchScript 替身检查，另有官方 FP32 权重在 CPU 上的合成输入接口检查。训练源码/核心依赖保持原样；没有真实数据、CUDA 推理、4K 显存或训练质量结论，详细边界见顶部 C010 记录与附件。

同日 V1-C011 将神经 mask 改为强制 CUDA 后，通过 30 项工具检查；官方 RVM 与 rembg 权重另在 RTX 5080 上对合成 RGB 完成真实 GPU 推理。rembg GPU 依赖仅安装在临时 target，未替换用户 `.venv` 的 CPU ORT。原训练源码与核心依赖保持不变，没有实际视频或训练验证，详见 C011 与附件。

同日 V1-C012 恢复 CPU 并统一 GPU 优先/CPU 重试策略后，通过 33 项工具检查；官方 RVM 与 rembg 模型各完成 GPU、CPU 两条路径的合成 RGB 推理。复用已存在的临时 ORT GPU，用户环境与 52 个训练/配置保护文件不变；未执行实际数据或训练，详见 C012 与附件。

同日 V1-C013 统一模型参数与本地搜索后，通过 40 项工具检查；官方 rembg 从实际缓存发现，RVM 指定文件加载，各完成 GPU/CPU 合成图推理。52 个训练/配置保护文件不变；未安装依赖、未下载新模型、未运行实际视频或训练，详见 C013 与附件。

```powershell
python -m DualRep_Dual.tests
python -m compileall -q DualRep_Dual
```

检查入口带保护：禁止 `Adam.step()`、禁止新训练函数和原 baseline 训练进程。仅使用临时合成图像/点云/张量，检查梯度时使用 autograd，不执行参数优化。

覆盖配置继承与错误参数、CPU LRU、PLY/SH 往返、分片完整性、固定身份/属性、时间单位、多帧种子与预算、时间公式、冻结 joints、有界几何、动态邻居与 A0、位置/旋转梯度、RNG 与 Adam 状态恢复、模块惰性导入、调度 mock、导出及参考指标。

原 renderer 的接口检查执行其 Python 函数，但 rasterizer 使用明确的合成替身并在 CPU 求导；这验证适配接口和梯度通路，不代表已经验证原生 CUDA 核或真实渲染质量。此次没有运行真实训练、CUDA rasterization、viewer、真实显存基准或实际数据准确性实验，这些由用户手动完成。

## 9. 实现 report：模块、调用链与设计 review

本章对应当前 `DualRep_Dual/` 的实际实现，用于从代码层面 review。前面的章节说明如何运行，本章说明各模块为什么存在、数据怎样传递，以及哪些行为已经被代码限定。

### 9.1 本轮改动的范围

V1-C004 在下述实现基础上仅整理函数语义分组和中文注释，修改范围与语义不变证据见顶部对应记录；三个参与阶段一签名的 DualRep_Dual 源文件保持原样。

V1-C005 进一步将这些中文代码注释统一为英文，并记录用户指定的原版 3DGS 风格参考；语义分组、训练算法、恢复签名和模块接口保持不变。后续整体格式的建议见第 0.11 节。

V1-C006 采用第 0.11 节的参考原则，手动整理 20 个模块的参数、构造状态、公式和返回值；不设强制行长、不添加格式工具。三个阶段一签名文件与原 DuoGS 源码保持原样，其他文件的运行语法和 token 亦保持一致。

V1-C007 在根 README 和新 requirements 文件增加 uv 安装路线，并忽略本地 `.venv/`；原 Conda 依赖清单及 Python/CUDA 训练源码保持不变。环境变更的解析验证与实际 GPU 构建边界见顶部记录。

V1-C008 将 uv 默认依赖统一到 PyTorch 2.7.0 / CUDA 12.8，并将 NumPy/OpenCV 约束统一放入公共 requirements。Python/YAML、loss、梯度与状态逻辑保持不变；这里只验证依赖解析与文件/文档完整性，CUDA 扩展需要在目标机器重新构建。

V1-C009 在根 utils 增加独立的多视角抽帧与 mask 工具，以及对应测试、README 和使用指南。它不被训练入口自动调用，也不改动任何原训练模块；取消此工具时不会改变 joints/skins 的训练和恢复路径。

V1-C010 为共享工具增加 RVM/rembg 选择。RVM 的模型和递归状态在预处理进程中独立管理，不进入训练 checkpoint、joints 归档或 skins 参数；新增专用测试，原训练模块与核心依赖未改动。

V1-C011 强制两个神经 mask 后端使用 CUDA，加入严格 rembg session 配置及可选 GPU 依赖 profile；统一设备参数，不再保留 CPU 推理分支。相关改动仍只位于共享预处理工具、检查与说明，训练模块及其状态格式不变。

V1-C012 按新要求用共享 `MaskDevicePolicy` 替代 GPU-only 运行规则，默认 auto 优先 GPU，显式 cpu 或 GPU/backend 失败时使用 CPU。rembg 重建 CPU session，RVM 迁移模型和已有循环状态并重试当前帧；清单记录请求/实际设备与原因。独立 CPU profile 和 utils/AGENTS.md 补充依赖及后续算法约定，训练模块不变。

V1-C013 用 `resolve_mask_model()` 与 `model_search_roots()` 统一权重查找，`--mask-model` 从 rembg 名称改为两种方法共用的文件路径，移除 RVM 专用 checkpoint 参数。本地 rembg session 复用架构预处理，覆盖下载入口直接加载目标文件。只影响独立预处理工具、测试和说明，原训练模块不变；用户已删除的可选依赖文件不重建。

新增模块集中在 `DualRep_Dual/`。第一阶段通过 `joints/stage1.py` 包装器执行 `joints/training_loop.py` 中复制的 joints 循环；第二阶段新增局部驱动的时域 skins。checkpoint hook、恢复游标和调度只修改本地副本，原根目录 `train.py` 已恢复。`render.py`、`scene/`、`utils/`、`gaussian_renderer/` 和 `DynamicGaussianViewer/` 源码也保持原样。

本地副本保留原许可说明，仅复制 `training_joint()`、必要的 logger/report 和 joints 调度，不复制旧的 skins 训练函数。共享 GaussianModel、Scene、loss、图约束、Warpper 和 renderer 继续作为只读依赖导入。原 `train.py` 不包含 DualRep_Dual 对象或 hook；移除整个 DualRep_Dual 实验目录也不需要再修改任何原入口。

`training_provenance.json` 记录原文件的 Git revision/blob、SHA256、复制的函数和只读依赖。检查代码按 Git 的 LF/CRLF 转换规则验证原文件内容与记录一致，并在剔除本地 checkpoint/进度显示增量后对比 joints 函数 AST，确认未改写其 loss、增密/剪枝、ARAP 和更新逻辑。根文件保留仓库的 CRLF 工作区格式，Git diff 为空。以后同步上游训练改动时，需要显式 review 这个本地副本，不能假定它会自动跟随根入口变化。

这种组织保留了原 DuoGS 的完整训练路径，也让新二阶段能够独立替换。新增 CPU 数学辅助函数主要为了解决原有部分 helper 的 CUDA 分配假设，以及新模型需要保留局部参数梯度的问题；图像损失和实际 rasterizer 仍调用原实现。

### 9.2 模块职责与代码入口

下表的路径以项目根目录为基准，可直接点击主文件进入实现。

| 模块 | 主文件与关键接口 | 职责和设计理由 |
| --- | --- | --- |
| 顶层调度 | [DualRep_Dual/train.py](../../DualRep_Dual/train.py)：`main()` | 解析配置与阶段选项；按 stage1、归档、stage2 顺序调用。入口不包含模型数学公式，`--dry-run` 在训练前返回 |
| 公共配置 | [utils/config.py](../../DualRep_Dual/utils/config.py)：`load_config()`、`Config.validate()`；`configs/*.yaml` | 合并继承配置，检查公共参数。`skins.position` 是留给具体位置策略的配置字典，公共层不解析 owner/KNN 等私有设置 |
| 数据适配 | [utils/data.py](../../DualRep_Dual/utils/data.py)：`StreamingDataset`、`CameraSpec` | 保存 CPU 相机元数据，按帧/视角读取图像；实际渲染时才构造原项目 Camera。与训练模型解耦，便于用合成图像检查数据逻辑 |
| joints 训练桥接 | [joints/trainer.py](../../DualRep_Dual/joints/trainer.py)：`build_joint_training_command()`、`train_joints()` | 预检查数据、准备初始点云，构造执行 DualRep_Dual 本地训练副本的命令并检查完整帧输出；受管参数不能被额外 CLI 参数覆盖 |
| joints 训练副本 | [joints/training_loop.py](../../DualRep_Dual/joints/training_loop.py)：`training_joint()`、`main()` | 保留 DuoGS joints 算法，在副本内加入 checkpoint 与恢复逻辑；来源记录在 [training_provenance.json](../../DualRep_Dual/joints/training_provenance.json) |
| 阶段一恢复与包装 | [training_resume/joint_resume.py](../../DualRep_Dual/training_resume/joint_resume.py)：`JointTrainingResume`；[stage1.py](../../DualRep_Dual/joints/stage1.py) | 包装器通过 runpy 向本地副本注入控制器；不加载或执行根目录 train.py，恢复完整模型/Adam/图/速度/采样/RNG |
| joints 归档 | [joints/joint_archive.py](../../DualRep_Dual/joints/joint_archive.py)：`build_joint_archive()` | 将原 PLY 序列转换成冻结 CPU 张量分片；整段验证完成后才写入最终索引，形成两阶段交接边界 |
| joints 读取 | [joints/joint_trajectory.py](../../DualRep_Dual/joints/joint_trajectory.py)：`FrozenJointTrajectory` | 按帧读取、验证校验值，提供时间、持续身份、参考空间图和受容量限制的 CPU 缓存；不包含可训练参数 |
| 共享数据契约 | [core/types.py](../../DualRep_Dual/core/types.py)：`JointFrame`、`SkinSeeds`、`SpatialState` | 明确归档、初始化和当前时刻求值的数据形状；训练器接收通用空间状态，而非具体策略的内部张量 |
| 多时刻初始化 | [skins/initialization.py](../../DualRep_Dual/skins/initialization.py)：`initialize_skins()` | 在全局预算内从选定时刻的 joints 派生种子。只负责初值，不承担后续运动优化 |
| 空间策略接口 | [skins/positions/base.py](../../DualRep_Dual/skins/positions/base.py)、[factory.py](../../DualRep_Dual/skins/positions/factory.py) | 约定空间求值、正则、优化器参数组、构造状态和诊断接口；工厂仅导入选中的策略 |
| A 的逐帧关联 | [local_anchor/mapping.py](../../DualRep_Dual/skins/positions/local_anchor/mapping.py)：`LocalMapping.get()` | 在 CPU、no-grad 下构造当前帧邻居、权重及驱动变换；不保存整个序列的 GPU 映射 |
| A 的可学习空间参数 | [local_anchor/model.py](../../DualRep_Dual/skins/positions/local_anchor/model.py)：`LocalAnchor.evaluate()` | 将冻结驱动结果与可学习有界修正组合；策略自己的配置、loss、学习率和模块 manifest 也放在该子目录 |
| 时间和外观模型 | [skins/temporal.py](../../DualRep_Dual/skins/temporal.py)：`TemporalAppearance`、`SkinSystem.at()` | 学习 SH、基础 opacity、时间中心、时间宽度和门控；组合空间结果，不解释 owner 等私有字段 |
| 二阶段训练器 | [skins/trainer.py](../../DualRep_Dual/skins/trainer.py)：`build_system()`、`make_optimizers()`、`train_skins()` | 随机抽样时间/视角、调用渲染、合并 loss、执行参数更新和保存状态。位置策略自己声明其参数组和几何正则 |
| 原渲染器适配 | [skins/render_adapter.py](../../DualRep_Dual/skins/render_adapter.py)：`GaussianView` | 将一个观测帧的空间状态、时间 opacity 和 SH 暴露为原 renderer 所需接口；视图本身不创建另一套可训练参数 |
| checkpoint | [training_resume/skin_resume.py](../../DualRep_Dual/training_resume/skin_resume.py) | 保存公共外观状态、带 ID/版本的位置私有状态、优化器、调度器、RNG 与来源签名；恢复时验证匹配关系 |
| 评估和导出 | [DualRep_Dual/evaluate.py](../../DualRep_Dual/evaluate.py)、`evaluation/`、`utils/legacy_export.py` | 逐帧诊断、图像渲染、参考指标、普通 PLY 和 legacy bundle 导出；训练表示与查看格式分开处理 |
| 合成检查 | [tests/__main__.py](../../DualRep_Dual/tests/__main__.py)、`tests/test_*.py`、`local_anchor/checks.py` | 在禁止真实训练和参数更新的保护下检查契约、数学、梯度、恢复与导出；A 的专属数学检查由 A 模块拥有，`tests/test_local_anchor.py` 仅作转发；`tests/bench_mapping.py` 是 review 用的规模测量脚本，不参与测试收集 |

### 9.3 调用关系与两阶段数据流

```mermaid
flowchart TD
    CLI[DualRep_Dual.train.main] --> CFG[配置合并与阶段检查]
    CFG --> RUN[train_joints]
    RUN --> WRAP[stage1 包装器与可选 checkpoint hook]
    WRAP --> OLD[DualRep_Dual 内的 training_loop.py joints 训练副本]
    OLD --> PLY[完整 joints PLY 序列]
    PLY --> ARCH[build_joint_archive]
    ARCH --> SEQ[FrozenJointTrajectory 冻结 CPU 分片]
    SEQ --> VALIDATE[validate_joint_input 验证阶段二输入]
    CFG --> REUSE[stage2 读取已有归档]
    REUSE --> SEQ
    VALIDATE --> INIT[initialize_skins]
    INIT --> POS[LocalAnchor 空间策略]
    INIT --> APP[TemporalAppearance 时间与外观]
    POS --> MAP[LocalMapping 当前帧驱动]
    MAP --> VIEW[SkinSystem.at / GaussianView]
    APP --> VIEW
    VIEW --> RENDER[原 gaussian_renderer.render]
    DATA[StreamingDataset 当前时间与视角图像] --> LOSS[图像 loss + 策略正则]
    RENDER --> LOSS
    LOSS --> OPT[仅更新 skins 参数]
    OPT --> CKPT[checkpoint 与训练日志]
```

`prepare` 直接从已有 joints PLY 进入归档步骤；`stage2` 直接读取已有归档。整段 joints 训练与归档结束之后，才构建 skins。二阶段训练器不会回调原 `training_skin()`，也不会把其 `warpDQB.rel_trans` 放入新 optimizer。

checkpoint 恢复走另一条构建路径：先读取保存的种子/位置策略构造状态，重建空间策略与时间模型，再加载已学习参数、Adam、scheduler 和 RNG，不重新随机播种。

### 9.4 第一阶段桥接与冻结轨迹的含义

`baseline_runner` 把第一阶段变成可检查的子进程：相机/图像检查通过后，准备初始 PLY，启动 stage1 包装器。包装器把 `--training_mode 1`、帧范围、输出目录、CPU 图像驻留和原优化设置传给 DualRep_Dual 内的训练副本，并注入 checkpoint 控制器。子进程异常直接向上报告；缺少任一目标帧也不能交接给 skins 阶段。

归档将每帧位置、四元数、log-scale、opacity logit、SH 和行身份保存为 `JointFrame`。它检查有限值、形状、单位四元数、数量/SH 布局，以及相对首帧保持冻结的 SH、scale、opacity。位置和旋转允许随帧变化。

`FrozenJointTrajectory` 不继承 `nn.Module`，归档张量留在 CPU、`requires_grad=False`；训练器无法通过 `model.parameters()` 把它们自动加入优化器。分片和索引校验值在加载、训练交接及保存节点用于检查源数据是否改变。校验值保护文件完整性，不证明物理跟踪正确，也不能识别任意外部 PLY 中未注明的同数量重排。

需要区分两张图：阶段一的 ARAP 图仍由原训练代码维护；阶段二的 `FrozenJointTrajectory.graph()` 根据首个归档帧的位置，用 CPU `cKDTree` 重建参考空间 KNN 图。`joints.graph_k` 控制的是这张二阶段支撑图，不会修改原训练函数中初始化 ARAP 图的逻辑。

### 9.5 初始化模块怎样产生共享 skins

C023 在 initialize_skins 对应代码块中增加 1—7 编号英文注释，可依次跟读选帧、预算、owner、间距、位置采样、属性初值及记录/合并。注释不改变下述算法或采样顺序。

`initialize_skins()` 按已处理帧列表的 `keyframe_stride` 选取播种帧，并保证末帧也参与。在选中帧间分配全局 `budget`，因此点数不会简单增长成“每帧一整套预算”。如果预算不足以给每个选中帧分配种子，会明确报错。

在每个播种帧，代码通过随机排列选择 owner；预算超过 joints 数时重复新的随机排列。在 owner 附近的球形范围内采样初始位置，采样半径按该参考帧的局部 joints 间距缩放。当前是均匀预算与局部随机采样，没有误差图驱动的自适应播种，也没有实现 TaoGS 的沿边采样变体。

每个种子继承 owner 的旋转、opacity 和所需 SH。初始空间尺度同时参考 joint 自身尺度和局部间距，再乘 `scale_factor`；时间中心设为来源帧的秒时间。随后所有播种帧的种子合并为一套共享模型。

`owner`、`ref_frame`、`times` 的职责不同：owner 是稳定局部身份，ref_frame 确定初始空间坐标，times 是可学习的时间可见性中心。学习 times 时不会移动 ref_frame，也不会重写种子的初始空间位置。

### 9.6 LocalMapping：不可训练的逐帧驱动

这一部分回答“附近哪些 joints 参与驱动，以及怎样从参考帧变换到当前帧”，不直接优化 skins。

1. **建立候选池。** 从 owner 出发，在首帧参考空间图扩展 `candidate_hops` 跳，按距离截取到 `candidate_limit`。owner 固定保留，候选池可比最终 k 个邻居更大。
2. **得到当前粗预测。** 用 owner 从 ref_frame 到目标帧的相对刚性变换传输初始 skin 中心。
3. **筛选和选邻居。** 计算候选 joint 到粗预测位置的距离，以及不同候选传输结果相对 owner 结果的偏差；按局部支撑半径和运动一致性阈值过滤。
4. **形成当前影响集合。** A 按当前帧距离选择；A0 按参考帧距离确定邻居身份。两者都会在当前帧重新计算有效性、权重和相对变换。
5. **归一化并混合。** 距离高斯权重先做数值稳定处理，再归一化；无效项权重为零。owner 保证有一个可用回退来源。混合中心若偏离 owner 预测过远，则回退 owner。
6. **输出常量驱动结果。** 缓存当前帧索引、权重、初始驱动中心、局部偏移的线性变换和合法旋转。旋转矩阵混合先投影回 SO(3)，再转换成四元数。

`LocalMapping.get()` 在 CPU、no-grad 下执行。查询依据初始种子和冻结 joints，不依赖本次学到的 skin offset，因此同一帧不会因为训练随机访问顺序不同而取得不同映射。

当前仅实现内存中的容量受限缓存，没有磁盘映射缓存、每个 optimizer step 的重新绑定或跨帧权重平滑。邻居随帧变化仍可能产生驱动跳变，局部时序正则只能约束其中一部分；实际连续性需要用户实验检查。

### 9.7 LocalAnchor：可学习修正与梯度路径

每个 skin 有三组共享于时间的空间参数：`offset[N,3]`、`scale[N,3]` 和 `rotation[N,3]`。它们初始为零；不是每一帧都分配一组独立参数，也没有使用残差形变网络。

对 skin i，令初始中心为 x0，owner 为 a，参考帧为 r；冻结 joints 的位置和旋转记为 p、R。实际求值等价于：

```text
delta_i = rho_i / sqrt(3) * tanh(offset_i)
x_ref_i = x0_i + R_a(r) * delta_i

T_j(x) = p_j(f) + R_j(f) * R_j(r)^T * (x - p_j(r))
mu_i(f) = sum_j w_ij(f) * T_j(x_ref_i)
```

代码将它拆成 `baseline + offset_transform @ delta`：baseline 是不含可学习修正的驱动中心；offset_transform 从冻结 joints 预先得到；只有 delta 及之后的组合需要保留梯度。这样不用对 KNN 或冻结轨迹求导，也能训练 offset。

`rho_i = spacing_i * offset_radius`。非负归一化权重下，修正相对同一映射的 baseline 中心具有该半径上界。它限制的是局部学习位移，不保证第一阶段轨迹本身准确，也不等于阻止离散邻居切换导致的 baseline 变化。

scale 通过受限 log-scale 修正，比例落在 `exp(-max_log_scale)` 到 `exp(max_log_scale)` 范围内。rotation 将有界小角度向量转为单位四元数，再与当前驱动旋转组合。`SpatialState` 返回中心、旋转、尺度、baseline 中心和 owner 当前局部坐标中的修正，供渲染、loss 和诊断使用。

### 9.8 TemporalAppearance 与渲染视图

`TemporalAppearance` 保存可学习的 `sh_dc/sh_rest`、基础 opacity logit、times、durations 和 gates；它不保存 owner。当前每个 skin 的 SH 系数在时间上共享，没有单独的 `SH(t)` 网络。时变细节来自不同播种时刻的 skins 在时间上叠加/切换贡献，以及它们被 joints 驱动后的空间变化。

时间 opacity 使用 ftgspp 的形式：

```text
g = sigmoid(20 * gates)
sigma = exp(durations)                         # max_duration=null
sigma = max_duration/6 * sigmoid(durations)     # max_duration 有限

alpha(t) = sigmoid(opacity) * [g + (1-g) * exp(-0.5*((t-times)/sigma)^2)]
```

代码为 sigma 设置数值下限，optimizer 更新后将 times 投影到观测序列范围，并限制 durations 的数值范围。g 接近 1 表示时间可见性常驻，空间位置仍跟随 joints；当前模型不会因此将运动清零。

`SkinSystem.at()` 组合位置策略和外观/时间模型，生成 `GaussianView`。它提供原 renderer 需要的 `get_xyz/get_rotation/get_scaling/get_opacity/get_features`、分离 SH 和协方差接口。视图持有求值张量而非新建 Parameter，渲染 loss 可沿视图回传到 skins 的原参数。

### 9.9 二阶段一次迭代及 loss 的实际定义

可以按下面的顺序阅读 `train_skins()`：

```text
随机选择一个观测帧 f，再选择该帧的一个训练相机
  -> 读取这一张图像，构造对应 Camera
  -> SkinSystem.at(f) 求值空间状态和时间 opacity
  -> 调用原 renderer，计算 L1 / SSIM / 可选 LPIPS
  -> 需要时求值相邻处理帧的空间状态
  -> 合并通用正则与位置策略正则
  -> backward；warmup 内清空位置参数梯度
  -> Adam.step、scheduler.step、投影时间参数
  -> 按间隔记录日志，校验 joints 来源并保存 checkpoint
```

相邻帧由序列中的前一个处理帧确定，起始帧使用下一个；与上一轮随机抽到的训练帧无关。SH 使用阶数每 1000 次迭代增加一级，直到配置的最高阶。

| loss | 当前计算方式 | 配置归属及用途 |
| --- | --- | --- |
| L1 / SSIM | 调用原 `utils.loss_utils.l1_loss/fast_ssim` | `train.losses`，图像重建监督 |
| LPIPS | 可选冻结的感知网络，输入转换到其要求的范围 | `train.losses.perceptual`，默认关闭 |
| opacity 正则 | 基础 opacity 乘当前时间权重后取均值；该项中的时间权重 detach | `train.losses.opacity`，参考 ftgspp 的覆盖正则 |
| scale 正则 | 当前空间尺度均值 | `train.losses.scale`，抑制过大尺度 |
| gate 正则 | 可学习门控启用时取 `mean(1-g)` | `train.losses.gate`，门控相关偏好，不是 GS 冗余的独立判断 |
| 局部偏移 | 对 `tanh(offset)/sqrt(3)` 的平方范数求均值 | `skins.position.loss_weights.local`，A 的局部修正惩罚 |
| 形状修正 | 对有界 scale/rotation 修正的归一化参数求平方均值 | `skins.position.loss_weights.shape`，A 的形状约束 |
| 局部时序 | 当前与相邻处理帧的 `local_residual` 均方差 | `skins.position.loss_weights.temporal`，A 的局部修正稳定性约束 |

当前局部时序项没有除以时间间隔或局部 spacing，因此它不是速度误差、加速度约束或独立几何监督；比较不同 fps/frame_step 时要注意其权重含义。没有新增第一阶段 loss，也没有把 skins 的世界位置直接约束为相邻帧不动。

优化器合并两类参数组：位置策略自己提供的 `position.*`，以及时间/外观模型提供的 `appearance.*`；不包含 joints 或相机。位置正则在策略内部加权，用 `position/` 前缀返回，训练器不会再次乘一遍公共权重。位置组学习率指数衰减至 `final_lr_ratio`，外观/时间组当前保持各自配置的固定学习率。

warmup 清空的是位置参数梯度，使 Adam 跳过其参数更新；时间、SH 和 opacity 继续学习。scheduler 仍按整体迭代推进，当前没有为位置参数单独延后的学习率日程。

### 9.10 状态、设备和可替换性边界

| 数据/状态 | 默认驻留位置 | 生命周期与原因 |
| --- | --- | --- |
| 整段 joints | 磁盘 CPU 张量分片；少量 CPU LRU 缓存 | 多个 skins 实验可共享，避免整段上 GPU |
| 相机元数据与图像 | 相机元数据在 CPU；图像按需读入，可设少量 CPU 缓存 | 当前视角渲染时才上传；Camera 的矩阵沿用原 CUDA 实现 |
| 候选池和当前映射 | CPU；按参考帧/查询块计算，按目标帧缓存 | 不建立完整 `N_skin × N_joint` 全局距离矩阵；缓存淘汰后允许重新计算 |
| 共享 skins 参数、梯度和 Adam 状态 | 训练 GPU | 仍随总 skin 数增长；没有自动 offload |
| 当前空间状态及渲染临时张量 | 当前训练 GPU | 迭代结束释放引用，不跨迭代累计计算图 |
| checkpoint | 保存为 detach 后的 CPU 张量和普通元数据 | 避免保存活计算图；包含恢复需要的可学习状态与构造信息 |

checkpoint 将 `appearance` 和 `position` 分开。position 内有策略 ID、schema version、construction 和 learned state；construction 提供重建局部种子和映射所需的冻结数据，learned state 保存已学习参数及固定 buffer。加载时先验证 joints 索引来源，再构造对应策略并严格恢复状态。

`training_signature` 校验数据、skins 设置和训练日程。日志/保存频率、设备字符串和 CPU 缓存容量不作为相同算法签名的一部分；CUDA RNG 恢复仍有设备布局要求。可选感知网络等构造完成后才恢复 RNG，避免这些构造过程消耗随机数后改变接下来的采样序列。

替换 A 时，公共训练器依赖 `PositionStrategy` 的求值/参数组/正则接口，不直接读取 owner 字段。具体代码、检查 wrapper、配置和需要更新的默认 fixture 由 `local_anchor/manifest.json` 列出。原 baseline 不反向导入 `DualRep_Dual`；旧 checkpoint 不能靠修改配置名变成新策略 checkpoint。

### 9.11 建议的 review 顺序与尚待验证的问题

建议先看 [train.py](../../DualRep_Dual/train.py)、[trainer.py](../../DualRep_Dual/joints/trainer.py) 和 [training_loop.py](../../DualRep_Dual/joints/training_loop.py)，确认本地训练副本的调用与交接；再看 `joint_archive.py/joint_trajectory.py`，确认身份与冻结契约；随后看 `initialization.py -> mapping.py -> model.py`，检查空间假设；最后看 `temporal.py -> trainer.py -> training_resume/skin_resume.py`，检查时间参数、梯度、优化器和恢复路径。`render_adapter.py` 和 `test_render_export.py` 可一起检查接口适配。

当前已实现主方案 A 与 A0 邻居对照、时间表示、二阶段训练入口、状态恢复、CPU 诊断、渲染适配及 legacy 导出。以下内容仍需要明确区分：

- **实验假设：** 首阶段固定轨迹足以支撑高频细节；固定 owner 与有限候选池不会过度限制新外观。代码提供这些约束，不证明它们适合所有序列。
- **时间连续性：** 当前入口按观测帧求值；没有连续时间 joints 插值、跨帧权重平滑或每帧独立可学习空间修正。动态 KNN 切换的效果仍需检查。
- **冗余管理：** GS 数由初始化预算固定；尚未加入 relocation、增密、剪枝或完整跨时空累计贡献分析。时间 opacity 统计只是诊断。
- **拓扑扩展：** 当前归档要求固定 joints 数与行身份；没有生命周期、运动高斯候选增删或失效 owner 自动重绑定。
- **性能边界：** CPU 分块与小缓存节省显存，但可能产生较多 IO/重复建图；全局 skins 和 Adam 状态仍占 GPU。没有实际训练性能和长序列显存测量。
- **验证证据：** 第 8 节及第 9.12 节记录的检查验证合成逻辑、恢复状态和模拟渲染接口；尚未验证真实训练收敛、原生 CUDA rasterizer、真实数据误差或 viewer 运行效果。

本章初次补充时只改文档；后续按用户授权加入阶段一恢复和入口别名，再将 joints 训练改动迁入独立副本、恢复原版文件，并同步说明，未运行真实训练。

### 9.12 阶段一完整恢复实现 report

**副本内的 hook 位置。** `DualRep_Dual/joints/training_loop.py` 的 `training_joint()` 在 Scene 和 optimizer 初始化后调用 `begin_frame()`；每次完成原 loss、增密/剪枝与该迭代原有更新操作后调用 `after_iteration()`；在帧 PLY 保存、图初始化/参考状态和速度更新全部完成后调用 `complete_frame()`。本地调度支持跳过已提交帧，并按原始起始帧判断首帧逻辑。根目录训练函数没有这些 hook。

**快照组成。** `format=DualRep_Dual-stage1-joints`、`version=1` 的 `latest.pt` 至少包括：

| 状态 | 保存内容 | 恢复用途 |
| --- | --- | --- |
| 进度 | 当前帧、已完成迭代、帧总迭代数、`in_frame/frame_complete`、完成帧前缀 | 明确下一步是继续当前帧、提交帧结果，还是进入下一帧 |
| GaussianModel | 原 `capture()` 的全部 12 项、kernel_sum/last_frame_points 等附加状态 | 位置/SH/scale/rotation/opacity、active SH degree、空间 LR scale、Adam 及增密统计恢复；支持增密后点数改变 |
| 增密统计 | max_radii2D、xyz_gradient_accum、denom | 防止恢复后增密决策从零统计重新开始 |
| 图约束 | graph 实例中的邻居、权重、上一帧位置/旋转、局部差分和属性参考等 | ARAP 及时间参考不能只靠当前 PLY 推断 |
| 速度预测 | warp 实例的 xyz_velocity、起止帧和步长等 | 下一帧初始化使用恢复前同一份预测 |
| 采样状态 | train/test 相机顺序、当前未消费的 viewpoint stack、Python/NumPy/Torch CPU/CUDA RNG | 防止 Scene 重建时的 shuffle 以及重采样改变后续视角序列 |
| 运行状态 | EMA loss、pipeline/debug、参数签名、代码签名、数据身份、初始化点云 hash、PyTorch 版本 | 恢复日志/调试上下文，拒绝不兼容的继续训练 |
| 已完成产物 | 已提交帧号与 PLY hash、原 motion 目录 | 校验前缀结果，支持复制前缀到新分支，避免误把缺帧视为训练完成 |

模型恢复复用原 `GaussianModel.restore()`。送入它之前，CPU 保存的六组可学习张量重新包装为目标设备上的叶子 `nn.Parameter`；随后按原 opt 重建 optimizer/LR 函数并加载 Adam 状态。原学习率由迭代号计算，恢复游标后继续使用下一次迭代号，不引入新的第一阶段 scheduler 算法。

**帧内恢复顺序。** 控制器先恢复上一帧图/warp 上下文，让 Scene 构造有一致的背景状态；Scene/模型初始化完成后，再恢复当前帧完整模型、optimizer、相机顺序和未消费栈，最后恢复 RNG。从已提交的 `iteration + 1` 继续。若保存点已是本帧最后一次迭代，则不重复 forward/update，只完成 PLY、图与速度的帧提交。原训练中末次迭代的更新条件也保持原样。

**帧完成后的恢复顺序。** PLY、图和速度更新完成才写 `frame_complete`。恢复时跳过此前已提交帧，将 RNG 恢复放在下一帧 Scene 构造之前，让下一帧相机 shuffle 和初始化沿用原随机序列；新帧仍建立自己的 optimizer 与视角栈，符合原 frame-by-frame 逻辑。

**事务与覆盖边界。** checkpoint 先写同目录临时文件，再原子替换 latest；失败时上一个完整快照仍可读。当前尚未提交帧的 PLY 可以在恢复提交时重写；已提交前缀必须通过 hash 校验。目标目录含更晚帧或已有 skins 输出时拒绝原地回退，应使用新 `-m` 分支。归档也区分未完成的分片与已经提交索引的完整归档，后者必须匹配才复用。

**检查范围。** 新增合成测试覆盖帧内模型形状/Adam/增密缓冲恢复、相机栈与 RNG 一致性、帧间图/速度衔接、末迭代仅提交、数据/参数/已完成 PLY 变更拒绝、分支复制、原子保存失败、完整归档复用、wrapper 注入、CLI 别名和 all 模式的恢复调度。测试复用从原类 AST 提取的 `capture()/restore()`，但使用 CPU 合成对象；未执行真实训练函数或 Adam.step。

迁移后实际结果：`python -m DualRep_Dual.tests` 共 40 项通过，包含本地函数保持原算法及根文件恢复检查，语法检查通过。入口参数和 checkpoint 路径保持不变；真实 CUDA 训练及其恢复实验由用户手动完成。


### 9.13 C018：训练恢复基础设施与阶段结果交接

当前训练恢复入口为 `training_resume/dispatch.py::read_resume()`，返回轻量 `ResumeInfo` 和完整 payload；入口读取 stage 后释放 payload，CLI 分发不再比较磁盘格式字符串。`TrainingResume` 提供公共阶段/版本校验和原子保存模板，子类使用明确的阶段上下文。`state_utils.py` 只处理 CPU 快照和 RNG；基础设施不提前导入另一阶段模型，也不初始化 CUDA。

| 层次 | 当前接口 | 职责 |
| --- | --- | --- |
| 训练中断恢复 | `JointTrainingResume`、`SkinTrainingResume` | 模型、优化器、进度及采样/RNG 的恢复；各阶段保持原生命周期 |
| 阶段一轨迹产出 | `build_joint_archive()` | PLY 校验、原子分片、最终索引提交；`existing_archive_policy` 决定已有目标如何处理 |
| 冻结数据读取 | `load_joint_trajectory()`、`FrozenJointTrajectory.verify_integrity()` | 加载索引、校验完整性、有界 CPU 缓存、按帧身份和张量检查 |
| 阶段二输入适用性 | `validate_joint_input()` | 完整性、帧/FPS、SH 布局及冻结属性；不改变 RNG 或写归档 |
| 阶段二恢复来源 | `SkinTrainingResume.validate_state()` | 检查 source_index_hash、配置、位置策略版本和完整训练状态 |

正常 `all` 是训练 joints、构建归档、加载/验证轨迹、初始化新的 skins；已有归档可通过原 `--joints` 启动新实验，无需 `--resume`。恢复 skins 时，两项输入各有职责：joint_trajectory 是冻结数据，resume_checkpoint 是续训状态；缺少或不匹配的归档不会自动触发 stage1 或重建。stage1 恢复完成后，all 模式仍启动新的 skins，不将其 checkpoint 传给 stage2。

归档默认策略为 `error`，拒绝非空已有目标；`reuse_or_rebuild` 在完整索引、配置与源 PLY 匹配时复用原文件，否则完整归档报错；没有提交索引时，从完整源 PLY 重建所属分片，允许重写所属 `.tmp` 文件，但拒绝未知内容，不删除用户文件。它不表示按分片游标续写，也不读取训练 checkpoint。正常新建与 stage1 恢复的调度策略不同，归档函数不自行推断训练状态。

stage1 在帧内 Scene/模型创建后恢复模型、相机栈和 RNG；帧完成时在下一 Scene 创建前恢复 RNG。stage2 先恢复模型、optimizer 和 scheduler，再在可选 LPIPS 创建后恢复 RNG。`SkinTrainingResume.load_model()` 供评估使用，不要求 optimizer/scheduler，也不恢复 RNG；`load_training_model()` 与 `restore_state()` 验证完整训练状态后分步恢复。

**格式与源码签名（C019）。** 当前训练检查点仅接受 `DualRep_Dual-stage1-joints` / `DualRep_Dual-stage2-skins`、version=1；旧名称不提供别名或自动转换。stage1 签名只覆盖当前 20 个源码文件并要求摘要完全匹配；C018 的历史签名映射和 JSON 已删除。参数、数据、初始/已完成 PLY、PyTorch 和 RNG 布局校验保留。冻结 joints 归档仍为 DualRep_Dual-joints，其索引及分片不变。

**兼容转发。** `joints/resume.py` 保留 JointCheckpoint 和保持原返回结构、返回当前新 format 字符串的 read_resume；`joints/storage.py` 将旧 resume 布尔参数显式转换为归档策略；`joints/sequence.py` 保留 JointSequence/verify；`utils/checkpoint.py` 将旧保存/加载 API 惰性转发到 SkinTrainingResume。它们均不保留独立状态实现，运行调用者已经使用新 API。

**验证与限制。** 54 项合成检查中新增 14 项覆盖本次契约；模型和 optimizer 状态使用 CPU 小张量，禁止 Adam.step、真实训练函数和基线训练子进程。对照实施前源码的额外检查确认 stage1 快照除明确改变的代码签名外其余字段/张量一致，stage2 快照字段/张量完全一致且旧文件可重建模型，归档索引字节/分片 hash 一致，9 个状态辅助函数 AST 一致，12 个原项目文件 hash 不变。CUDA 渲染、真实中断恢复、训练收敛、长期 IO 性能与质量仍由用户验证；入口轨迹验证会顺序读取全部目标帧，保留有限缓存与常数级帧驻留。


### 9.14 C019：唯一检查点格式及不兼容切换

`checkpoint_format` 当前只会取 `DualRep_Dual-stage1-joints` 或 `DualRep_Dual-stage2-skins`，统一采用 `DualRep_Dual-{stage}-{representation}`。`resume_stage` 仍独立取 stage1/stage2，负责入口调度；format 负责文件协议识别及 dry-run 的 resume_format 输出。两者用途保持区分。

保存、训练恢复、仅模型评估加载和旧函数转发均使用上述唯一格式集，旧名称直接报错，不先识别再转换。现有文件未被改写；旧格式检查点无法直接加载。stage1 不保留旧源码摘要兼容路径，即使手动改了旧文件的格式标识，代码签名、数据、优化参数等检查仍必须通过。

训练状态 schema 的其余字段和 version=1 沿用现有结构；冻结 joints 归档是独立的数据协议，不随训练 format 改名。完整训练、阶段间结果使用和训练中断恢复的职责划分沿用 C018，CLI 和输出目录不变。

55 项 CPU 合成检查通过；保存的新格式、完整恢复、未知/旧格式拒绝以及不同源码签名拒绝均有检查。未运行真实训练、参数更新或 CUDA 渲染。C018 的对照检查与附件对应其当时源码版本，不能在 C019 环境中直接视为旧 checkpoint 仍可读取的证明。


### 9.15 C020：本地测试包与发布边界

公共 fixture、unittest 入口和测试用例位于 `DualRep_Dual/tests/`。入口保留 Adam.step、真实 skins 训练函数和基线训练子进程的禁止执行保护；从项目根目录使用 `python -m DualRep_Dual.tests`。local_anchor 的现有单文件检查仍归属其策略模块，通过公共包中的 test_local_anchor.py 收集，fixture 导入和 manifest 路径已同步。

真实训练、评估入口和恢复实现不导入该测试包；本次未修改这些源码，测试目录也不参与 stage1 的源码签名计算。发布时省略测试目录不影响训练运行。根目录 AGENTS.md 规定以后测试子目录统一命名 tests；`.gitignore` 显式忽略 /DualRep_Dual/tests/，并保留所有层级 tests 目录的本地忽略约定，不通过强制添加提交它们。

新入口 55 项 CPU 合成测试通过，额外审查测试导入与生产源码依赖、目录忽略状态和用户已有修改。历史日志中的模块路径代表当时版本，当前文档入口和文件链接采用新名称；历史 ZIP、patch 没有改写。


### 9.16 C021：按阶段命名的训练入口与兼容边界

| 对象 | 当前名称 |
| --- | --- |
| joints 整段训练器 | `joints/trainer.py::train_joints()` |
| skins 整段训练器 | `skins/trainer.py::train_skins()` |
| joints 命令构造 | `build_joint_training_command()` |
| joints 初始点云准备 | `prepare_joint_initial_ply()` |
| joints 逐帧训练 | `joints/training_loop.py::train_joint_frame()` |
| joints 日志/评估辅助 | `prepare_joint_output_and_logger()`、`report_joint_training()` |
| 源码签名 | `joint_training_code_signature()` |
| 原始源码与本地函数对应 | `joints/training_provenance.json::local_function_names` |

train_joints 仍检查数据、准备初始点云/恢复来源、构造命令并通过 stage1 包装器启动独立子进程，成功后返回 joints PLY 目录；build_joint_training_command 只生成命令参数。train_skins 仍在当前进程中执行全序列训练；按阶段命名不要求两阶段的执行机制相同。

新配置键为 joints.extra_args；dry-run 输出 joint_training_command；阶段一快照记录 joint_args；运行 manifest 记录 joint_rng_seed；新归档 metadata 使用 joint_training。load_colmap_parser 仍只读加载原项目的纯 COLMAP 解析器，未导入或修改原版训练入口。几何参考字段 baseline_xyz 沿用其原含义。

独立 Python 包路径隔离名称：DualRep_Dual.joints.trainer 与 DualRep_Dual.skins.trainer 是两个模块，复制函数也仅在本地 training_loop.py 中改名。原版 train.py 的 training_joint/training_skin 和共享模型/渲染函数不变。来源 JSON 的原 revision/blob/hash 与 copied_functions 保留，local_function_names 提供本地新名称；测试先还原这些名称再比较原版 AST，避免把命名差异当成算法差异。

本次不引入旧名别名或配置转换。旧 extra-CLI 配置键、之前 stage1 的源码签名、以及旧 skins checkpoint 中使用旧配置键的内嵌配置不自动兼容。format/version 和模型张量布局未变化，也不代表旧状态可以绕过当前参数/来源/代码校验。已有归档不会重写，其 index_hash 保持原样；新建归档的来源元数据采用新键。

56 项 CPU 合成测试通过，原版根训练文件 hash 和命名还原后的优化函数 AST 检查通过；wrapper 使用训练子进程替身，不启动真实训练。测试与本地附件继续由 .gitignore 忽略，未强制加入版本控制。

### 9.17 C022：逐帧训练的显式依赖与作用域

`main()` 中的 joint_graph、warpDQB 和 joint_checkpoint 均为局部对象；train_joint_frame 的关键字参数显式接收它们。graph/warp 无默认值，遗漏调用参数会立即报错；checkpoint 默认 None，直接运行未注入恢复工厂的本地入口时仍可工作。CONSOLE 保留为模块日志对象，不包含训练恢复状态。

main 在初始化随机状态和图/warp 后调用 restore_context，再遍历并跳过已完成帧，各待训练帧传入同一组实例。逐帧函数保留原 Scene 创建、begin_frame、优化和 after_iteration、图更新和 complete_frame 顺序。参数引用仍指向可变对象，因此帧内图更新会供后续帧使用；本次不把它们复制或每帧重建。

`_joint_checkpoint_factory` 仍由 stage1 包装器通过 runpy 的 init_globals 注入，main 仅读取工厂以创建局部控制器；这一启动协议与移除训练状态的 global 声明属于不同职责。父进程启动方式及原版 DuoGS 代码不受影响。

57 项 CPU 合成测试通过；新增检查只编译 main 的 AST 并用替身提供 parser、文件操作、torch 设置及训练调用，不导入 CUDA 训练模块，也不执行帧训练。现有原版对照检查仅规范化明确的适配项，继续约束训练函数体和恢复 hook 边界。生产参数和状态 schema 不变；stage1 受签名源码已变，修改前 checkpoint 不自动接受。具体快照、补丁、日志及保护文件核对见 C022 附件。
