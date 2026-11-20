# DualRep_Dual v1 开发与改动记录约定

本文件适用于 `DualRep_Dual/` 下的开发。用户要求后续修改 v1 相关代码时，同时维护 `plans/DualRep_Dual/implementation_v1.md` 开头的改动历史和相应正文。

- 开始修改前，阅读 implementation 文档顶部的“改动记录与功能恢复索引”、相关 `V1-Cxxx` 条目及对应模块说明。确认历史意图、依赖和当前约束。
- 每次 v1 代码、配置或测试变更完成时（包括修复、重构和代码注释修改），在同一任务中追加下一个 `V1-Cxxx`，并更新当前代码版本指针、相关正文、公式、配置/命令示例及 report。记录日期、需求意图、前后行为、文件/函数、loss/梯度与配置影响、状态兼容、验证结果、源码依据及有范围的恢复说明；行为未改变时明确注明。
- 代码修改附带的文档同步归入同一 C 条目；独立文档/维护约定变更用 `V1-Dxxx`。这些编号不是实验 A/A0/B/C 编号、checkpoint schema 或 Git revision。
- 保留历史条目；替代、修复或功能恢复通过新条目关联旧编号。无法确认的旧日期、源码或验证结果明确注明，不补造 commit、测试结果或历史快照。
- 恢复功能前，确认目标编号与需要保留的后续能力，核对策略 manifest、checkpoint/归档签名、构造状态、optimizer 和缓存依赖。按功能范围修改，避免覆盖无关后续改动。恢复也要产生新的 C 条目。
- 原 DuoGS 源码保持原样；需要调整的原训练逻辑放在 DualRep_Dual 内的副本/适配层，未修改的公共库可只读复用。
- 函数内部按参数准备、校验、状态恢复、计算、读写等语义分组，模块之间保留适量空行，并添加简短英文注释说明目的与边界；避免逐行复述代码。Python/YAML 中新增或修改的代码注释、docstring 使用英文，implementation 等说明文档可继续使用中文。纯可读性整理保持 AST 和可执行 token 不变；docstring 的实际翻译需单独核对其运行用途。涉及原始源码 hash 的恢复签名文件时，优先保留既有字节；确需修改时记录兼容影响，不为排版随意放宽恢复校验。
- 用户手动进行真实训练与实验质量验证。执行与改动相称的静态/合成逻辑检查，明确区分 mock、真实执行与未覆盖部分；本地检查不运行训练迭代或参数优化。
- 源码恢复依据必须可核对：已有 commit 写真实 revision，另存 patch/快照则写实际路径和基线；没有留存时如实标明。文档编号、源码 hash 和训练 checkpoint 均不能替代历史源码本身。

## 代码风格约定与适用范围

- 用户指定的 3DGS 源码参考目录为 `E:/3dgs-exp/gaussian-splatting`，重点参考 `train.py`、`scene/gaussian_model.py` 和 `utils/loss_utils.py`。该目录只读，原许可头和已有兼容接口命名保持原样。
- 注释与分组规则为：**Separate logical blocks with blank lines and add brief English comments where useful.** 使用四空格缩进，按训练阶段或数据处理步骤直接组织代码；需要说明时优先解释目的、张量形状、单位、坐标系或梯度/设备边界。顶层函数/类之间通常留两个空行，类方法之间通常留一个空行。
- 新函数和变量优先使用 snake_case，类使用 CamelCase；数学量可使用清楚的 `R/T/xyz/t` 等符号。保留 3DGS 兼容接口、配置键、checkpoint 字段和已有公共名称，不为风格批量重命名。
- 参数较多的调用、构造状态和返回字典按语义分组换行，避免把多个嵌套层级压在一行。保留简单直观的短表达式；换行服务于阅读和公式对应。
- 数学表达式使用清楚的运算符间距，按向量/矩阵或公式步骤排列。新写复杂计算时可使用少量有意义的中间量，并注明非直观的形状或单位；已有计算的纯排版整理保持运算顺序和表达式结构。
- 新增导入按标准库、第三方、项目内模块分组。保持既有导入执行顺序，尤其保留设备和可选依赖相关的惰性导入；只读复用的原代码和阶段一签名文件沿用既有风格。
- 不设强制行长上限，也不按固定字符数机械拆行。由代码语义、参数结构及局部可读性决定是否换行。
- 不引入 Black/Ruff 等自动格式化依赖，不运行全目录自动格式化；由代码撰写和 review 遵守上述约定，继续执行必要的语法、逻辑和兼容性检查。后续确需采用格式工具时单独讨论。

## 测试目录与执行约定

- 遵循[项目测试脚本约定](../AGENTS.md)：测试目录统一命名为 `tests/`。DualRep_Dual 的通用合成测试和 fixture 放在 `DualRep_Dual/tests/`，本地执行入口为 `python -m DualRep_Dual.tests`。
- `DualRep_Dual/tests/` 按用户要求由 `.gitignore` 忽略，不作为发布所需源码提交；真实训练和评估不得导入或依赖它。
- 现有模块拥有的单文件合成检查可继续由本地测试入口收集；以后新建测试子目录同样使用 `tests/`。移动公共 fixture 时同步修改测试引用和模块 manifest，不改动训练算法或检查点签名输入。

## 训练阶段命名

- 两阶段对外训练入口使用对应包中的 `trainer.py`，分别为 `DualRep_Dual.joints.trainer.train_joints` 和 `DualRep_Dual.skins.trainer.train_skins`；阶段命名使用 joints/skins，不以 baseline 代指 joints。
- joints 的逐帧训练实现放在 `joints/training_loop.py`，来源记录放在 `joints/training_provenance.json`。复制代码保留原许可及真实来源函数名，通过 local_function_names 映射到本地阶段函数名。
- 配置、日志和状态元数据使用有实际含义的名称，例如 joints.extra_args、joint_training_command、joint_args；改动持久化字段时明确记录兼容影响，不静默转换用户已有文件。
- `baseline_xyz` 等几何参考量表达空间计算含义，不作为训练阶段名称，不因阶段命名整理而批量替换。
