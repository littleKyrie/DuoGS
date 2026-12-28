# DualRep_Dual 开发与改动记录约定

本文件适用于 `DualRep_Dual/` 下的开发，并与根目录 [AGENTS.md](../AGENTS.md) 同时生效。

## 算法与实验调度的边界

本轮 V2 结束后的测试脚本及各版本实验遵循[跨版本实验工程准则](../AGENTS.md#experiment-workflow)。Git worktree、配置快照和队列状态由批处理管理，统一调用本机主仓库的 `.venv`，不加虚拟环境版本检查。训练器只依赖单项任务所需的参数和产物，支持独立启动与断点续训。不要将 Git 版本判断、批处理状态或某次补跑的兼容特例写进算法代码。

后续正式结果遵循[固定输出与原地续训约定](../AGENTS.md#experiment-output)。单项入口使用传入的主仓库 `output/DualRep_Dual/vN/` 下的分组目录，支持在同一目录恢复，不自行拼接时间戳或队列 ID。

## 版本化改动记录与恢复边界

- 变更索引按实验大版本维护于 `plans/DualRep_Dual/experiments_vN/docs/implementation_vN.md`，对应编号为 `VN-Cxxx`（代码/配置/测试里程碑）与 `VN-Dxxx`（独立文档或维护约定变更），与实验方案号、checkpoint `version` 及 Git revision 分开使用。
- **按版本独立记账**　根据当前任务对应的实验版本选择记录文件。新版本的代码与独立文档编号分别从 `VN-C001` 和 `VN-D001` 起，已有记录沿用各自序列。已封存的历史版本不追溯改写。
- **历史归档**　V1 已封存于 [implementation_v1.md](../plans/DualRep_Dual/experiments_v1/docs/implementation_v1.md)（截至 `V1-C026` / `V1-D009`）。
- 开始修改前，先查阅当前版本 `implementation_vN.md` 顶部的改动索引与相关模块说明，确认历史意图、接口依赖和兼容约束。
- **按功能里程碑或验收批次登记一条 `VN-Cxxx`**（中间试错不强求逐次写长文），简要记录日期、意图、涉及文件/函数、loss/梯度或配置影响、checkpoint 兼容性及验证结果；恢复或替代历史功能时保留旧条目并关联新编号。
- 源码恢复**以 Git commit / diff 为主要依据**（不再默认手动打包 `before_sources.zip`）；涉及原始源码 hash 校验的阶段一签名文件时，优先保留既有字节，确需修改须同步说明兼容影响，不为排版放宽恢复校验。
- 原版 DuoGS 根目录源码保持只读不动；需要调整的训练逻辑放在 `DualRep_Dual/` 内副本或适配层，未修改公共库只读复用。
- **文档同步与编号**　文档分工、写作及 `overview_vN.md` 与专项记录的同步遵循[根目录实验文档规范](../AGENTS.md#实验文档的组织写作与维护)。随代码里程碑更新总览沿用该批编号，独立文档或维护规则变更另记 `VN-Dxxx`。

## 代码风格约定

- 遵循四空格缩进、语义空行分组与简短英文注释（**Separate logical blocks with blank lines and add brief English comments where useful.**）；注释重点说明目的、张量形状、单位、坐标系或梯度/设备边界，不逐行复述代码；说明文档继续使用中文。
- 新函数/变量用 `snake_case`，类用 `CamelCase`，数学量可用清晰符号（`R/T/xyz/t/H`）；保留既有 3DGS 兼容接口、配置键、checkpoint 字段与公共命名（本机如存在只读参考目录 `../gaussian-splatting` 可查阅风格，不为风格批量重命名）。
- 保持标准库/第三方/项目内导入分组与必要的惰性导入（尤其 CUDA 与可选依赖）；不设机械行长上限，不引入 Black/Ruff 做全目录自动格式化，由编码与 review 维护可读性。

## 测试与分层验证约定

- 遵循根目录 `AGENTS.md`：通用合成测试与 fixture 放在 `DualRep_Dual/tests/`（`.gitignore` 忽略），本地入口为 `python -m DualRep_Dual.tests`，运行代码不得导入测试包。
- **三层验证**：
  1. **CPU 合成单元测试（每次改动必跑）**：验证数学公式、形状/坐标、边界护栏与恢复兼容，明确区分 mock 与真实路径。
  2. **GPU 极短步冒烟调试（推荐用于 Loss/梯度/CUDA/Relocation 改动）**：在**临时输出目录**运行 **5–50 步**，验证真实前向/反向无 `NaN`/`Inf`、关键梯度非零、显存正常及保存/恢复闭环，测完清理，严禁污染正式 `output/`。
  3. **正式完整训练**：仍由用户手动启动或显式指令触发。

## 训练阶段命名与兼容约定

- 两阶段对外入口统一为 `DualRep_Dual.joints.trainer.train_joints` 与 `DualRep_Dual.skins.trainer.train_skins`；阶段命名使用 `joints` / `skins`，不以 `baseline` 代指 `joints`（`baseline_xyz` 等纯空间参考变量除外）。
- joints 逐帧训练副本位于 `joints/training_loop.py`，来源记录位于 `joints/training_provenance.json`；保留原许可头与真实来源函数名映射。
- 配置、日志和状态元数据使用明确语义命名（如 `joints.extra_args`、`joint_training_command`）；改动持久化 checkpoint 字段时必须明确记录兼容影响，不静默转换用户已有文件。
