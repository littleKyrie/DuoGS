# 仓库目录职责与文档分层

- **原版 DuoGS 根目录源码**（`train.py`、`scene/`、`gaussian_renderer/`、`scripts/` 及原有 `utils/` 模块）：保持只读不动；需要调整的训练逻辑放在 `DualRep_Dual/` 副本或适配层。
- **`DualRep_Dual/`**：核心实验代码包；**`utils/`**：跨实验共享工具（修改时遵守对应子目录 `AGENTS.md`）。
- **`plans/DualRep_Dual/`**：[plan.md](plans/DualRep_Dual/plan.md) 为活态研究总纲；全局操作手册（`qualitative_viewer_guide.md`、`video_extraction.md`）放同级目录；各版本文档与脚本统一归入 `experiments_vN/{docs,scripts}/`。
- **`Notes/`**：领域知识科普、评价指标说明与通用工程笔记。

# 项目测试脚本与验证约定

- 新建或重命名的测试脚本目录统一使用 `tests/`，例如 `DualRep_Dual/tests/`；不再使用 `checks/`、`testing/` 等名称作为测试目录。
- 测试用例文件使用 `test_*.py`；测试入口、fixture 和辅助文件可使用 `__main__.py`、`support.py` 等明确名称。
- 测试代码与真实训练入口分离，运行代码不得依赖测试包；测试脚本不应因导入训练模块就启动训练。
- 按用户约定，测试目录保留为本地验证文件并由 `.gitignore` 忽略，不为了提交测试脚本使用强制添加。
- **三层验证边界**：常规改动跑 CPU 合成单测；涉及 Loss、梯度、CUDA 渲染、Relocation 或训练循环时，允许在**临时目录**运行 **5–50 步 GPU 冒烟调试**（测完清理，严禁污染正式 `output/` 或覆盖正式 checkpoint）；正式长耗时训练由用户手动启动或显式指令触发。

# 科研诚信与评测红线

本仓库所有实验设计、代码实现、结果评估与论文分析必须无条件遵守以下红线：

1. **真实溯源，严禁造假**：所有写入文档、表格或回复的定量数据必须可直接复算自磁盘原始产物（`scores.csv`、`depth_metrics.csv`、`summary.json`、训练日志或 checkpoint）；禁止估算、补造缺失条目，禁止编造论文标题、作者、arXiv 号、发表会议或未核实的基线成绩。
2. **异常必报，绝不掩盖**：训练或评测中一旦出现 `NaN`/`Inf`、崩溃、轨迹漂移、不收敛、空前景帧或负结果，必须原样暴露并定位根因；严禁通过 `try/except` 静默跳过、静默过滤异常帧或放宽测试断言来“做绿”结果。
3. **评测口径锁定，禁止刷分**：评估代码与过程必须符合相关研究的通用准则；严禁为了“让指标好看”私自改动分辨率、裁剪区域、背景色、前景阈值或指标公式；不同协议下的外部论文数字不得与本机重跑结果混在同一无标注口径下直接作差。
4. **严格归因与受控变量**：任何横向对比必须透明披露初始化来源（随机点云 vs RoMa/MASt3R）、损失配置（如 LPIPS）、图元预算、relocation 状态与机位划分；绝不把初始化红利或工程技巧归功于核心算法模块。
5. **防数据泄漏与防循环论证**：`heldout` 留出机位严禁以任何形式参与训练、初始化点云生成、场景归一化或阈值调参；3D 几何评价不得仅依赖单一、同源的密集参考模型。
6. **源码隔离与核心变更必测**：原版 DuoGS 根目录源码与基线配置保持只读不动；凡涉及评估指标、3D 投影变换、Loss/梯度或核心数学的改动，必须配有合成数值单元测试并做独立代码审查。

# Skills 协同指针

- 实验设计、基线与消融矩阵、代码审查、训练排错及文献对比优先参照 [plans/DualRep_Dual/plan.md](plans/DualRep_Dual/plan.md) 第 5 节的 Skills 分工（如 `3dgs-experiment-planner`、`3dgs-code-reviewer`、`3dgs-training-debugger`、`research-expert-team`、`codex-collab`、`idea-evaluator`、`3dgs-method-compare`）。
