# V1-C004：可读性整理的源码依据

日期：2026-10-28。该批次只向 26 个 DualRep 模块添加职责/步骤注释和分组空行，保留全部运行语义。

| 文件 | 内容 |
| --- | --- |
| [before_sources.zip](before_sources.zip) | 修改前工作区的 46 个 `DualRep/**/*.py` 文件，保留原始字节及相对路径。 |
| [readability.patch](readability.patch) | 26 个修改模块的真实 unified diff；文本按 LF 表示，源码原换行风格保留。 |
| [manifest.json](manifest.json) | before/after SHA256、AST hash、逐文件是否改动、签名输入校验值及实际检查结果。 |

快照的适用基线是本次整理开始前捕获的工作区内容。它为本批次提供恢复依据，不表示该内容已作为完整 Git commit 提交，也不补齐 C001/C002 的历史中间源码。

全部 46 个文件的 AST 和可执行 token 序列一致，14 个阶段一源码签名输入及根 `train.py` 原样保留。现有 40 项合成检查、语法检查及补丁反向匹配检查通过，未运行训练或参数优化。

恢复时先根据 manifest 选择目标文件，并核对当前文件是否仍匹配其 after SHA256。可以把所需旧文件从快照提取到临时目录进行对比，或先从项目根目录执行以下只读检查：

```powershell
git apply --reverse --check plans/DualRep/changes/V1-C004/readability.patch
```

该命令只验证反向补丁能否匹配，不修改源码。后续已有逻辑变更时，按本批次的注释/排版意图有范围地恢复，避免用整份旧源码覆盖新逻辑。实际恢复仍需按开发约定追加新的 C 条目并执行相应检查。
