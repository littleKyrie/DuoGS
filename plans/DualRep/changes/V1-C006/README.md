# V1-C006：手动风格整理的源码依据

日期：2026-10-28。本批次将原版 3DGS 风格参考写入 AGENTS，并手动整理 20 个模块的参数、状态字典、返回值、公式间距与少量步骤分组。不设强制行长，不引入自动格式化依赖。

| 文件 | 内容 |
| --- | --- |
| [before_sources.zip](before_sources.zip) | 修改前的 46 个 Python 文件、3 个 YAML 配置及 AGENTS，共 50 个文件的原始字节。 |
| [manual_style.patch](manual_style.patch) | 源码空白/换行/注释及 AGENTS 约定更新的真实 unified diff，按 LF 表示。 |
| [manifest.json](manifest.json) | 逐文件 before/after 校验值、AST、签名输入和实际检查结果。 |

快照适用基线是整理前捕获的 V1-C005 工作区。历史 C004/C005 附件继续保留，编号本身不等于 Git commit。

46 个 Python 文件的 AST 和可执行 token 序列保持一致，14 个阶段一签名输入与根 `train.py` 原样保留。现有 40 项合成检查及语法检查通过；未新增测试函数、formatter 依赖或训练参数更新。

恢复时先按 manifest 核对目标文件的 after hash，或从项目根目录执行只读反向匹配检查：

```powershell
git apply --reverse --check plans/DualRep/changes/V1-C006/manual_style.patch
```

检查命令不修改源码。若目标文件已有后续逻辑变化，按本次排版意图有范围合并，并同步核对 AGENTS；实际恢复另记新的 C 编号。
