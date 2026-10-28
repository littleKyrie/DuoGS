# V1-C005：英文注释与风格约定的源码依据

日期：2026-10-28。本批次将 26 个模块中的 147 条中文代码注释改为英文，保留全部空行分组、docstring 和运行语义；同步更新 AGENTS 与 implementation 的风格说明。

| 文件 | 内容 |
| --- | --- |
| [before_sources.zip](before_sources.zip) | 本次修改前的 46 个 Python 文件、3 个 YAML 配置和 `DualRep/AGENTS.md`，共 50 个文件的原始字节。 |
| [english_comments.patch](english_comments.patch) | Python 注释翻译及 AGENTS 约定更新的真实 unified diff，按 LF 表示。 |
| [manifest.json](manifest.json) | before/after 文件及 AST 校验值、源码签名、原版风格参考文件和实际验证结果。 |

快照适用于本次修改前捕获的 V1-C004 工作区内容，不代表该内容已有完整 Git commit。C004 的快照与补丁继续独立保留。

46 个 Python 文件的 AST 和可执行 token 序列一致；14 个阶段一源码签名输入及根 `train.py` 原样保留。现有 40 项合成检查及语法检查通过，未运行训练或参数优化。原版 `E:/3dgs-exp/gaussian-splatting` 仅作为只读风格参考。

恢复时按 manifest 选择目标文件并核对当前 after hash。可先从项目根目录执行只读匹配检查：

```powershell
git apply --reverse --check plans/DualRep/changes/V1-C005/english_comments.patch
```

恢复旧注释语言时同时核对 AGENTS 中当前生效的英文约定；已经存在后续逻辑改动时，按注释意图有范围合并，避免整文件覆盖。实际恢复仍登记新的 C 编号并执行相应检查。
