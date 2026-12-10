# 3DGS / 4DGS 论文中的 3D 几何评价指标指南

> 本文档面向熟悉 2D NVS 指标（PSNR / SSIM / LPIPS）、需要进一步评估与论证 **3D 几何重建质量**（尤其是稀疏多视角动态 3DGS 场景）的研究工作，系统整理学术界常用 3D 几何指标的定位、数学公式、计算流程、常见陷阱及本项目 [eval_v1_geometry.py](../plans/DualRep_Dual/experiments_v1/scripts/eval_v1_geometry.py) 的实现对应。

---

## 1. 为什么 3DGS / 4DGS 论文不能只看 2D NVS 指标？

在稀疏视角（如 4–8 视角）动态重建中，仅靠留出视角的 PSNR / SSIM / LPIPS 存在明显的**几何盲区**：

1. **多视角过拟合与“视角相关假象”**：3DGS 拥有高阶球谐函数（SH）和各向异性半透明高斯，优化器可以通过在不同视角方向上拟合不同颜色、或在空气中堆叠大体积半透明雾球来凑出不错的 2D 渲染图，但底层 3D 表面其实深度错乱、悬空漂浮。
2. **背景占比稀释前景退化**：白底或大背景场景下，全图 PSNR 很容易被大片纯色背景抬高，局部身体破损、手-物错位会被平均掉。
3. **审稿人高频质疑**：若方法宣称“提升了稀疏视角下的 3D 几何/结构表达”，但实验表里只有 PSNR/SSIM/LPIPS（甚至只放了 Silhouette IoU），审稿人通常会直接质疑 **“仅凭 2D 指标无法证明 3D 几何准确，可能只是外观拟合更好”**。

### 学术界常用程度与本课题指标分级

| 指标类别 | 具体指标 | 学术界定位与代表工作 | 依赖条件 | 本项目 V1 使用情况 |
| :--- | :--- | :--- | :--- | :--- |
| **图像域几何代理** | Silhouette IoU（拆 Precision / Recall） | **通用基础指标**（NeuS、HumanNeRF、3DGS-Avatar、DualGS） | 仅需留出视角前景掩码 | 已使用（[actor4_bass_v1.py](../plans/DualRep_Dual/experiments_v1/scripts/actor4_bass_v1.py)） |
| **无参考多视角深度一致性** | 跨视角重投影深度误差（Median / P90 / `<1 cm` / `<2 cm` 内点率） | **顶会高频标准指标**（MVSNet、COLMAP、2DGS、GOF、PGSR、FSGS、SparseGS） | **零真值依赖**，仅需标定留出相机 | 已使用（`Reproj med/P90`, `<1/<2 cm`） |
| **抗遮挡 & 浮影诊断项** | `Best-2 med`、`Front > 2 cm`（自由空间违例）、`Ghost %` | **基于标准 MVS 几何一致性的细化诊断指标**（与 TSDF Free-Space Violation、MVS 几何可见性检查同源） | 零真值依赖 | 已使用（专治自遮挡干扰与单视角飞点） |
| **绝对深度误差（相对参考深度）** | 逐像素深度 MAE / Median / P90 / 阈值内点率 + 覆盖率 | **顶会标准深度评测口径**（ScanNet、DTU、DyCheck、4DGS、D-3DGS） | 需真实深度图（RGB-D/LiDAR）或密集多视角伪真值深度 | 已使用（采用**跨架构密集共识** `DualGS ∩ FTGS++` 消除同源偏置） |
| **3D 网格/点云标准指标** | Chamfer Distance（CD）、F-Score、Normal Consistency（NC） | **有 3D 扫描真值时的黄金标准**（DTU、Tanks & Temples、2DGS、SuGaR、4D-Dress） | 需高精度 GT Mesh/扫描点云（Actor4 Bass 暂无 GT 扫描） | 留作未来公开带 GT Mesh 数据集评测 |

> **论文写作建议**：在没有真实 3D 激光扫描真值的动态多相机舞台数据集（如 Actor4 Bass、Neural3DV）上，采用 **“2D 轮廓 IoU（Prec/Rec） + 无参考多视角深度重投影一致性 + 跨架构密集深度共识参考”** 三层组合，是目前 3DGS/4DGS 论文中最具说服力且能直接防住“循环论证”质疑的严谨方案。

---

## 2. 前提：如何从 3DGS 渲染期望深度图与前景掩码？

给定标定相机 $u$ 与当前帧高斯集合 $\{\mu_i, \Sigma_i, o_i\}$，记第 $i$ 个高斯中心在相机坐标系下的深度为 $z_i = (\mathbf{R}_u \mu_i + \mathbf{t}_u)_z$。光栅化器按深度从前到后排序混合，像素 $(x, y)$ 处的累计透射率权重为 $w_i = T_i \alpha_i$（其中 $T_i = \prod_{j < i}(1 - \alpha_j)$），累计不透明度（alpha）为：

$$A_u(x, y) = \sum_i T_i \alpha_i \in [0, 1]$$

### 2.1 期望深度（Expected Depth）与归一化
若直接将 $z_i$ 作为颜色渲染，背景未被完全遮挡处（$A_u < 1$）会被背景 `0` 拉低，因此必须除以 $A_u$ 得到**归一化期望深度**：

$$D_u(x, y) = \frac{\sum_i T_i \alpha_i z_i}{\sum_i T_i \alpha_i}$$

**单次光栅化技巧**（[eval_v1_geometry.py:269-276](../plans/DualRep_Dual/experiments_v1/scripts/eval_v1_geometry.py)）：将预计算颜色设为 3 通道 `override_color = [z_i / Z_max, 1.0, 0.0]`、背景设为纯黑 `[0, 0, 0]`，单次前向渲染即可同时获得：
- 通道 0：$\sum_i T_i \alpha_i (z_i / Z_{\max})$；
- 通道 1：$\sum_i T_i \alpha_i = A_u$（与白黑底差分法 $1 - \text{mean}(I_{\text{white}} - I_{\text{black}})$ 误差 `< 1e-6`）；
- 前景掩码：$\mathcal{F}_u = \{(x, y) \mid A_u(x, y) \ge 0.5\}$；前景期望深度：$D_u = (\text{ch}_0 / \max(A_u, 10^{-6})) \cdot Z_{\max}$。

> **概念区分（期望深度 vs 中位深度 Median Depth）**：2DGS / GOF 等曲面重建论文有时也使用“中位深度”（累计透射率 $T_i$ 首次跌破 `0.5` 时的高斯深度），它对半透明厚壳的“内表/外表混合”更敏感；而期望深度可直接通过标准 3DGS 光栅化器 `override_color` 零改动渲染，对所有方法（DualGS / DualRep / FTGS++）完全同口径。只要所有对比方法使用同一定义，横向比较完全公平。

### 2.2 关键实现陷阱：边缘双线性插值必须用“Alpha 预乘深度”
当把像素重投影到邻近视角 $v$ 的亚像素坐标 $(x_v, y_v)$ 时，若直接对 `(depth_v, alpha_v)` 做双线性插值，由于背景像素 `depth_v = 0`，凡是落在前景轮廓边缘的亚像素点，只要 `sample_alpha >= 0.5`，其插值深度就会被相邻背景的 `0.0 m` 拉偏高达 50%（产生数十厘米假误差）。

**正确做法**（`sample_view`）：对 **alpha 预乘深度** `(D_v · A_v, A_v)` 做 `grid_sample(..., align_corners=False)`，再相除：

$$\hat{D}_v = \frac{\text{interp}(D_v \cdot A_v)}{\max(\text{interp}(A_v), 10^{-6})}$$

这样背景像素（$A_v = 0$）对深度插值的权重严格为 0，轮廓边缘几何误差保持精确为 0。

---

## 3. 第一类：无参考多视角 3D 自洽性指标

**核心思想**：如果模型重建出的是真实一致的 3D 刚体/人体表面，那么从留出视角 $u$ 看到的每个前景像素，按深度 $D_u$ 反投影回 3D 世界坐标后，再重投影到邻近留出视角 $v$ 中，其理论深度 $z_{u \to v}$ 应当等于视角 $v$ 自己渲染出来的深度 $\hat{D}_v$。

### 3.1 数学步骤
对每个留出相机 $u$，选取环绕视角夹角最近的 $K = 2$ 个留出邻近相机 $v \in \mathcal{N}_2(u)$：

1. **像素中心 → NDC → 3D 世界坐标（反投影）**：
   $$\text{ndc}_x = \frac{2(x + 0.5)}{W_u} - 1, \quad \text{ndc}_y = \frac{2(y + 0.5)}{H_u} - 1$$
   $$\mathbf{p}_{\text{cam}} = \begin{bmatrix} \text{ndc}_x \tan(\text{FoV}_x/2)\, D_u & \text{ndc}_y \tan(\text{FoV}_y/2)\, D_u & D_u & 1 \end{bmatrix}, \quad \mathbf{p}_{\text{world}} = \mathbf{p}_{\text{cam}} \mathbf{M}_{u}^{-1}$$
   其中 $\mathbf{M}_u$ 为 3DGS 行向量约定的 `world_view_transform`。
2. **重投影到邻近相机 $v$**：
   $$\mathbf{p}_{\text{cam},v} = \mathbf{p}_{\text{world}} \mathbf{M}_v \implies z_{u \to v} = (\mathbf{p}_{\text{cam},v})_z, \quad \text{ndc}_v = \frac{(\mathbf{p}_{\text{world}} \mathbf{P}_v)_{xy}}{(\mathbf{p}_{\text{world}} \mathbf{P}_v)_w}$$
   其中 $\mathbf{P}_v$ 为 `full_proj_transform`。对满足 $|\text{ndc}_v| \le 1$ 且 $z_{u \to v} > 0$ 的画面内投影，按 2.2 节采样 $(\hat{D}_v, \hat{A}_v)$，定义有符号深度差：
   $$\Delta_{u \to v} = z_{u \to v} - \hat{D}_v$$

### 3.2 各具体指标定义与解读

| 指标 | 定义公式（在前景像素 $\mathcal{F}_u$ 上） | 方向 | 物理含义与注意事项 |
| :--- | :--- | :---: | :--- |
| **`Reproj med / P90 (cm)`** | 合并两近邻中所有共视像素（$\hat{A}_v \ge 0.5$）的 $|\Delta_{u \to v}|$，取中位数与 90 分位 | ↓ | 衡量整体多视角一致精度。**注意**：相邻视角间存在真实自遮挡（如手臂挡躯干，此时 $z_{u \to v} > \hat{D}_v$），会导致即使 71 视角密集模型 `P90` 也在 ~15 cm 左右，因此**不能孤立用 `P90` 判好坏**。 |
| **`Reproj <1 / <2 cm (%)`** | 共视像素中 $|\Delta_{u \to v}| < 1\text{ cm}$ 与 $< 2\text{ cm}$ 的比例 | ↑ | 高精度多视角一致表面占比。 |
| **`Best-2 med (cm)`** | 对每个源前景像素先取两近邻有效误差的最小值 $\min_{v \in \mathcal{N}_2(u)} |\Delta_{u \to v}|$，再求中位数 | ↓ | **抗单侧自遮挡核心指标**。环绕机位中单侧被手臂/物体遮挡时另一侧通常可见；若是视角相关假象或厚雾球，两侧都对不上，误差仍大。 |
| **`Front > 2 cm (%)`** | 画面内投影中满足 $\hat{A}_v \ge 0.5$ 且 $z_{u \to v} < \hat{D}_v - 2\text{ cm}$ 的比例 | ↓ | **零自遮挡歧义的自由空间穿透违例率**。真实遮挡只会导致 $z_{u \to v} > \hat{D}_v$，绝不会让实体点悬在邻近视角真实表面“前方空气”中。专抓半透明厚壳、深度漂移与浮云。 |
| **`Ghost (%)`** | 画面内投影中满足 $\hat{A}_v < 0.5$（投到邻近视角透明背景）的比例 | ↓ | **单视角浮影率**。视角 $u$ 看见前景物体、换到邻近视角 $v$ 同一 3D 位置却空无一物，直接定量暴露 floaters 与轮廓外溢毛刺。 |

---

## 4. 第二类：绝对 3D 表面精度指标（跨架构密集参考）

### 4.1 为什么必须用“跨架构共识”而不是单一同源密集模型？
无参考指标衡量的是“自洽性”，但理论上**一个平滑变形但整体偏离真值 5 cm 的气球也能自洽**。因此需要对照参考深度测绝对位置精度。

在没有 3D 扫描真值时，若仅用 71 视角 `joints_dense` 或 `DualGS dense` 做参考，审稿人会质疑**同源循环论证（Circularity）**——即与 `DualGS` 共享相似正则/结构的方法天然更接近 `DualGS dense`。

**解决方案（跨架构密集共识）**：
1. 同时渲染两套完全异构的 71 视角密集模型深度图：$D_u^{\text{DualGS}}$ 与 $D_u^{\text{FTGS++}}$；
2. 先验证二者的**交叉一致性**（本项目实测：中位差仅 `0.67 cm`，`< 2 cm` 内点率 `85.82%`），证明两套不同架构在密集观测下收敛到了几乎相同的真实 3D 表面；
3. 定义高可信共识前景与共识伪真值深度：
   $$\mathcal{M}_{\text{cons}} = \mathcal{F}^{\text{DualGS}} \cap \mathcal{F}^{\text{FTGS++}} \cap \{|D^{\text{DualGS}} - D^{\text{FTGS++}}| < 1\text{ cm}\}, \quad D_{\text{cons}} = \frac{1}{2}(D^{\text{DualGS}} + D^{\text{FTGS++}})$$

### 4.2 各具体指标定义
- **`vs DuoGS / FTGS++ med (cm)` ↓**：在 $\mathcal{F}_{\text{model}} \cap \mathcal{F}_{\text{ref}}$ 上计算 $|D_{\text{model}} - D_{\text{ref}}|$ 的中位数，分别列出两套异构参考以排除架构偏置。
- **`vs 共识 med / P90 (cm)` ↓**：在 $\mathcal{F}_{\text{model}} \cap \mathcal{M}_{\text{cons}}$ 上计算 $|D_{\text{model}} - D_{\text{cons}}|$ 的中位数与 90 分位，是最中立的绝对 3D 深度误差。
- **`共识覆盖率 (%)` ↑**（`cons_cov_pct`）：
  $$\text{Cov} = \frac{|\mathcal{F}_{\text{model}} \cap \mathcal{M}_{\text{cons}}|}{|\mathcal{M}_{\text{cons}}|} \times 100\%$$
  必须与 `vs 共识` 成对汇报，防止模型通过“丢掉难重建的手臂/琴颈、只保留躯干中心”虚刷低深度误差。

---

## 5. 第三类：辅助图像几何代理 & 未来公开数据集标准指标

### 5.1 轮廓 IoU 拆分（`Sil_Prec` 与 `Sil_Rec`）
给定预测前景 $\mathcal{F}_{\text{pred}}$ 与真值前景 $\mathcal{F}_{\text{gt}}$：
$$\text{IoU} = \frac{|\mathcal{F}_{\text{pred}} \cap \mathcal{F}_{\text{gt}}|}{|\mathcal{F}_{\text{pred}} \cup \mathcal{F}_{\text{gt}}|}, \quad \text{Prec} = \frac{|\mathcal{F}_{\text{pred}} \cap \mathcal{F}_{\text{gt}}|}{|\mathcal{F}_{\text{pred}}|}, \quad \text{Rec} = \frac{|\mathcal{F}_{\text{pred}} \cap \mathcal{F}_{\text{gt}}|}{|\mathcal{F}_{\text{gt}}|}$$
- **`Sil_Prec` 低** $\Rightarrow$ 背景漂浮物/轮廓膨胀多；
- **`Sil_Rec` 低** $\Rightarrow$ 主体空洞/肢体缺损多。
- 单独一个 IoU 容易混淆两类错误，拆报 `Prec / Rec` 可精准定位问题。

### 5.2 有真实 3D 网格/点云时的黄金标准（未来拓展参考）
若后续在带 GT Mesh/扫描的公开数据集（如 4D-Dress、DTU、Replica、ScanNet）上实验，通常配合 TSDF 融合导出网格后报告：
- **双向 Chamfer Distance（CD，mm/cm ↓）**：预测点云 $P$ 到真值点云 $G$ 的最近邻平均距离（Accuracy）与 $G$ 到 $P$ 的最近邻平均距离（Completeness）之和（或均值）。
- **F-Score（@ $\tau$，% ↑）**：Accuracy 与 Completeness 在距离阈值 $\tau$（如 `1 cm` / `2 cm`）内点率的调和平均。
- **Normal Consistency（NC ↑）**：对应最近表面点的法向量余弦相似度均值，衡量表面平滑与局部朝向质量。

---

## 6. 论文写作与汇报避坑清单

1. **参考行必须标注 `(ref)`**：参与构造共识深度的密集模型（`duogs`、`ftgspp_dense`）相对共识的误差恒为二者分歧的一半，在主表中必须标明 `(ref)`，不与非参考模型直接横向比大小。
2. **报告有效样本数与覆盖率**：若某稀疏模型在部分帧崩溃为空白，简单对非空帧求平均会给出虚假的高分；必须确认并注明全量有效样本（如 `420/420`）及 `共识覆盖率`。
3. **定性深度图与误差热力图不可少**：定量表容易隐藏局部飞点（如 `ring8` 的 `cam 0` 左上角碎片），论文图必须配同色标期望深度图 + 固定厘米色标（如 `0–5+ cm`）绝对误差图，让审稿人一眼看出误差分布差异。
4. **把“深度精度”和“多视角一致性”分开叙述**：
   - `Best-2` / `Front > 2 cm` / `Ghost %` 说明**表面是否真正 3D 多视角自洽、少浮影**；
   - `vs 共识` 说明**表面 3D 绝对位置准不准**；
   - 两者结合，才能完整解释为什么某方法 2D PSNR 高但浮影多、或一致性好但受限于一阶段偏移。

---

## 7. 本项目代码实现速查（[eval_v1_geometry.py](../plans/DualRep_Dual/experiments_v1/scripts/eval_v1_geometry.py)）

| 功能 | 对应函数 | 说明 |
| :--- | :--- | :--- |
| 单通道深度与 alpha 渲染 | `render_depth()` | 使用 `separate_sh=False` 与 `override_color=[z/20, 1, 0]` |
| 反投影与重投影 | `unproject_pixels()` / `reproject_points()` | 精确匹配 3DGS NDC `(2*(uv+0.5)/size - 1)` |
| 抗边缘混零插值 | `sample_view()` | 对 `(depth * alpha, alpha)` 双线性插值再归一化 |
| 最近邻相机匹配 | `angular_neighbors()` | 由相机光轴最小二乘交点定场景中心，固定选取 $K=2$ 最近邻 |
| 无参考一致性计算 | `reprojection_metrics()` | 计算 `Reproj`、`Best-2`、`Front > 2 cm`、`Ghost %` |
| 跨架构共识与参考评测 | `consensus_reference()` / `reference_metrics()` | 计算 `DuoGS ∩ FTGS++` 共识及 `vs DuoGS / FTGS++ / 共识` 与覆盖率 |
