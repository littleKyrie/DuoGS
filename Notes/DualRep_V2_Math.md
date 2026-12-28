# DualRep_Dual V2 数学原理与推导笔记

> 本文对照 2026-12-18 版 `method_v2.md`（含 **V2-D002** 双滤波 / 单视角门 / 替换正则与 **V2-D004** 开发状态说明）及 `experiments_v2.md` 编写。文中以 **定义**、**假设**、**推导**、**命题**、**设计** 与 **注记** 严格区分公式来源与前提边界。V2 尚待完整实验验证。

## 符号约定

向量默认为列向量，内积记为 $a^\top b$，欧氏范数记为 $\lVert a \rVert = \sqrt{a^\top a}$，$d$ 阶单位矩阵记为 $I_d$（维数明确时简记 $I$）。Part A 与 Part B 各自锁定符号体系，互不冲突：

| 所属部分 | 符号 | 维数 / 类型 | 严格定义 |
| :--- | :--- | :---: | :--- |
| **Part A** | $s_i$（批量记 $S$） | 输入特征 | 第 $i$ 个样本的输入特征（为与 Part B 的三维坐标 $x$ 区分，统一记作 $s_i$） |
| **Part A** | $\theta$（一维记 $w$） | $\mathbb{R}^d$ | 模型参数向量；$\theta^*$（$w^*$）为理想最优参数，$\hat{\theta}$（$\hat{w}$）为估计值 |
| **Part A** | $\hat{y}_i = f(s_i; \theta)$ | 确定量 | 模型在输入 $s_i$ 与参数 $\theta$ 下的预测输出；批量预测记 $\hat{y}(\theta) = f(S; \theta) \in \mathbb{R}^m$ |
| **Part A** | $Y_i$（批量记 $Y$） | 随机变量 | 采样前的观测生成模型 $Y_i = f(s_i; \theta^*) + \epsilon_i$，用于定义分布、期望与方差 |
| **Part A** | $y_i$（批量记 $y$） | 确定实数 | $Y_i$ 的一次具体实现（数据集观测标签），用于构造似然函数与经验损失 |
| **Part A** | $\epsilon_i$（批量记 $\epsilon$） | 随机变量 | 不可约观测噪声，满足 $\mathbb{E}[\epsilon] = 0$，一维方差 $\sigma_i^2$，多维协方差 $V$ |
| **Part A** | $e = \hat{y}(\theta) - y$ | $\mathbb{R}^m$ | 带符号训练残差向量；模型雅可比记 $J = \frac{\partial f(S; \theta)}{\partial \theta} \in \mathbb{R}^{m \times d}$ |
| **Part B** | $x \in \mathbb{R}^3$ | 三维坐标 | 关节点（Joint）或皮肤高斯（Skin）的三维位置；下标 $v$ 指机位，$t$ 指帧，$i$ 指原语 |
| **Part B** | $c_v,\; d_v,\; u_v,\; P_v$ | 几何量 | 机位 $v$ 的光心、距离 $d_v = \lVert x - c_v \rVert$、单位视线 $u_v = (x - c_v)/d_v$ 与正交投影 $P_v = I_3 - u_v u_v^\top$ |
| **Part B** | $H^{\mathrm{geom}},\; M,\; F,\; W$ | $\mathbb{R}^{3 \times 3}$ | 几何观测矩阵 $H^{\mathrm{geom}} = \sum_v w_v P_v$、归一化矩阵 $M = H^{\mathrm{geom}}/S$、方向滤波 $F$ 与弱子空间算子 $W = I_3 - F$ |

---

# Part A｜数理基础：随机误差、统计估计与二阶信息几何

## 1　随机误差、偏差—方差分解与协方差结构

### 1.1 随机变量、期望、方差与均方误差分解

**定义 1.1（期望与方差）**　设随机变量 $\epsilon$ 具有有限二阶矩，其期望（均值）与方差分别定义为：

$$
\mu = \mathbb{E}[\epsilon], \qquad \operatorname{Var}(\epsilon) = \mathbb{E}\!\left[(\epsilon - \mu)^2\right] = \mathbb{E}[\epsilon^2] - \mu^2, \qquad \sigma = \sqrt{\operatorname{Var}(\epsilon)}.
$$

**推导（偏差—方差分解）**　考虑由输入 $s$ 与参数 $w$ 确定的标量模型 $\hat{y} = f(s; w)$，设真实观测生成过程为 $Y = f(s; w^*) + \epsilon$，其中 $\mathbb{E}[\epsilon] = 0$、$\operatorname{Var}(\epsilon) = \sigma^2$。对任意固定预测值 $\hat{y}$，记预测误差为 $\epsilon' = Y - \hat{y} = \epsilon + b$，其中系统偏差 $b = f(s; w^*) - \hat{y}$ 为确定常数。则 $\mathbb{E}[\epsilon'] = b$，且：

$$
\begin{aligned}
\operatorname{Var}(\epsilon') &= \mathbb{E}\!\left[(\epsilon' - \mathbb{E}[\epsilon'])^2\right] = \mathbb{E}[\epsilon^2] = \operatorname{Var}(\epsilon), \\
\mathbb{E}[\epsilon'^2] &= \mathbb{E}\!\left[(\epsilon + b)^2\right] = \mathbb{E}[\epsilon^2] + 2b\,\mathbb{E}[\epsilon] + b^2 = \underbrace{\operatorname{Var}(\epsilon')}_{\text{方差项}} + \underbrace{b^2}_{\text{偏差平方项}}.
\end{aligned}
$$

**注记**　由上式可见，系统平移 $b$ 不改变方差 $\operatorname{Var}(\epsilon')$，但直接增加均方误差 $\mathbb{E}[\epsilon'^2]$。因此，低方差仅反映估计量的集中程度，并不蕴含低偏差；统计建模中，模型容量不足或结构假设错配导致高偏差，而数据稀疏或自由度过剩导致参数估计 $\hat{\theta}$ 在不同抽样下呈现高方差。

### 1.2 协方差矩阵、谱分解与方向二次型

**定义 1.2（协方差矩阵）**　设 $\delta \in \mathbb{R}^d$ 为多维随机误差向量（例如多输出观测噪声 $\epsilon$，或参数估计误差 $\hat{\theta} - \theta^*$），记均值 $\mu = \mathbb{E}[\delta]$ 及零均值偏差 $\Delta = \delta - \mu$。协方差矩阵定义为：

$$
\Sigma = \operatorname{Cov}(\delta) = \mathbb{E}\!\left[\Delta \Delta^\top\right] \in \mathbb{R}^{d \times d}, \qquad \Sigma_{jk} = \mathbb{E}[\Delta_j \Delta_k].
$$

主对角元素 $\Sigma_{kk} = \operatorname{Var}(\delta_k) \ge 0$ 度量各坐标分量自身的方差；非对角元素 $\Sigma_{jk}$ 度量分量 $j, k$ 的二阶线性相关性（同向偏移为正，反向偏移为负，线性不相关为零）。

**命题 1.1（对称半正定性与方向方差）**　对任意向量 $a \in \mathbb{R}^d$，标量投影 $a^\top \delta$ 的精确一维方差满足：

$$
\operatorname{Var}(a^\top \delta) = \mathbb{E}\!\left[(a^\top \Delta)^2\right] = \mathbb{E}\!\left[(a^\top \Delta)(a^\top \Delta)^\top\right] = a^\top \mathbb{E}[\Delta \Delta^\top] a = a^\top \Sigma a \ge 0.
$$

由于上式对一切 $a \in \mathbb{R}^d$ 成立且 $\Sigma^\top = \Sigma$，故 $\Sigma$ 恒为实对称半正定矩阵（$\Sigma \succeq 0$）。该结论仅依赖期望的线性性与二阶矩存在，**不依赖高斯分布假设**。

**推导（谱分解与非对角项的几何作用）**　由实对称矩阵的谱定理，存在正交矩阵 $R \in O(d)$（满足 $R^\top R = I_d$）及非负对角矩阵 $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$（$\lambda_1 \ge \dots \ge \lambda_d \ge 0$），使得：

$$
\Sigma = R \Lambda R^\top = \sum_{k=1}^{d} \lambda_k r_k r_k^\top,
$$

其中 $r_k$ 为 $R$ 的第 $k$ 列（单位特征向量）。

1. **满秩与旋转效应**：当 $\Sigma \succ 0$ 时，二次型等值面 $\Delta^\top \Sigma^{-1} \Delta = 1$ 为中心在原点的 $d$ 维椭球，半轴长为 $\sqrt{\lambda_k}$，主轴方向为 $r_k$。在二维情形下，令 $R(\theta_{\mathrm{rot}}) = \begin{bmatrix}\cos\theta_{\mathrm{rot}} & -\sin\theta_{\mathrm{rot}} \\ \sin\theta_{\mathrm{rot}} & \cos\theta_{\mathrm{rot}}\end{bmatrix}$，直接展开得：

   $$
   \Sigma = R(\theta_{\mathrm{rot}}) \operatorname{diag}(\lambda_1, \lambda_2) R(\theta_{\mathrm{rot}})^\top = \begin{bmatrix}
   \lambda_1 \cos^2\theta_{\mathrm{rot}} + \lambda_2 \sin^2\theta_{\mathrm{rot}} & \frac{\lambda_1 - \lambda_2}{2}\sin(2\theta_{\mathrm{rot}}) \\
   \frac{\lambda_1 - \lambda_2}{2}\sin(2\theta_{\mathrm{rot}}) & \lambda_1 \sin^2\theta_{\mathrm{rot}} + \lambda_2 \cos^2\theta_{\mathrm{rot}}
   \end{bmatrix}.
   $$

   由此可知，非对角元 $\Sigma_{12} = \frac{\lambda_1 - \lambda_2}{2}\sin(2\theta_{\mathrm{rot}})$ 为零当且仅当各向同性（$\lambda_1 = \lambda_2$）或主轴与坐标轴对齐（$\theta_{\mathrm{rot}} \in \{0, \pi/2\}$）。当 $\lambda_1 \neq \lambda_2$ 且主轴倾斜时，$\Sigma_{12} \neq 0$，交叉项使椭球相对坐标轴旋转。
2. **退化情形**：当 $\operatorname{rank}(\Sigma) = r < d$ 时，有 $d - r$ 个特征值为零，协方差结构退化为 $r$ 维子空间上的低维椭球（如三维中 $r=2$ 为平面椭圆，$r=1$ 为线段）。
3. **最大熵注记**：$\Sigma$ 的几何椭球结构对任意有限方差分布均成立；在仅知均值 $\mu$ 与协方差 $\Sigma$ 的约束下，使微分熵最大的分布为多元高斯分布 $\mathcal{N}(\mu, \Sigma)$，此时其等密度面精确对应 $\Delta^\top \Sigma^{-1} \Delta = c$。对多峰、重尾或非线性流形分布，协方差椭球仅刻画二阶统计外框。

**推导（方向二次型的坐标展开与谱极值）**　设 $a \in \mathbb{R}^d$ 为单位向量（$\lVert a \rVert = 1$）：

1. **原坐标系展开（二维情形）**：记 $\Sigma = \begin{bmatrix}\sigma_1^2 & \sigma_{12} \\ \sigma_{12} & \sigma_2^2\end{bmatrix}$，$a = (a_1, a_2)^\top$（$a_1^2 + a_2^2 = 1$），则：

   $$
   a^\top \Sigma a = a_1^2 \sigma_1^2 + 2 a_1 a_2 \sigma_{12} + a_2^2 \sigma_2^2.
   $$

   沿标准基 $e_1 = (1,0)^\top$ 或 $e_2 = (0,1)^\top$ 时交叉项为零，仅读出对角元 $\sigma_1^2, \sigma_2^2$；沿对角方向 $a_{\pm} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ 时得 $\frac{\sigma_1^2 + \sigma_2^2}{2} \pm \sigma_{12}$。可见仅凭对角元素无法识别斜轴上的方差放大或退化（如 $\sigma_1^2 = \sigma_2^2 = \sigma_{12}$ 时，$a_-^\top \Sigma a_- = 0$）。
2. **特征基展开（一般 $d$ 维情形）**：令 $c = R^\top a = (c_1, \dots, c_d)^\top$，其中 $c_k = r_k^\top a$。由于 $R$ 为正交矩阵，$\sum_{k=1}^{d} c_k^2 = \lVert R^\top a \rVert^2 = \lVert a \rVert^2 = 1$，故：

   $$
   a^\top \Sigma a = (R^\top a)^\top \Lambda (R^\top a) = \sum_{k=1}^{d} \lambda_k c_k^2 \in [\lambda_{\min}, \lambda_{\max}].
   $$

   因此 $a^\top \Sigma a$ 为特征值的凸组合，在 $a = r_1$ 处取最大值 $\lambda_{\max}$，在 $a = r_d$ 处取最小值 $\lambda_{\min}$。Part B 中的几何信息二次型 $h^\top M h = \sum_{k=1}^{3} \lambda_k (u_k^\top h)^2$ 具有完全同构的代数结构。

![协方差谱分解与方向二次型极值](figures/dualrep_v2_math/fig1_covariance_ellipsoid.png)

---

## 2　统计估计与目标函数：最大似然（MLE）与最大后验（MAP）

### 2.1 高斯观测模型、似然函数与加权最小二乘

**假设 2.1（独立异方差高斯观测模型）**　给定 $N$ 个样本特征 $\{s_i\}_{i=1}^{N}$ 与参数 $\theta \in \mathbb{R}^d$，设随机观测标签满足：

$$
Y_i = f(s_i; \theta) + \epsilon_i, \qquad \epsilon_i \sim \mathcal{N}(0, \sigma_i^2) \;\text{相互独立},
$$

即条件概率密度函数为：

$$
p(y_i \mid s_i; \theta) = \frac{1}{\sqrt{2\pi}\sigma_i} \exp\!\left(-\frac{(y_i - f(s_i; \theta))^2}{2\sigma_i^2}\right).
$$

必须严格区分正向生成视角与反向估计视角：

| 视角 | 固定量 | 自变量 | 数学对象 |
| :--- | :--- | :--- | :--- |
| **正向（概率分布）** | 参数 $\theta$ 与输入 $s_i$ | 未采样随机变量 $Y_i$ | 条件密度 $y \mapsto p(y \mid s_i; \theta)$，描述给定模型下观测的分布规律 |
| **反向（似然估计）** | 已采集样本集 $\{(s_i, y_i)\}_{i=1}^{N}$ | 待估计参数 $\theta$ | 似然函数 $\theta \mapsto \prod_{i=1}^{N} p(y_i \mid s_i; \theta)$，反推最能解释观测的参数 |

**推导（最大似然等价于精度加权最小二乘）**　最大似然估计（MLE）定义为 $\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta} \prod_{i=1}^{N} p(y_i \mid s_i; \theta)$。取负对数并省去与 $\theta$ 无关的常数 $\sum_i \log(\sqrt{2\pi}\sigma_i)$，目标函数化为：

$$
L(\theta) = -\sum_{i=1}^{N} \log p(y_i \mid s_i; \theta) + C = \frac{1}{2}\sum_{i=1}^{N} \frac{\left(f(s_i; \theta) - y_i\right)^2}{\sigma_i^2} = \frac{1}{2}\sum_{i=1}^{N} \frac{e_i^2}{\sigma_i^2}.
$$

每条样本的权重为方差倒数（即**观测精度**）$1/\sigma_i^2$。

**特例推导（一维线性回归 $\hat{y}_i = w s_i$）**　代入 $f(s_i; w) = w s_i$，对 $w$ 求一阶导与二阶导：

$$
L'(w) = \sum_{i=1}^{N} \frac{s_i (w s_i - y_i)}{\sigma_i^2} = 0
\quad \Longrightarrow \quad
\hat{w}_{\mathrm{MLE}} = \frac{\sum_{i=1}^{N} s_i y_i / \sigma_i^2}{\sum_{i=1}^{N} s_i^2 / \sigma_i^2},
\qquad
L''(w) = \sum_{i=1}^{N} \frac{s_i^2}{\sigma_i^2}.
$$

对照等权最小二乘（隐含同方差假设 $\sigma_1 = \dots = \sigma_N$）给出的 $\hat{w}_{\mathrm{MSE}} = \frac{\sum s_i y_i}{\sum s_i^2}$：当不同样本观测方差悬殊时，忽略异方差会导致高噪声、大特征幅值样本主导估计。例如两样本 $(s_1, y_1, \sigma_1) = (2, 20, 4)$ 与 $(s_2, y_2, \sigma_2) = (1, 4, 1)$ 下，$\hat{w}_{\mathrm{MSE}} = 44/5 = 8.8$，而 $\hat{w}_{\mathrm{MLE}} = 6.5/1.25 = 5.2$，二阶导为 $L''(w) = 2^2/4^2 + 1^2/1^2 = 1.25$。

### 2.2 噪声分布族、先验分布与最大后验估计（MAP）

在贝叶斯框架下，为参数 $\theta$ 引入先验分布 $p(\theta)$，由贝叶斯定理 $p(\theta \mid S, y) \propto p(y \mid S; \theta)\,p(\theta)$，最大后验估计（MAP）对应最小化负对数联合密度：

$$
\hat{\theta}_{\mathrm{MAP}} = \arg\min_{\theta}\;\left[-\log p(y \mid S; \theta) - \log p(\theta)\right].
$$

常见深度学习损失与正则项的统计对应如下：

| 概率模型 / 先验假设 | 负对数目标项（省去常数） | 对应损失 / 正则与统计性质 |
| :--- | :--- | :--- |
| 同方差高斯噪声 $\mathcal{N}(\hat{y}_i, \sigma^2)$ | $\sum_i (\hat{y}_i - y_i)^2$ | **MSE（L2）**：对大残差呈二次敏感 |
| 拉普拉斯噪声 $\frac{1}{2b}\exp(-\lvert y_i - \hat{y}_i \rvert/b)$ | $\sum_i \lvert \hat{y}_i - y_i \rvert$ | **MAE（L1）**：重尾分布，对离群外点鲁棒 |
| 伯努利分布 $\hat{p}_i^{y_i}(1 - \hat{p}_i)^{1 - y_i}$ | $-\sum_i [y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)]$ | **二元交叉熵（BCE）**：$\hat{p}_i = f(s_i; \theta) \in (0, 1)$ |
| 各向同性高斯先验 $\theta \sim \mathcal{N}(\theta_0, \sigma_0^2 I_d)$ | $\frac{\lambda}{2}\lVert \theta - \theta_0 \rVert^2$（$\lambda = 1/\sigma_0^2$） | **L2 正则 / Weight Decay**：抑制欠约束方向上的参数漂移 |

**秩亏问题中的先验消歧**　考虑两特征完全共线的线性模型 $f(s; \theta) = w_1 s_1 + w_2 s_2$（满足 $s_2 = 2 s_1$）与观测规律 $y = 3 s_1$。数据似然的零残差解构成一维仿射流形 $\{ (w_1, w_2)^\top \mid w_1 + 2w_2 = 3 \}$，MLE 不唯一。引入零均值高斯先验 $\frac{\lambda}{2}(w_1^2 + w_2^2)$ 后，目标函数严格凸；当 $\lambda \to 0^+$ 时，唯一极小值收敛于该流形上的最小范数点 $\hat{\theta} = (0.6, 1.2)^\top$。

### 2.3 统计建模中的三类误差来源

综合第 1 节与第 2 节，监督估计误差可分解为三类不同性质的来源：

1. **不可约观测噪声 $\epsilon_i$**（对应 2.1–2.2 节）：由测量或标注随机性引入，需通过异方差精度加权 $1/\sigma_i^2$ 或稳健似然（如 L1）控制其影响。
2. **观测信息不足引发的欠约束方差**（对应 1.2、2.2 与第 3 节）：当样本稀疏、特征共线或视角覆盖不足时，似然函数沿零空间或小特征值方向平坦，微小噪声即诱发显著参数漂移，必须依赖先验正则提供补充约束。
3. **模型假设错配导致的系统偏差**（对应 1.1 节）：当模型函数族不包含真实生成过程或前向物理模型错误时，仅依靠增大样本量或调整噪声权重无法消除偏差，必须修正模型结构。

---

## 3　非线性最小二乘优化与 Fisher 信息矩阵

### 3.1 局部线性化、Gauss–Newton 近似与阻尼更新

当预测函数 $\hat{y}(\theta) = f(S; \theta) \in \mathbb{R}^m$ 关于参数 $\theta \in \mathbb{R}^d$ 非线性时，负对数似然通常无闭式解析解，需通过局部二阶近似构造迭代步 $\theta_{k+1} = \theta_k + h$。

**推导（二阶近似与 Gauss–Newton 正规方程）**　定义同方差最小二乘目标 $L(\theta) = \frac{1}{2}\lVert e(\theta) \rVert^2$，其中残差 $e(\theta) = f(S; \theta) - y$，雅可比矩阵 $J = \frac{\partial f(S; \theta)}{\partial \theta} \in \mathbb{R}^{m \times d}$。对小步长 $h \in \mathbb{R}^d$ 做一阶泰勒展开 $e(\theta + h) \approx e + Jh$，代入目标函数得：

$$
\begin{aligned}
L(\theta + h) &\approx \frac{1}{2}(e + Jh)^\top(e + Jh) \\
&= \frac{1}{2}e^\top e + \frac{1}{2}e^\top J h + \frac{1}{2}h^\top J^\top e + \frac{1}{2}h^\top J^\top J h \\
&= L(\theta) + h^\top \underbrace{J^\top e}_{g} + \frac{1}{2}h^\top \underbrace{J^\top J}_{H_{\mathrm{GN}}} h,
\end{aligned}
$$

其中利用标量转置不变性 $(e^\top J h)^\top = h^\top J^\top e$ 合并一次项。目标函数的精确 Hessian 为：

$$
\nabla_\theta^2 L(\theta) = J^\top J + \sum_{k=1}^{m} e_k \nabla_\theta^2 f_k(S; \theta).
$$

在残差较小或模型局部接近线性时忽略二阶残差项，即得 **Gauss–Newton 近似** $H_{\mathrm{GN}} = J^\top J \succeq 0$。令近似二次型关于 $h$ 的梯度为零，得正规方程：

$$
\underbrace{(J^\top J)}_{\text{左端：方向约束强度}} h = \underbrace{-J^\top e}_{\text{右端：带符号负梯度}}.
$$

**代数性质与阻尼统一（Levenberg–Marquardt 与 SGD）**：

1. **左右端项分工**：左端 $J^\top J$ 为对称半正定矩阵，决定各方向的局部曲率与约束强弱，不携带误差符号；右端 $-J^\top e$ 携带残差符号，决定下降方向。仅已知左端无法确定更新方向。
2. **奇异性问题**：对于 2.2 节的共线线性层 $f(s; \theta) = w_1 s_1 + w_2 s_2$，取样本 $s = (1, 2)^\top$ 时，$J = \begin{bmatrix}1 & 2\end{bmatrix}$，从而：

   $$
   J^\top J = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}.
   $$

   其特征对为 $(\lambda_1 = 5,\; v_1 = \frac{1}{\sqrt{5}}(1,2)^\top)$ 与 $(\lambda_2 = 0,\; v_2 = \frac{1}{\sqrt{5}}(-2,1)^\top)$。由于 $\lambda_2 = 0$，$J^\top J$ 奇异不可逆，纯 Gauss–Newton 更新无解。
3. **阻尼更新（Levenberg–Marquardt）**：在局部二次模型中加入信赖域/高斯先验惩罚项 $\frac{\lambda}{2}\lVert h \rVert^2$（$\lambda > 0$），正规方程变为：

   $$
   (J^\top J + \lambda I_d) h = -J^\top e = -g.
   $$

   此时左端矩阵特征值全部提升 $\lambda$（严格正定可逆，与 Part B 4.4 节阻尼滤波 $(M + \tau I)F = M$ 具有相同代数机制）。当 $\lambda$ 远大于 $J^\top J$ 的最大特征值时，上式退化为 $h \approx -\frac{1}{\lambda} g$，即学习率 $\eta = 1/\lambda$ 的一阶梯度下降（SGD）。对于大规模神经网络（$d \sim 10^6$ 以上），构造并求逆 $d \times d$ 矩阵不可行；而在 Part B 中每个三维点仅含 $d = 3$ 个位置自由度，$3 \times 3$ 曲率分析可直接解析或低开销求解。

### 3.2 Fisher 信息矩阵的推导与边界

**定义 3.1（得分向量与 Fisher 信息矩阵）**　给定参数化条件密度 $p(Y \mid S; \theta)$，定义**得分向量（Score）**为对数似然关于参数的梯度 $g_{\log}(Y; \theta) = \nabla_\theta \log p(Y \mid S; \theta)$。**Fisher 信息矩阵**定义为得分向量外积关于随机观测 $Y \sim p(\cdot \mid S; \theta)$ 的期望：

$$
\mathcal{I}(\theta) = \mathbb{E}_{Y}\!\left[g_{\log}(Y; \theta)\, g_{\log}(Y; \theta)^\top\right] \in \mathbb{R}^{d \times d}.
$$

**命题 3.1（基本统计性质与 Bartlett 恒等式）**　在密度函数满足积分与求导可交换的常规正则条件下：

1. **求导与期望对象分离**：$\nabla_\theta$ 作用于待估参数 $\theta$；$\mathbb{E}_Y[\cdot]$ 在固定真实参数 $\theta$ 与输入 $S$ 下对随机观测 $Y$ 求期望（在频率派 MLE 视角中，$\theta$ 为确定未知常数而非随机变量）。
2. **得分零均值性与外积的必要性**：对 $\int p(y \mid S; \theta)\,dy = 1$ 两边求 $\nabla_\theta$ 得：

   $$
   \mathbb{E}_Y[g_{\log}] = \int \frac{\nabla_\theta p(y \mid S; \theta)}{p(y \mid S; \theta)} p(y \mid S; \theta)\,dy = \nabla_\theta \int p(y \mid S; \theta)\,dy = 0.
   $$

   由于一阶得分期望恒为零，必须取外积 $g_{\log} g_{\log}^\top$（等价于得分协方差矩阵 $\operatorname{Cov}_Y(g_{\log})$）以度量其二阶幅值。外积消去了梯度的正负号，因此 $\mathcal{I}(\theta)$ 仅度量各方向的观测约束强度，不提供参数更新方向。
3. **曲率等价性（Bartlett 恒等式）**：对 $\mathbb{E}_Y[g_{\log}] = 0$ 再次求导可得：

   $$
   \mathcal{I}(\theta) = \mathbb{E}_Y\!\left[g_{\log} g_{\log}^\top\right] = -\mathbb{E}_Y\!\left[\nabla_\theta^2 \log p(Y \mid S; \theta)\right].
   $$

   即重复采样下得分梯度的方差越大，等价于平均意义下对数似然在 $\theta$ 处的负二阶导（局部曲率）越大。对单参数高斯观测 $Y = w + \epsilon$（$\epsilon \sim \mathcal{N}(0, \sigma^2)$），得分 $g_{\log} = \epsilon/\sigma^2$ 的典型幅值量级为 $1/\sigma$，参数估计方差 $\sigma^2$ 与得分方差 $\mathcal{I} = 1/\sigma^2$ 互为倒数（更一般地，无偏估计满足 Cramér–Rao 下界 $\operatorname{Cov}(\hat{\theta}) \succeq \mathcal{I}(\theta)^{-1}$）。

**推导（高斯噪声下 Fisher 信息的闭式表达式）**　设多维批量观测模型为 $Y = f(S; \theta) + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, V)$，噪声协方差 $V \succ 0$ 已知且不依赖 $\theta$。按以下四步消去随机观测 $Y$：

1. **写出对数似然**：忽略与 $\theta$ 无关的归一化常数，对数似然为 $\ell(\theta) = -\frac{1}{2}(Y - f(S; \theta))^\top V^{-1}(Y - f(S; \theta))$。
2. **一阶线性化求得分 $g_{\log}$**：固定 $S, Y$ 并令参数微扰 $\theta \to \theta + h$，由 $Y - f(S; \theta + h) \approx \epsilon - Jh$（其中 $\epsilon = Y - f(S; \theta)$，$J = \frac{\partial f(S;\theta)}{\partial \theta}$）展开：

   $$
   \ell(\theta + h) \approx -\frac{1}{2}\epsilon^\top V^{-1}\epsilon + h^\top J^\top V^{-1}\epsilon - \frac{1}{2}h^\top J^\top V^{-1} J h.
   $$

   读取关于 $h$ 的一次项系数，得 $g_{\log} = J^\top V^{-1}\epsilon$。
3. **分离确定矩阵与随机外积**：

   $$
   g_{\log} g_{\log}^\top = (J^\top V^{-1}\epsilon)(J^\top V^{-1}\epsilon)^\top = J^\top V^{-1}(\epsilon \epsilon^\top) V^{-1} J.
   $$

4. **对 $Y$ 求期望消去随机项**：将确定矩阵 $J, V^{-1}$ 移出期望并代入 $\mathbb{E}_Y[\epsilon \epsilon^\top] = V$：

   $$
   \mathcal{I}(\theta) = \mathbb{E}_Y[g_{\log} g_{\log}^\top] = J^\top V^{-1}\underbrace{\mathbb{E}_Y[\epsilon \epsilon^\top]}_{V} V^{-1} J = J^\top V^{-1} J.
   $$

**特例核对**：对 2.1 节一维线性模型 $Y_i = w s_i + \epsilon_i \sim \mathcal{N}(w s_i, \sigma_i^2)$，$J = s_i$、$V = \sigma_i^2$，独立样本信息可加：$\mathcal{I}(w) = \sum_{i=1}^{N} \frac{s_i^2}{\sigma_i^2} = L''(w)$（对 2.1 节两样本得 $1.25$）。

**注记（适用前提与深度学习中的近似）**：
- **噪声模型已知前提**：上述闭式解 $\mathcal{I} = J^\top V^{-1} J$ 严格依赖已知噪声分布与协方差 $V$（其他已知指数族分布如伯努利分布亦可导出相应闭式解 $\mathcal{I} = J^\top \operatorname{diag}(\hat{p}(1-\hat{p})) J$）。当实际任务的真实噪声分布未知时，无法获得精确解析 Fisher 矩阵。
- **工程近似与深度学习对应**：**Adam** 优化器的二阶矩 $v_t$ 对样本梯度逐元素平方做滑动平均，属于忽略非对角相关性的对角经验 Fisher 近似；**自然梯度**利用 $\mathcal{I}^{-1}$ 预条件梯度以消除参数空间的尺度与倾斜畸变；**持续学习（EWC）**以 Fisher 信息加权二次正则，保护高信息量（强约束）参数而放行低信息量（弱约束）参数——该机制与 Part B 中按三维观测强弱分配先验约束的思路同构。

![对数似然曲率与秩亏阻尼正则几何](figures/dualrep_v2_math/fig2_likelihood_fisher.png)

---

# Part B｜DualRep_Dual V2 数学建模：方向性几何观测代理与双层耦合

在 Part B 中，将待估参数向量 $\theta \in \mathbb{R}^d$ 实例化为单个三维控制点（Joint 或 Skin）的空间位置 $x = (x_1, x_2, x_3)^\top \in \mathbb{R}^3$，由标定稀疏多视角相机（4–8 机位）提供投影观测。Part A 与 Part B 的严格代数对应如下：

| Part A（通用统计与优化） | Part B（DualRep_Dual V2） |
| :--- | :--- |
| 模型参数 $\theta \in \mathbb{R}^d$ | 三维原语位置 $x \in \mathbb{R}^3$ |
| 秩亏零空间方向 $v_2$（$\lambda_2 = 0$） | 单相机视线深度方向 $u_v \in \ker(P_v)$（特征值 $0$） |
| 样本观测精度 $1/\sigma_i^2$ | 机位 $v$ 的遮挡感知渲染贡献权重 $w_v = C_v / (C_v + C_0)$ |
| MAP 高斯先验 / LM 阻尼项 | M2 邻域参考速度 $\bar{v}_i$、ARAP 与 M3 局部偏移正则 |
| 正规方程左端 $J^\top J$ / 信息矩阵 $\mathcal{I}$ | 单帧几何观测代理 $H^{\mathrm{geom}}$ 与归一化矩阵 $M$ |
| 正规方程右端 $-J^\top e$（带符号残差） | 预留至 V3（H6）的跨帧带符号残差纠偏项 |

**注记（进入 Part B 前的三条核心数学性质）**：
1. **谱方向与协方差相反**：协方差 $\Sigma$ 的大特征值对应高不确定度；信息代理 $H^{\mathrm{geom}}$（及 $M$）与 $J^\top J$ 同构，小特征值对应弱几何约束（特征值为 $0$ 表示该方向完全不可观测）。
2. **低方差不蕴含无偏（对应 1.1 节）**：强观测（$H^{\mathrm{geom}}$ 特征值大）仅反映几何约束集中，无法排除跨部位错绑引起的系统位置偏差，因此必须辅以图像残差可靠度 $r$ 与运动/边长相容性检验。
3. **无符号二次型不含纠偏方向（对应 3.1–3.2 节）**：$h^\top H^{\mathrm{geom}} h$ 关于 $h$ 偶对称（$(-h)^\top H^{\mathrm{geom}}(-h) = h^\top H^{\mathrm{geom}} h$），无法单独决定位移修正的符号。

---

## 4　M1：单帧多视角几何观测代理

### 4.1 针孔投影雅可比与射线正交投影矩阵

**推导（针孔投影雅可比）**　在相机坐标系下，三维点 $x = (x_1, x_2, x_3)^\top$（$x_3 > 0$）经焦距 $(f_x, f_y)$ 的针孔投影映射到像平面坐标 $(u, v)^\top = (f_x x_1/x_3,\; f_y x_2/x_3)^\top$。该映射关于深度 $x_3$ 非线性，其 $2 \times 3$ 雅可比矩阵为：

$$
J_{\pi}(x) = \begin{bmatrix}
\dfrac{\partial u}{\partial x_1} & \dfrac{\partial u}{\partial x_2} & \dfrac{\partial u}{\partial x_3} \\[10pt]
\dfrac{\partial v}{\partial x_1} & \dfrac{\partial v}{\partial x_2} & \dfrac{\partial v}{\partial x_3}
\end{bmatrix}
= \begin{bmatrix}
\dfrac{f_x}{x_3} & 0 & -\dfrac{f_x x_1}{x_3^2} \\[10pt]
0 & \dfrac{f_y}{x_3} & -\dfrac{f_y x_2}{x_3^2}
\end{bmatrix}.
$$

易验证 $J_{\pi}(x)\,x = 0$，即任意点沿其视线方向 $x$ 的一阶微扰在像平面上产生零像素位移。取归一化像平面（$f_x = f_y = 1$）与光轴特例 $x = (0, 0, z)^\top$：

$$
J_{\pi} = \frac{1}{z}\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}
\quad \Longrightarrow \quad
J_{\pi}^\top J_{\pi} = \frac{1}{z^2}\begin{bmatrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 0
\end{bmatrix}.
$$

横向曲率按 $1/z^2$ 随距离衰减（若保留焦距则为 $f_x^2/z^2,\; f_y^2/z^2$），而光轴深度方向曲率恒为零。

**定义 4.1（射线正交投影矩阵与单帧几何观测代理）**　在世界坐标系下，设训练机位 $v$ 的光心为 $c_v$，三维点 $x$ 到光心的距离为 $d_v = \lVert x - c_v \rVert > 0$，单位视线向量为 $u_v = (x - c_v)/d_v$。固定当前射线方向做局部线性化，任意小位移 $h \in \mathbb{R}^3$ 可正交分解为沿视线分量 $h_\parallel$ 与垂直视线分量 $h_\perp$：

$$
h_{\parallel} = u_v (u_v^\top h), \qquad h_{\perp} = h - h_{\parallel} = (I_3 - u_v u_v^\top) h = P_v h,
$$

其中正交投影矩阵 $P_v = I_3 - u_v u_v^\top$ 满足对称性 $P_v^\top = P_v$ 与幂等性 $P_v^2 = P_v$，且特征值为 $(1, 1, 0)$（零特征向量为 $u_v$）。以非负权 $w_v \ge 0$ 对各训练机位的横向位移平方加权求和：

$$
\frac{1}{2}\sum_{v} w_v \lVert P_v h \rVert^2
= \frac{1}{2} h^\top \left(\sum_{v} w_v P_v^\top P_v\right) h
= \frac{1}{2} h^\top H^{\mathrm{geom}} h,
$$

由此定义单帧几何观测代理矩阵 $H^{\mathrm{geom}}$、支持总量 $S$ 与归一化方向矩阵 $M$：

$$
H^{\mathrm{geom}} = \sum_{v} w_v P_v, \qquad S = \sum_{v} w_v, \qquad M = \frac{H^{\mathrm{geom}}}{S} \quad (S > S_{\min}).
$$

由于 $w_v \ge 0$ 且每项 $P_v \succeq 0$，故 $H^{\mathrm{geom}} \succeq 0$、$M \succeq 0$，且该半正定性**不依赖任何高斯噪声假设**。

### 4.2 射线方向雅可比与严格 Fisher 信息的边界

**推导（视线方向的精确一阶雅可比）**　当点 $x = c_v + d_v u_v$ 产生一阶小位移 $h$ 时，新距离满足 $\lVert d_v u_v + h \rVert = d_v + u_v^\top h + O(\lVert h \rVert^2)$，故单位视线向量的一阶展开为：

$$
\frac{d_v u_v + h}{d_v + u_v^\top h} = \left(u_v + \frac{h}{d_v}\right)\left(1 - \frac{u_v^\top h}{d_v}\right) + O(\lVert h \rVert^2) = u_v + \frac{I_3 - u_v u_v^\top}{d_v} h + O(\lVert h \rVert^2) = u_v + \frac{P_v}{d_v} h + O(\lVert h \rVert^2).
$$

因此视线向量关于位置 $x$ 的雅可比为 $J_{u,v} = P_v / d_v$。**假设**机位 $v$ 对同一真实空间点具备方位角观测，且切平面内两正交方向服从独立同方差 $\sigma_{\theta,v}^2$ 的小角高斯噪声，代入 3.2 节公式 $\mathcal{I} = J^\top V^{-1} J$ 即得局部角观测 Fisher 信息：

$$
\mathcal{I}_v = \frac{P_v^\top P_v}{d_v^2 \sigma_{\theta,v}^2} = \frac{P_v}{d_v^2 \sigma_{\theta,v}^2}.
$$

若观测量为像素坐标，则需进一步替换为 $J_{\pi,v}^\top V_{\mathrm{pix},v}^{-1} J_{\pi,v}$（纳入焦距与像素噪声协方差）。

**注记（V2 的严格定位）**　DualRep_Dual V2 不具备逐点真实对应射线，亦未对焦距差异、距离 $1/d_v^2$ 及角噪声方差 $\sigma_{\theta,v}^2$ 进行概率标定，权重 $w_v$ 取自光栅化渲染贡献。因此 $H^{\mathrm{geom}}$ 的严格定位为**受 Fisher 启发的单帧几何可观测性代理**，而非完整 RGB 渲染损失的精确 Hessian（例如低纹理表面即便具备大基线夹角，沿切平面滑动的光度梯度仍可能接近零）。

### 4.3 遮挡感知渲染贡献、有效支持与残差可靠度

**定义 4.2（遮挡感知渲染贡献与权重）**　在固定快照的训练机位 $v$ 下，记原语 $i$ 在像素 $p$ 的有效不透明度为 $a_{ivp}$（已包含空间高斯足迹与时间窗衰减），按深度排序的前方累计透射率为 $T_{ivp} = \prod_{j < i}(1 - a_{jvp})$。定义视角贡献量 $C_v$、饱和映射权重 $w_v$ 与有效机位数 $n_{\mathrm{eff}}$：

$$
C_v = \sum_{p} T_{ivp} a_{ivp}, \qquad w_v = \frac{C_v}{C_v + C_0}, \qquad n_{\mathrm{eff}} = \frac{S^2}{\sum_{v} w_v^2},
$$

其中 $C_0 > 0$ 为半权重贡献尺度。$n_{\mathrm{eff}} \in [1, V]$ 度量权重在各机位间的分散程度（等权双机位得 $2$，不均衡权 $(0.9, 0.1)$ 得 $1/0.82 \approx 1.22$），但本身不度量射线夹角（共线双机位亦得 $2$）。

**设计（方向、支持量与拟合残差的解耦门控）**　记权重大于阈值的有效机位数为 $n$，投影中心局部窗口的加权中位 RGB 平均绝对误差为 $e$，构造如下标量门控：

$$
q_{\mathrm{full}} = \mathbf{1}_{n \ge 2}\frac{S}{S + s_0}\operatorname{clip}(n_{\mathrm{eff}} - 1,\, 0,\, 1), \qquad
q_{\mathrm{count}} = \mathbf{1}_{n \ge 2}\operatorname{clip}(n_{\mathrm{eff}} - 1,\, 0,\, 1), \qquad
r = \frac{1}{1 + (e / e_0)^2}.
$$

三组统计量分工正交：
- $M$ 仅编码**观测方向分布**（所有 $w_v$ 同比例缩放时 $M$ 不变）；
- $q$ 编码**多视角支持强度**（`V2-D002` 新增 $q_{\mathrm{count}}$ 用于累计信息滤波 $F_H$ 消融，避免支持总量 $S$ 在 $F_H$ 与 $q$ 中被双重收缩）；
- $r$ 编码**当前图像拟合可靠度**（$e = e_0$ 时 $r = 0.5$；注意光照或曝光变化亦会降低 $r$）。

**注记（边界与数值退化分支）**　$q, r \in [0, 1]$ 为工程门控系数，不解释为后验正确概率。单机位情形保留谱分解用于诊断，但保守策略取 $q = 0$。当 $S \le S_{\min}$ 时，禁止执行除法，显式触发无效标记并返回 $M = F = 0,\; W = I_3,\; q = r = 0$；残差缺失时令 $r = 0$。

### 4.4 谱性质、阻尼方向滤波器与数值求解

**命题 4.1（归一化矩阵的迹不变性与环绕阵列谱）**
1. **迹不变性**：由于对任意单位向量 $u_v$ 有 $\operatorname{tr}(P_v) = \operatorname{tr}(I_3) - \operatorname{tr}(u_v u_v^\top) = 3 - 1 = 2$，故对一切 $S > S_{\min}$ 恒有：

   $$
   \operatorname{tr}(M) = \frac{1}{S}\sum_{v} w_v \operatorname{tr}(P_v) = 2.
   $$

   因此单视角谱 $(1, 1, 0)$ 与正交三视角谱 $(2/3, 2/3, 2/3)$ 的迹完全相等，**不得直接使用 $\operatorname{tr}(M)$ 作为几何观测质量标量**。
2. **水平均匀环绕阵列**：设 $V \ge 3$ 台等权相机位于 $xy$ 平面单位圆周上，$u_v = (\cos\varphi_v, \sin\varphi_v, 0)^\top$ 且 $\varphi_v = 2\pi v / V$。由三角求和 $\frac{1}{V}\sum_v \cos^2\varphi_v = \frac{1}{V}\sum_v \sin^2\varphi_v = \frac{1}{2}$、$\sum_v \cos\varphi_v \sin\varphi_v = 0$，得：

   $$
   M = I_3 - \operatorname{diag}\!\left(\frac{1}{2}, \frac{1}{2}, 0\right) = \operatorname{diag}\!\left(\frac{1}{2}, \frac{1}{2}, 1\right).
   $$

   此时竖直轴特征值反而最大（所有水平视线均垂直于 $z$ 轴）；高机位渲染退化需额外检查遮挡与表面可见性，而非仅由相机几何谱判断。

**推导（MAP 目标导出阻尼方向滤波器）**　记 $M$ 的谱分解为 $M = U \operatorname{diag}(\lambda_1, \lambda_2, \lambda_3) U^\top$（$0 \le \lambda_1 \le \lambda_2 \le \lambda_3 \le 1$，重特征值仅对应特征子空间稳定而非单轴稳定）。在任一特征主轴上，设观测提议相对先验参考的偏移为 $b$，求解 2.2 节形式的 MAP 二次折中目标：

$$
\min_{y}\; \frac{1}{2}\lambda (y - b)^2 + \frac{1}{2}\tau y^2
\quad \Longrightarrow \quad
\lambda(y - b) + \tau y = 0
\quad \Longrightarrow \quad
y = \frac{\lambda}{\lambda + \tau} b.
$$

将其推广至矩阵形式，得到**归一化方向滤波器 $F_M$**，以及 **V2-D002 并列对比的累计信息滤波器 $F_H$** 与互补弱子空间算子 $W$：

$$
F_M = M(M + \tau I_3)^{-1}, \qquad
F_H = H^{\mathrm{geom}}(H^{\mathrm{geom}} + \tau_H I_3)^{-1} = M\!\left(M + \frac{\tau_H}{S} I_3\right)^{-1}, \qquad
W = I_3 - F.
$$

**性质对照**：
- 选定参考支持总量 $S_*$ 并令 $\tau_H = S_* \tau$，则两者在 $S = S_*$ 处严格相等；
- $F_M$ 的收缩率仅依赖方向分布 $\lambda_k(M)$，不随支持总量 $S$ 增大而改变；$F_H$ 在累计信息 $S\lambda_k \gg \tau_H$ 时满足 $S\lambda_k/(S\lambda_k + \tau_H) \to 1$，但当 $\lambda_k = 0$（如共线机位）时恒为零，无法填补零空间；
- 二者对同一点具有完全相同的特征子空间，故不能以 H4a 检验区分两者优劣。

**数值实现**　计算 $F_M$（或 $F_H$）无需显式特征分解或求逆奇异矩阵 $H^{\mathrm{geom}}$，直接求解 $3 \times 3$ 严格正定线性方程组 $(M + \tau I_3) F_M = M$ 即可。阻尼项 $\tau > 0$ 将系数矩阵特征值从 $[0, 1]$ 平移至 $[\tau, 1 + \tau]$，条件数上界为 $(1 + \tau)/\tau$。实现层须采用 FP32 计算、配合有限值检查与零支持显式分支。

![射线正交投影分解与阻尼方向滤波器响应](figures/dualrep_v2_math/fig3_ray_observability.png)

---

## 5　M2：因果速度初始化与运动正则边界

### 5.1 方向性因果速度外推

Joints 为跨帧持续跟踪的稀疏控制点。固定帧间隔下，记上一帧位移为 $v_i = x_{i,t} - x_{i,t-1}$，稳健邻域参考位移为 $\bar{v}_i$。结合 4.3–4.4 节算子，构造下一帧因果初始化：

$$
\widehat{v}_i = \operatorname{cap}_L\!\left[\bar{v}_i + q_i r_i F_i(v_i - \bar{v}_i)\right], \qquad x_{i,t+1}^{(0)} = x_{i,t} + \widehat{v}_i,
$$

其中 $\operatorname{cap}_L(z) = z \cdot \min(1,\, L / \lVert z \rVert)$ 为范数限幅算子。在 $M_i$ 的特征基 $\{u_k\}_{k=1}^{3}$ 下，记各轴有效保留系数 $c_k = q_i r_i \lambda_k / (\lambda_k + \tau) \in [0, 1)$，未触发限幅时第 $k$ 轴分量为凸组合：

$$
u_k^\top \widehat{v}_i = (1 - c_k)(u_k^\top \bar{v}_i) + c_k (u_k^\top v_i).
$$

当某轴观测弱（$\lambda_k \to 0 \Rightarrow c_k \to 0$）时，该轴预测自动收缩至邻域先验 $\bar{v}_i$；强观测轴则保留更大比例的自身运动分量。由于整体标量门控 $q_i r_i$ 亦会统一收缩差异，实验必须设置等迹标量对照 `G`（见 7.2 节）以剥离“整体减速”与“方向选择”的贡献。

### 5.2 稳健邻域先验与单帧信息的局限

- **稳健邻域参考 $\bar{v}_i$**：由首帧图距离加权并乘以邻居可靠度 $q_j r_j$，剔除历史不相容边；先搜索使加权距离和最小的样本作为鲁棒中心（抗离群邻居位移），再对偏离中心过远的邻居降权后加权平均。空邻域须显式分支处理，严禁先除零再乘零。
- **单帧 $M_t$ 对差分误差的不可区分性**：设第 $t$ 帧位置误差为 $\epsilon_t$，则速度差分误差为 $\Delta \epsilon_t = \epsilon_t - \epsilon_{t-1}$。若相邻两帧存在同向常偏差（$\epsilon_t = \epsilon_{t-1}$），则 $\Delta \epsilon_t = 0$；若两帧误差反号（$\epsilon_t = -\epsilon_{t-1}$），则 $\Delta \epsilon_t = 2\epsilon_t$。单帧几何代理 $M_t$ 无法区分这两类时间误差结构，因此 M2 仅作用于优化初值，评测须分开报告初值误差、优化后尾部误差及快速运动滞后（`V2-D002` 同时要求将首帧异常点与播种过滤拆分独立验证）。

### 5.3 ARAP 刚性项的梯度对称性辨析

**命题 5.1（标量加权 ARAP 不构成单向约束）**　考虑单条刚性边项 $L_{ij}(x_i, x_j) = \frac{1}{2} w_{ij} \lVert x_i - x_j - d_{ij} \rVert^2$（$d_{ij} = R_i (x_{i,0} - x_{j,0})$ 为旋转后的参考边）。分别对两端点求梯度得：

$$
\nabla_{x_i} L_{ij} = w_{ij}(x_i - x_j - d_{ij}), \qquad \nabla_{x_j} L_{ij} = -w_{ij}(x_i - x_j - d_{ij}) = -\nabla_{x_i} L_{ij}.
$$

无论如何设计标量权重 $w_{ij}$，两端所受梯度恒等大反向，因此仅改权重无法实现“高置信点单向牵引低置信点”。主线保持原 ARAP 形式；若在消融中构造单向附加项，须注意对 $x_j + d_{ij}$ 整体施加 stop-gradient 会同步阻断局部旋转项 $d_{ij}$ 的梯度更新，而仅冻结 $x_j$ 属于另一独立实验变量。

---

## 6　M3：冻结骨架下的 Skins 局部偏移与双层互补算子

### 6.1 `local_anchor` 局部可达域的代数刻画

在 Stage-2 冻结 Joints 骨架的前提下，Skin 的世界坐标由邻域相对旋转 $Q_j$、非负归一化权重 $a_j$（$\sum_j a_j = 1$）、所属 owner Joint 参考旋转 $R_o$ 及跨帧共享可训练参数 $z \in \mathbb{R}^3$ 共同决定：

$$
T = \left(\sum_{j} a_j Q_j\right) R_o, \qquad \delta = \frac{R}{\sqrt{3}}\tanh(z), \qquad u = T \delta, \qquad x = x_b + u,
$$

其中 $x_b$ 为由骨架驱动的基准位置，V1 默认半径 $R = 0.25\,\mathrm{spacing}$。

**代数性质**：
1. **立方体有界域**：因 $\tanh(z_k) \in (-1, 1)$，局部偏移 $\delta$ 被约束在半边长为 $R/\sqrt{3}$ 的开立方体 $(-R/\sqrt{3}, R/\sqrt{3})^3$ 内（仅当三轴同时逼近边界时 $\lVert \delta \rVert \to R$）。因此仅检查欧氏范数 $\lVert u \rVert$ 会遗漏单轴已饱和的情形。
2. **线性映射 $T$ 的退化风险**：旋转矩阵的凸组合 $\sum_j a_j Q_j$ 一般不再是正交矩阵；当相邻关节旋转方向相反时，$T$ 的最小奇异值可能趋近于零，导致局部可达域在对应方向上塌缩。

### 6.2 双层交叉算子 $B = W_J F_S W_J$ 与门控机制

由同帧冻结 owner Joint 得到滤波器 $F_J$ 与弱子空间算子 $W_J = I_3 - F_J$，由预热 Skin 自身位置与渲染贡献得到 $F_S$（均在世界系），定义双层交叉算子：

$$
B = W_J F_S W_J.
$$

**命题 6.1（半正定性与同源上界定理）**
1. **对称半正定性**：因 $W_J^\top = W_J$ 且 $F_S \succeq 0$，对任意 $h \in \mathbb{R}^3$ 有 $h^\top B h = (W_J h)^\top F_S (W_J h) \ge 0$，故 $B \succeq 0$。算子作用顺序为先经 $W_J$ 滤出骨架弱观测分量，再由 $F_S$ 检验 Skin 在该分量上的观测支持。
2. **共特征基响应与同源上界**：若 $F_J, F_S$ 共特征基且对应特征值为 $(f_J, f_S) \in [0, 1]^2$，则 $B$ 的特征值为 $b(f_J, f_S) = (1 - f_J)^2 f_S$。当两层退化为完全同源（$F_S = F_J$，即 $f_S = f_J = f$）时，令 $g(f) = f(1 - f)^2$，求导得：

   $$
   g'(f) = (1 - f)^2 - 2f(1 - f) = (1 - f)(1 - 3f) = 0 \quad \Longrightarrow \quad f = \frac{1}{3},
   $$

   故同源谱在 $f = 1/3$ 处取到非零极大值：

   $$
   \max_{f \in [0, 1]} f(1 - f)^2 = \frac{4}{27} \approx 0.148.
   $$

   因此 $B \neq 0$ 本身不能证明双层存在真实互补，实验必须包含强制同源对照 $F_S = F_J$。

**设计（`V2-D002` 并列门控）**　记有效映射与关联二值标志为 $m, j \in \{0, 1\}$：
- **保守门**：$g_{\mathrm{strict}} = m\,j\,q_J\,q_S\,r_S$（当 owner Joint 仅被单机位观测导致 $q_J = 0$ 时直接关闭）；
- **单视角开放候选门（`V2-D002`）**：$g_{\mathrm{valid}} = m\,j\,q_S\,r_S$（允许在 Joint 单视角而 Skin 具备多视角有效支持时开启；另设仅在 $n_J = 1$ 时切换的混合门）。

### 6.3 三类独立干预机制与饱和梯度分析

1. **附加方向正则（仅增罚、不破硬界）**：

   $$
   L_{\mathrm{bind}} = \frac{\lambda_b}{N}\sum_{i=1}^{N} g_i \frac{u_i^\top (I_3 - B_i) u_i}{R_i^2}.
   $$

   该项始终非负，仅按方向施加额外惩罚，无法突破原 `local_anchor` 的立方体硬边界。
2. **替换自适应正则（`V2-D002` 新候选，直接替换原 `local` 正则）**：令无量纲偏移 $d_i = \delta_i / R_i = \tanh(z_i)/\sqrt{3}$，将原各向同性项 $\frac{\lambda_0}{N}\sum_i \lVert d_i \rVert^2$ 替换为：

   $$
   K_i = \alpha g_i T_i^\top B_i T_i, \qquad L_{\mathrm{adaptive}} = \frac{\lambda_0}{N}\sum_{i=1}^{N} d_i^\top (I_3 - K_i) d_i, \qquad 0 \le \alpha < 1.
   $$

   由于 $B_i$ 谱范数 $\le 1$、$g_i \in [0, 1]$，当 $\lVert T_i \rVert_2 \le 1$ 时 $I_3 - K_i \succeq (1 - \alpha) I_3 \succ 0$，保证正定性与下界保护；当 $g_i = 0$ 或 $\alpha = 0$ 时精确退化为原公式。
3. **统一半径对照与方向放宽**：须先独立评测统一半径系数 $\rho \in \{0.25, 0.50, 1.00\}$。仅在诊断确认存在“边界饱和且仍有外部梯度驱动”时，才引入方向放宽算子：

   $$
   A = I_3 + \beta g B, \qquad x' = x_b + A T \delta, \qquad \frac{\partial x'}{\partial z} = A T \frac{R}{\sqrt{3}}\operatorname{diag}\!\left(1 - \tanh^2(z)\right).
   $$

   **饱和梯度注记**：当某分量 $\tanh(z_k) \to \pm 1$ 时，因子 $1 - \tanh^2(z_k) \to 0$（如 $\tanh(z_k) = 0.99$ 时仅余 $1.99\%$），此时外乘有限幅度的 $A$ 难以恢复有效梯度；若 $T$ 在该方向近奇异，放大亦无效。诊断轴向外推趋势应检验局部空间梯度 $d = T^\top \nabla_x L_{\mathrm{RGB}}$：仅当 $d_k \tanh(z_k) < 0$ 时，负梯度方向与当前偏移同向，表明该轴确实受边界阻挡而存在继续外扩需求。

![M3 局部可达域与双层交叉算子响应](figures/dualrep_v2_math/fig4_dual_layer_operator.png)

---

## 7　假设检验协议、消融分解与 V3 跨帧扩展边界

### 7.1 四类核心主张的证伪检验框架

| 核心主张 | 严格检验方式 | 不充分证据（禁止据此下结论） |
| :--- | :--- | :--- |
| **弱轴预测真实误差（H4a）** | 独立 3D 轨迹真值、固定关联（含 `V2-D002` 旋转补偿），控制可见机位数与贡献，对比真弱轴与错向轴 | 使用定义 $H^{\mathrm{geom}}$ 的射线代价自评 |
| **方向滤波改善运动预测（M2）** | 固定邻域与限幅，分报优化前初值误差、过程与最终误差 | 仅观察早期收敛加速 |
| **双层确具互补收益（M3）** | 固定同一骨架与预热状态，核查门触发率，对比强制同源 $F_S = F_J$ 与同证据重加权 | 仅放宽半径后 PSNR 上升 |
| **方法可独立支撑 V2** | 独立 3D 几何、覆盖率、真实 NVS 及尾部指标（中位数与 P90 分报） | 仅报告全图均值或单一密集共识 |

*(注：按 `V2-D004`，MV-Kubric 独立 3D 真值验证暂缓为前置条件，**H4a 当前维持未验证状态**；渲染画质与局部敏感性分析不可替代独立 3D 几何证据。)*

**H4a 维数归一化误差能量**：设某点真实 3D 位移误差向量为 $\Delta x_{\mathrm{gt}} \in \mathbb{R}^3$，最小特征向量（1 维弱轴）为 $u_1$，其余两特征向量张成 2 维强平面 $U_{23} = [u_2, u_3]$。为消除子空间维数差异，定义每维平均误差能量：

$$
E_{\mathrm{weak}} = \frac{(u_1^\top \Delta x_{\mathrm{gt}})^2}{1}, \qquad E_{\mathrm{strong}} = \frac{\lVert U_{23}^\top \Delta x_{\mathrm{gt}} \rVert^2}{2}.
$$

训练阶段严禁以任何形式读取用于评估的 3D 真值。

### 7.2 方向贡献的受控消融分解

对任意最终有效方向算子 $K$（如 M2 中的 $K = q r F$），通过四组同尺度变体剥离方向信息贡献：
- **简单标量**：仅依赖支持度与残差标量门控，不含几何矩阵 $M$；
- **等迹各向同性 `G`**：将 $K$ 替换为 $\frac{\operatorname{tr}(K)}{3} I_3$（保留总收缩强度，消除方向各向异性）；
- **真实方向 `D`**：保留原始矩阵 $K$ 及其真实特征方向；
- **强弱轴置换 `X`**：保留 $K$ 的全部特征值，但置换最大与最小特征值对应的特征向量。

注记：等迹条件 $\operatorname{tr}(G) = \operatorname{tr}(D)$ 并不自动保证实际位移范数平方和相等，实验须同步核对实际位移量、限幅触发率与梯度范数；若 `D` 与 `X` 无统计差异，须优先排查场景是否近各向同性或门控未触发。

**双阶段 $2 \times 2$ 联合矩阵**：以 `GG / DG / GD / DD` 标记（首位对应 Joints，次位对应 Skins）。`GG -> DG` 独立评估骨架层方向增益，`DG -> DD` 在严格冻结同一骨架下评估外观层双层互补增益。工程改进项（`Relocation`、`LPIPS`、`H2` 时间窗、`H3` 仅播种 vs 持续绑定）须设为独立单变量开关，严禁与方向性几何置信度混同归因。

### 7.3 跨帧信息拉回与 V3 / V4 演进边界

若 Joints 与 Skins 在当前帧 $t$ 沿同一方向均观测退化，V2 单帧代理仅能执行保守收缩以抑制漂移，无法凭空恢复该方向上的真实位置。若需借用另一时刻 $k$ 的观测几何，须经由帧间局部运动雅可比 $J_{t \to k} = \frac{\partial x_k}{\partial x_t}$ 将当前位移 $h$ 推进至时刻 $k$，再代入 4.1 节二次型，得到跨帧拉回（Pullback）信息矩阵：

$$
(J_{t \to k} h)^\top H_k^{\mathrm{geom}} (J_{t \to k} h) = h^\top \left(J_{t \to k}^\top H_k^{\mathrm{geom}} J_{t \to k}\right) h.
$$

**边界分析**：
1. 跨帧旋转可使时刻 $k$ 的强观测轴覆盖时刻 $t$ 的弱轴，但若跨帧对应关系（跟踪关联）错误，拉回矩阵虽仍保持对称半正定，却会引入系统偏差（对应 1.1 节）。
2. 如 3.1 节正规方程所示，仅汇总无符号拉回矩阵 $J_{t \to k}^\top H_k^{\mathrm{geom}} J_{t \to k}$ 仍不足以解出位移修正量，必须同步耦合带符号跨帧残差右端项。因此，V2 仅预留诊断与重算接口，跨帧恢复留待 **V3（H6）** 验证，Skins 至 Joints 的反向更新留待 **V4（H5）** 评估。

**常见概念误区辨析**：
1. *单机位观测是否使 $H^{\mathrm{geom}} = 0$？* 否。有效单机位下 $M = P_v = I_3 - u_v u_v^\top$ 的谱为 $(1, 1, 0)$，仅沿视线 $u_v$ 一维缺失，切平面两维仍满秩。
2. *能否通过对奇异矩阵 $H^{\mathrm{geom}}$ 求逆得到精确位置协方差？* 不能。秩亏矩阵不存在普通逆，且 V2 权重 $w_v$ 未经测量精度标定，阻尼滤波采用的是良态线性系统 $(M + \tau I_3)F = M$ 而非矩阵求逆。
3. *扩大 Skin 偏移范围能否自动纠正深度误差？* 不能。扩大范围仅改变可达域上界，纠偏方向仍须由有效多视角带符号观测提供；且在保守单机位门 `g_strict` 下，Joint 单视角时该放宽门处于关闭状态。

---

**仓库对应索引**　在 `plans/DualRep_Dual/experiments_v2/docs/` 目录下：`method_v2.md` 第 2 节对应本文第 4 节，第 3、4 节对应第 5、6 节，第 5–7 节及 `experiments_v2.md` 对应第 7 节。工程实现与验收判据以仓库最新版本为准。

**参考文献**　[多元高斯分布与协方差（Stanford CS229）](https://cs229.stanford.edu/section/gaussians.pdf) · [最大似然与 Fisher 信息（Stanford STATS 200 Lecture 14）](https://web.stanford.edu/class/stats200/Lecture14.pdf)。
