# 风险度量 (`risk.py`)

本模块包含所有受支持的量化风险测度的底层数学实现。所有函数均为无状态纯函数，接受权重向量与收益率矩阵（或统计矩）并返回标量风险或分解向量；其中离散 `CVaR`、`CDaR`、`MAD`、`SemiDeviation`、`UCI`、`EVaR` 等标量公式与 `convex_solvers.py` 的 CVXPY 凸优化模型保持单一数学真值源（双向对齐至机器精度）。

## 核心 API 与风险函数

### 离散与下行偏差度量 (Dispersion & Downside Measures)
- **`MAD(weights, R)`**: 平均绝对偏差 (Mean Absolute Deviation)，对异常值不敏感。
- **`semi_MAD(weights, R)`**: 下行平均绝对偏差，仅惩罚低于均值的收益率部分。
- **`LPM(weights, R, p=1, target=0.0)`**: 下偏矩 (Lower Partial Moment)，默认分母与 Riskfolio-Lib 对齐。
- **`SemiDeviation(weights, R, target=0.0)` / `SemiVariance(weights, R, target=0.0)`**: 标准化下行半标准差 / 半方差接口。
- **`l_moment(R, weights, k=2)`**: 组合收益率分布的第 $k$ 阶 L-矩。

### 尾部风险与分位数风险 (Quantile & Coherent Tail Risks)
- **`VaR(weights, mu, sigma, m3=None, m4=None, p=0.95, method="gaussian")`**: 参数法在险价值，支持 `"gaussian"` 与基于 Cornish-Fisher 四阶展开的 `"modified"`。
- **`ES(weights, mu, sigma, m3=None, m4=None, p=0.95, method="gaussian")`**: 参数法预期短缺，支持 `"gaussian"` 与基于 Boudt–Peterson–Croux (2008) 二阶 Edgeworth 展开的 `"modified"`。
- **`CVaR(weights, R, p=0.95)`**: 历史/情景条件在险价值，采用精确离散 Rockafellar–Uryasev 分数尾部加权公式（在 $\alpha T$ 非整数时与 `ConvexOptimizer` 精确一致）。
- **`EVaR(weights, R, p=0.95)`**: 熵风险价值 (Entropic Value at Risk)，VaR 的最紧凸上界。
- **`RLVaR(weights, R, p=0.95, kappa=0.3)`**: 相对论风险价值 (Relativistic VaR)。

### 回撤度量 (Drawdown Risks)
- **`calculate_drawdowns(p_returns)`**: 返回从零初始水位起算的各期绝对回撤序列。
- **`max_drawdown(weights, R)`**: 最大回撤幅度。
- **`average_drawdown(weights, R)`**: 平均回撤幅度。
- **`UCI(weights, R)`**: 溃疡指数 (Ulcer Index)，同时惩罚回撤深度与持续时间。
- **`CDaR(weights, R, p=0.95)`**: 条件回撤风险，采用与 `CVaR` 同源的精确离散 Rockafellar–Uryasev 尾部公式。
- **`EDaR(weights, R, p=0.95)`**: 熵回撤风险。
- **`RLDaR(weights, R, p=0.95, kappa=0.3)`**: 相对论回撤风险。

### OWA 排序加权风险 (Ordered Weighted Averaging)
- **`owa_gmd_weights(T)`**: 基尼平均差（GMD）的 OWA 权重。
- **`owa_l_moment_weights(T, k=2)` / `owa_l_moment_crm_weights(T, k=2, method="MSD", ...)`**: 高阶 L-矩及其凸风险组合（CRM）的 OWA 权重向量。

### 风险分解与归因 (Risk Attribution)
- **`risk_contribution(weights, sigma)`**: 计算各资产对组合总体波动率（`StdDev`）的**成分风险贡献 (Component Contribution to Risk, CCR)**，满足 $\sum_i \mathrm{CCR}_i = \sigma_p$。
- **`factor_risk_decomposition(weights, R, F)`**: 因子级边际（MCR）、成分（CCR）与百分比（PCR）风险归因分解。

## 代码示例

```python
import numpy as np
from pyfolioanalytics.risk import (
    CDaR,
    CVaR,
    ES,
    MAD,
    SemiDeviation,
    UCI,
    risk_contribution,
    semi_MAD,
)

# 随机模拟收益
rng = np.random.default_rng(42)
R = rng.normal(0.0, 0.02, size=(120, 3))
weights = np.array([0.4, 0.4, 0.2])

# 标量风险测度
print("MAD:", MAD(weights, R))
print("Semi-MAD:", semi_MAD(weights, R))
print("SemiDeviation:", SemiDeviation(weights, R))
print("Historical CVaR (95%):", CVaR(weights, R, p=0.95))
print("CDaR (95%):", CDaR(weights, R, p=0.95))
print("Ulcer Index:", UCI(weights, R))

# 参数法 Gaussian ES
mu = R.mean(axis=0)
sigma = np.cov(R, rowvar=False)
print("Gaussian ES (95%):", ES(weights, mu, sigma, p=0.95, method="gaussian"))

# 波动率成分风险贡献 (CCR)，求和等于组合 StdDev
ccr = risk_contribution(weights, sigma)
print("Component Risk Contributions (CCR):", ccr)
print("Sum of CCR vs StdDev:", ccr.sum(), np.sqrt(weights @ sigma @ weights))
```
