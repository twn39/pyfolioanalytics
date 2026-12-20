# 优化引擎 (`optimize.py`、`convex_solvers.py` & `solvers.py`)

优化引擎是 PyFolioAnalytics 的核心，它将声明式的 `Portfolio` / `RegimePortfolio` / `MultLayerPortfolio` 路由并映射到底层凸优化求解器（`CVXPY` + CLARABEL/OSQP/SCS/HiGHS）、临界线算法（`CLA`）、层次聚类配置（`HRP`/`HERC`/`NCO`）或全局启发式求解器（`SciPy`）。

## 核心 API

### `optimize_portfolio(R, portfolio, optimize_method="ROI", **kwargs)`
调度相应的数学规划或机器学习模型，执行资产配置权重的求解。

- **输入**:
  - `R` (`pd.DataFrame`): 历史收益率数据。若已通过 `moments=...` 传入预先计算的统计矩且目标仅依赖矩信息，可配合矩模型运行。
  - `portfolio` (`Portfolio | RegimePortfolio | MultLayerPortfolio`): 组合规格、状态切换组合或任意深度嵌套多层组合。
  - `optimize_method` (`str`, 默认 `"ROI"`): 求解后端：
    - `"ROI"` / `"CVXPY"` / `"CLARABEL"` / `"OSQP"` / `"SCS"`: 全局凸规划（LP / QP / SOCP / 指数锥 / 幂锥 / HiGHS MILP）。
    - `"CLA"`: Critical Line Algorithm 精确有效前沿求解。
    - `"HRP"` / `"HERC"` / `"NCO"`: 层次聚类与图论资产配置（支持 `clustering="DBHT"`、`codependence`、`rm`、`leaf_order` 等参数）。
    - `"random"`: 随机组合采样搜索（基于 `random_portfolios`，内置有界 `max_iter` 单纯形投影）。
    - `"DEoptim"` / `"PSO"` / `"GenSA"`: 全局启发式搜索（差分进化 / 广义模拟退火；`DEoptim`/`PSO` 采用惩罚目标 + SLSQP 局部精修，在 `itermax` 上限内保证权重和可行性）。
    - `"Kelly"` / `"MDIV"` / `"NOC"`: 凯利准则最大化几何增长率、最大分散度组合、近最优中心（Near Optimal Centering）。
  - `**kwargs`:
    - `moments` (`dict`, 可选): 预计算矩字典；未提供时自动调用 `set_portfolio_moments`。
    - `weight_initial` (`pd.Series | np.ndarray`, 可选): 覆盖换手率/交易成本的参考初始权重（不原地修改 `portfolio`）。
    - `maxSR` (`bool`), `rf` (`float`): 启用 Charnes-Cooper 变换的全局比率优化（如 Max Sharpe / STARR / Martin Ratio）。

- **输出**: `dict[str, Any]`
  - `"status"`: 求解状态（`"optimal"`、`"optimal_inaccurate"`、`"infeasible"`、`"failed"` 等）。
  - `"weights"`: 最优权重（`pd.Series`）。
  - `"objective_measures"`: 基于 `risk.py` 评估得到的各目标标量值。
  - `"moments"`: 本次优化使用的统计矩。

## 支持的数学规划架构 (Solvers)
系统会自动侦测 `portfolio.add_objective()` 与 `portfolio.add_constraint()` 的声明，映射至对应的最优锥规划或混合整数规划：
- **Mean-Variance (`StdDev` / `Variance` / `MV`)**: 二次规划 / SOCP。
- **LPM / `SemiDeviation` / `SemiVariance` / `MAD` / `semi_MAD`**: SOCP / 线性规划（LP）。
- **尾部风险 (`CVaR` / `ES`)**: Rockafellar–Uryasev 线性辅助变量表达（LP），与 `risk.CVaR` 标量公式精确一致。
- **熵风险与相对论风险 (`EVaR` / `EDaR` / `RLVaR` / `RLDaR`)**: 指数锥（Exponential Cone）与幂锥（Power Cone）规划。
- **回撤风险 (`MaxDrawdown` / `CDaR` / `UCI`)**: 回撤水位线动态追踪辅助变量系统（LP / SOCP）。
- **有序加权平均 (`OWA` / L-Moments / CRM)**: 基于排序与对偶变量的线性规划系统。
- **比率优化 (Charnes-Cooper)**: 将收益/风险比率直接转化为凸规划求取全局最优。
- **稳健优化 (SOCP) 与基数约束 (MILP)**: 自动识别盒式/椭球不确定集（SOCP）以及 `position_limit` 精确整数基数约束（HiGHS MILP，支持多头与卖空 Big-M 建模）。
- **风险平价 (`ERC` / `risk_budget`)**: 支持 Spinu 凸对数障碍公式与多起点 `SLSQP` 精确求解。

## 代码示例

```python
import numpy as np
import pandas as pd
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.optimize import optimize_portfolio

rng = np.random.default_rng(42)
R = pd.DataFrame(rng.normal(0.0005, 0.01, size=(200, 4)), columns=["A", "B", "C", "D"])
port = Portfolio(assets=list(R.columns))
port.add_constraint(type="full_investment").add_constraint(type="long_only")

# 示例 1: 最小化平均绝对偏差 (MAD)
port_mad = port.copy()
port_mad.add_objective(type="risk", name="MAD")
res_mad = optimize_portfolio(R, port_mad)
print("Min MAD Weights:\n", res_mad["weights"])

# 示例 2: 最大化夏普比率 (Charnes-Cooper 凸规划)
port_sharpe = port.copy()
port_sharpe.add_objective(type="return", name="mean")
port_sharpe.add_objective(type="risk", name="StdDev")
res_sharpe = optimize_portfolio(R, port_sharpe, maxSR=True)
print("Max Sharpe Weights:\n", res_sharpe["weights"])

# 示例 3: 精确 MILP 基数约束（最多持有 2 只资产）下的 95% CVaR 最小化
port_card = port.copy()
port_card.add_constraint(type="position_limit", max_pos=2)
port_card.add_objective(type="risk", name="CVaR", arguments={"p": 0.95})
res_card = optimize_portfolio(R, port_card)
print("Cardinality-2 Min CVaR Status:", res_card["status"])
```
