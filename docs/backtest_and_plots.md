# 回测与可视化 (`backtest.py` & `plots.py`)

本模块提供投资组合随时间再平衡和滚动窗口验证的基础引擎，并集成了基于 `plotly` 的交互式可视化报表组件。

## 回测 API (`backtest.py`)

### `backtest_portfolio(R, portfolio, rebalance_periods="ME", optimize_method="ROI", ptc=0.0, **kwargs)`
（同时提供 R 风格别名 `optimize_portfolio_rebalancing`）

用于执行带有滚动/扩张窗口、定期调仓配置约束以及精细费率核算的时间感知策略回测。

- **核心参数**:
  - `R` (`pd.DataFrame`): 完整的历史收益率序列（索引建议为 `DatetimeIndex`）。
  - `portfolio` (`Portfolio | RegimePortfolio`): 组合规范或状态切换组合；引擎严格遵循值语义，跨期传递 `weight_initial` 时**不会原地修改**传入的 `portfolio` 对象。
  - `rebalance_periods` (`str`, 默认 `"ME"`): 再平衡周期（支持 `"ME"`/`"months"`、`"QE"`/`"quarters"`、`"YE"`/`"years"`、`"W"`/`"weeks"`、`"D"`/`"days"` 等）。
  - `optimize_method` (`str`, 默认 `"ROI"`): 求解器名称。
  - `ptc` (`float`, 默认 `0.0`): 比例交易成本（如 `0.001` 表示单边 10bps）。
  - `training_period` (`int`, 通过 `**kwargs` 传入): 初始训练窗口长度。
  - `rolling_window` (`int | None`, 通过 `**kwargs` 传入): 定长滚动窗口长度；为 `None` 时使用扩张窗口。
  - `initial_aum` (`float`), `management_fee` (`float`), `performance_fee` (`float`): 支持绝对 AUM 轨迹、按日计提管理费与带高水位线（HWM）的表现费建模。

- **返回**: `BacktestResult` 实例，核心属性与方法：
  - `result.weights`: 每次调仓的目标期初权重矩阵 (`pd.DataFrame`)。
  - `result.eop_weights`: 考虑市场漂移后的逐日期末权重矩阵 (`pd.DataFrame`)。
  - `result.returns` / `result.net_returns`: 扣费前 / 扣费后的日度收益率序列 (`pd.Series`)。
  - `result.turnover`: 逐日/调仓换手率序列 (`pd.Series`)。
  - `result.summary()` / `result.stats()`: 汇总年化收益、波动率、Sharpe、Sortino、最大回撤与换手率等绩效指标。

## 可视化 API (`plots.py`)

所有绘图函数均返回交互式 `plotly.graph_objects.Figure` 对象：

- **`plot_weights(weights, title="Portfolio Weights over Time")`**:
  传入 `T × N` 权重 `pd.DataFrame`，绘制堆叠面积图展示资产配置演变。
- **`plot_performance(returns, title="Portfolio Performance")`**:
  绘制组合复利净值曲线（传入 `pd.Series` 收益率序列）。
- **`plot_underwater_drawdown(returns, title="Underwater Drawdown Analysis", alpha=0.05)`**:
  绘制水下回撤图并标注 VaR/CDaR 尾部区间。
- **`plot_return_histogram(returns, alpha=0.05, title="Portfolio Returns Distribution")`**:
  绘制收益率直方图、KDE 核密度曲线与尾部 VaR/CVaR 标线。
- **`plot_efficient_frontier(frontier_data, moments=None, risk_col="StdDev", return_col="mean", title="Efficient Frontier", annualize_factor=None)`**:
  接收预计算的有效前沿 `pd.DataFrame`（如 `create_efficient_frontier(...)` 的输出），绘制风险-收益前沿及可选资产散点。
- **`plot_risk_decomposition(ccr, title="Component Contribution to Risk", percentage=True, erc_line=False, custom_budget=None)`**:
  接收成分风险贡献 `pd.Series`（如由 `risk_contribution` 计算），绘制风险贡献条形图并可选叠加 ERC/自定义预算参考线。
- **`plot_factor_risk_decomposition(factor_decomp_result, factor_names=None, percentage=True, title=...)`**:
  展示因子级风险归因拆解（来自 `factor_risk_decomposition`）。
- **`plot_dendrogram(R, linkage_method="ward", title="Hierarchical Clustering Dendrogram")`**:
  绘制资产层次聚类树状图。
- **`plot_network_allocation(weights, R, title="Network Topology Allocation (Minimum Spanning Tree)")`**:
  基于最小生成树（MST）绘制资产拓扑关系与权重节点图。
- **`plot_random_portfolios(random_weights, moments, objectives, R=None, ...)`**:
  在风险-收益平面上可视化随机组合可行域与最优解位置。

## 代码示例

```python
import numpy as np
import pandas as pd
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.backtest import backtest_portfolio
from pyfolioanalytics.plots import (
    plot_performance,
    plot_risk_decomposition,
    plot_underwater_drawdown,
    plot_weights,
)
from pyfolioanalytics.risk import risk_contribution

# 模拟 3 年日度数据 (约 750 个交易日)
rng = np.random.default_rng(42)
dates = pd.date_range("2021-01-01", periods=750, freq="B")
R = pd.DataFrame(
    rng.normal(0.0005, 0.01, size=(750, 4)),
    index=dates,
    columns=["A", "B", "C", "D"],
)

port = Portfolio(assets=list(R.columns))
port.add_constraint(type="long_only").add_constraint(type="full_investment")
port.add_objective(type="risk", name="StdDev")

# 每月末根据过去 100 天滚动窗口重新优化，单边交易成本 10bps
bt_result = backtest_portfolio(
    R,
    port,
    rebalance_periods="ME",
    optimize_method="ROI",
    ptc=0.001,
    training_period=100,
    rolling_window=100,
)

# 读取回测属性与绩效摘要
print(bt_result.summary())
weights_history = bt_result.weights
returns_history = bt_result.net_returns

# 生成交互式图表
fig_w = plot_weights(weights_history)
fig_p = plot_performance(returns_history, title="策略历史净值")
fig_dd = plot_underwater_drawdown(returns_history)

# 期末风险贡献分解
last_w = weights_history.iloc[-1]
ccr = pd.Series(risk_contribution(last_w.values, R.cov().values), index=R.columns)
fig_rc = plot_risk_decomposition(ccr, erc_line=True)
```
