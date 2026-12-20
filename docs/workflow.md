# 构建与验证量化投资组合的标准流程

在 `PyFolioAnalytics` 中，我们提倡一种严谨、可验证的“声明式”组合构建范式。从原始数据到实盘部署，一个完整的量化投资组合配置流程通常分为四个标准阶段：**模型声明**、**参数估计**、**优化求解**、**滚动回测与量化归因**。

## 阶段 1: 准备数据并声明组合约束与目标 (Portfolio Specification)

不要在求解器里手写枯燥的线性代数公式！首先准备资产的历史收益率序列 `R`（`pd.DataFrame`，行为日期、列为资产名），再声明资金池的客观业务边界与优化诉求：

1. **划定边界 (Constraints)**:
   - 资金是否打满？(`full_investment`)
   - 是否允许做空？(`long_only` 或 `dollar_neutral`)
   - 合规与集中度限制？(`box` 控制单股权重范围；多条 `group` / `factor_exposure` 约束可连续叠加且互不覆盖；`position_limit` 控制最大持仓数)。
2. **设定目标 (Objectives)**:
   - 结合业务诉求选择 `StdDev`、`CVaR`、`CDaR`、`MAD`、`EVaR`、`UCI` 等风险目标，或同时叠加 `return` 目标以执行 Charnes-Cooper 全局比率优化（如最大化 Sharpe / STARR）。

```python
import pandas as pd
from pyfolioanalytics.portfolio import Portfolio

R = pd.read_csv("data/stock_returns.csv", index_col=0, parse_dates=True)

port = Portfolio(assets=list(R.columns))
port.add_constraint(type="full_investment")
port.add_constraint(type="long_only")
port.add_constraint(type="box", min=0.05, max=0.40)

# 目标：最小化 95% 置信水平下的条件在险价值 (CVaR)
port.add_objective(type="risk", name="CVaR", arguments={"p": 0.95})
```

---

## 阶段 2: 前瞻性参数估计 (Parameter Estimation)

任何优化器在底层都依赖预期收益率向量 ($\mu$) 与协方差矩阵 ($\Sigma$)（以及历史情景矩阵 $R$）。如果输入带噪，优化权重极易失真：

- 资产池大、样本短时，使用 `method="denoised"`（RMT 去噪）、`method="shrinkage"`（Ledoit-Wolf/OAS）或 `method="factor_model"`。
- 强调近期波动时，使用 `method="ewma"` 或 `method="garch"`。
- 融入主观观点时，使用 `method="black_litterman"`（支持 Idzorek 置信度 `Omega="idzorek"`）或 `method="meucci"` 熵池法。

```python
from pyfolioanalytics.moments import set_portfolio_moments

# 以 RMT (随机矩阵理论) 去除相关性矩阵中的纯噪音特征值
moments = set_portfolio_moments(R, port, method="denoised", denoise_method="fixed")
```

---

## 阶段 3: 寻找全局最优解 (Optimization)

将 `R`、`port`（以及可选的 `moments`）交由 `optimize_portfolio` 求解：

1. 引擎会自动将目标与约束编译为对应的凸规划（QP / LP / SOCP / 指数锥 / 幂锥 / HiGHS MILP）或路由至层次聚类（`HRP`/`HERC`/`NCO`）、`CLA`、启发式搜索（`DEoptim`/`GenSA`/`PSO`）求解。
2. 检查返回的 `status`：可行最优解返回 `"optimal"`（或数值容差略宽的 `"optimal_inaccurate"`），约束矛盾时返回 `"infeasible"`。

```python
from pyfolioanalytics.optimize import optimize_portfolio

res = optimize_portfolio(R, port, optimize_method="ROI", moments=moments)

if res["status"] in ("optimal", "optimal_inaccurate"):
    print("找到最优解！权重分布为：")
    print(res["weights"])
```

---

## 阶段 4: 滚动回测与量化归因 (Validation & Attribution)

将阶段 1–3 放入滚动时间切片机中验证策略在真实样本外行情中的表现：

1. **Walk-forward 回测**：使用 `backtest_portfolio`（别名 `optimize_portfolio_rebalancing`）按月/季定期再平衡，自动记录净值、换手率、交易成本（`ptc`）与管理费/表现费，且保持值语义（不修改原始 `port`）。
2. **交互式报表与归因**：
   - `bt_result.summary()` 查看年化收益、波动率、Sharpe、Sortino、最大回撤与换手率；
   - `plot_performance` / `plot_underwater_drawdown` 检视净值与回撤；
   - `plot_weights` 检查仓位漂移与换手；
   - `plot_risk_decomposition` 审视成分风险贡献（CCR）。

```python
from pyfolioanalytics.backtest import backtest_portfolio
from pyfolioanalytics.plots import (
    plot_performance,
    plot_risk_decomposition,
    plot_weights,
)
from pyfolioanalytics.risk import risk_contribution

# 执行滚动再平衡（每月末调仓，使用过去 252 天数据，单边交易成本 10bps）
bt_result = backtest_portfolio(
    R,
    port,
    rebalance_periods="ME",
    optimize_method="ROI",
    ptc=0.001,
    training_period=252,
    rolling_window=252,
)

# 读取回测结果（属性直接访问）
print(bt_result.summary())
returns = bt_result.net_returns
weights_df = bt_result.weights

# 图表归因
fig_perf = plot_performance(returns, title="策略历史净值")
fig_w = plot_weights(weights_df)

last_w = weights_df.iloc[-1]
ccr = pd.Series(risk_contribution(last_w.values, R.cov().values), index=R.columns)
fig_rc = plot_risk_decomposition(ccr, erc_line=True)
```

### 总结
这就是在 `PyFolioAnalytics` 中从零构建到验证落地的标准流程：**声明业务规则 -> 抗噪参数估计 -> 优化求解 -> 滚动回测与风险归因。**
