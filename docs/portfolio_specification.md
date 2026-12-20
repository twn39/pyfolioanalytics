# 组合规格定义 (`portfolio.py`)

本模块的核心是 `Portfolio` 类，以及面向多状态和多层级资产配置的 `RegimePortfolio`、`MultLayerPortfolio` 与 `SubPortfolioConfig`。所有类均采用声明式流式 Builder 模式，在不触及底层数学求解器的情况下灵活叠加业务规则与目标。

## 核心 API

### `Portfolio(assets)`
- **输入**: `assets` (`list[str] | dict[str, float] | pd.Series`): 资产名称列表，或带初始权重的字典/序列。
- **常用辅助方法**:
  - `copy()`: 深拷贝组合规范，方便在同一基准约束上衍生多个实验组合。
  - `clear_objectives()`: 清空已添加目标（`RegimePortfolio` 与 `MultLayerPortfolio` 均完整支持）。
  - `get_constraints()`: 将所有启用的约束聚合为求解器可读的规范字典。

### `add_constraint(type, enabled=True, **kwargs)`
添加一项组合约束（返回 `self` 支持链式调用），支持以下类型：
- **权重和与方向**:
  - `"full_investment"`: 权重和为 1。
  - `"dollar_neutral"`: 净敞口为 0（多空对冲）。
  - `"long_only"`: 所有资产权重非负。
  - `"weight_sum"`: 自定义总权重区间（`min_sum`, `max_sum`）。
  - `"box"`: 单资产权重上下限（`min`, `max` 可为标量、列表或字典）。
  - `"leverage_exposure"`: 毛杠杆 $\sum |w_i| \le L$（支持 130/30 策略）。
- **分组、持仓数与线性矩阵**:
  - `"group"`: 板块/类别分组权重上下限（`groups`, `group_min`, `group_max`）；**支持多次调用连续叠加不同维度分组，不会互相覆盖**。
  - `"position_limit"`: 最大持仓资产数（`max_pos`，触发 HiGHS MILP 精确求解）。
  - `"linear"`: 自定义线性不等式/等式约束（`A`, `b`, `A_eq`, `b_eq`）。
- **风控偏离与集中度**:
  - `"factor_exposure"`: 因子 Beta 敞口上下限（`B`, `lower`, `upper`）；**支持多条连续叠加不覆盖**。
  - `"tracking_error"`: 相对基准的多范数跟踪误差（支持 $L_2$、$L_1$、$L_\infty$）。
  - `"active_share"`: 相对基准的主动管理份额下限/上限。
  - `"diversification"`: 基于赫芬达尔指数（HHI）的多样化约束。
- **交易控制**:
  - `"turnover"`: 相对参考初始权重的换手率上限（`turnover_target`）。
  - `"transaction_cost"`: 比例交易成本（`ptc`）。

### `add_objective(type, name, enabled=True, arguments=None, multiplier=None, **kwargs)`
添加一项优化目标（返回 `self` 支持链式调用）：
- `type` (`str`): 支持 `"return"`（收益）、`"risk"`（风险）、`"risk_budget"`（风险预算/平价，比例尺为 `[0, 1]`）、`"weight_concentration"`（全局或分组 HHI 集中度惩罚）、`"minmax"`（目标区间惩罚）。
- `name` (`str`): 如 `"mean"`, `"StdDev"`, `"Variance"`, `"MAD"`, `"semi_MAD"`, `"SemiDeviation"`, `"LPM"`, `"CVaR"`, `"ES"`, `"EVaR"`, `"RLVaR"`, `"CDaR"`, `"EDaR"`, `"RLDaR"`, `"UCI"`, `"MaxDrawdown"`, `"OWA"`。
- `arguments` (`dict | None`): 风险度量参数，例如 `{"p": 0.95}`。
- `multiplier` (`float | None`, 默认 `None`): 未指定时自动为 `"return"` 目标设置 `-1.0`（最大化），为 `"risk"` 目标设置 `1.0`（最小化）。

### `RegimePortfolio` 与 `MultLayerPortfolio`
- `RegimePortfolio(regime, portfolios)`: 根据状态序列切换不同的 `Portfolio` 规格。
- `MultLayerPortfolio(root_portfolio)` + `add_sub_portfolio(sub_portfolio, ...)`: 构建任意深度嵌套的母子组合（`leaf_assets()` 自动递归展开底层叶资产）。

## 代码示例

```python
from pyfolioanalytics.portfolio import Portfolio

assets = ["AAPL", "MSFT", "GOOGL", "AMZN"]
port = Portfolio(assets=assets)

# 1. 基础约束 + 多条不互相覆盖的分组约束
port.add_constraint(type="full_investment") \
    .add_constraint(type="long_only") \
    .add_constraint(type="box", min=0.05, max=0.45) \
    .add_constraint(type="group", groups=[[0, 1]], group_min=[0.20], group_max=[0.70]) \
    .add_constraint(type="group", groups=[[2, 3]], group_min=[0.20], group_max=[0.70])

# 2. 自定义线性约束 (A @ w <= b: 前两个资产总权重 >= 30%)
port.add_constraint(type="linear", A=[[-1, -1, 0, 0]], b=[-0.3])

# 3. 叠加目标（multiplier=None 时 return 自动为 -1.0，risk 自动为 +1.0）
port.add_objective(type="return", name="mean")
port.add_objective(type="risk", name="semi_MAD")

print(port.get_constraints())
```
