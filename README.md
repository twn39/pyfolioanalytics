# PyFolioAnalytics

[![Python Version](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PyPI version](https://img.shields.io/pypi/v/pyfolioanalytics.svg)](https://pypi.org/project/pyfolioanalytics/)

**PyFolioAnalytics** 是 R 语言顶级组合优化库 [PortfolioAnalytics](https://github.com/braverock/PortfolioAnalytics) 的高保真 Python 实现。本项目不仅完美复刻了 R 语言的声明式定义和优化逻辑，还整合了 `Riskfolio-Lib` 和 `PyPortfolioOpt` 中的现代量化特性，通过严苛的 $10^{-7}$ 精度交叉验证，为量化研究提供生产级的数学保障。

---

## 🛠 全功能概览

### 1. 组合规格与复杂约束 (Portfolio Specification)
复刻了 R 语言 `portfolio.spec` 的核心逻辑，支持高度灵活的约束组合：
-   **资产分配约束**: `box` (权重上下限), `group` (组约束，支持多组非覆盖叠加), `position_limit` (最大持仓数，支持 HiGHS 精确 MILP 求解及卖空 Big-M 建模)。
-   **预算与杠杆**: `full_investment` (权重和为1), `dollar_neutral` (多空对冲), `leverage_exposure` (毛杠杆限制，支持 130/30)。
-   **风控偏离限制**: 
    -   `factor_exposure`: 限制风格/宏观因子的 Beta 暴露。
    -   `tracking_error`: 强大的多范数跟踪误差。支持 $L_2$ (经典波动偏离), $L_1$ (主动偏离度), 以及极致严格的 $L_\infty$ (单一个股绝对最大偏离) 风控。
    -   `active_share`: 强制组合与基准的主动管理差异。
    -   `diversification (HHI)`: 通过权重平方和限制实现多样化。
-   **交易控制**: `turnover` (换手率限制), `transaction_cost` (基于百分比的交易成本)。

### 2. 统计矩估计 (Statistical Moments)
提供多样化的均值、协方差及高阶矩估计技术，用于降低估计误差：
-   **动态波动率**: `CCC-GARCH` (单变量 GARCH + 常相关) 矩估计。
-   **主观观点整合**: `Meucci Entropy Pooling` (支持解析梯度) 与 `Black-Litterman`（支持 **Meucci** 和 **He-Litterman** 双公式）。
    -   **Idzorek 置信方法**: 通过 `idzorek_omega()` 或 `Omega="idzorek"` 直接以百分比置信度（0~100%）代替手工指定的方差矩阵，大幅降低 BL 参数化难度。
-   **稳健估计**: `MinCovDet` (鲁棒协方差), `Ledoit-Wolf` / `OAS` (收缩估计), `Semi-Covariance`。
-   **随机矩阵理论 (RMT)**: 特征值去噪（`fixed`, `spectral`, `shrunk` 方法）与相关系数空间去音（`detone_covariance`）。
-   **高阶矩**: 样本及统计因子模型（SFM）生成的 **共偏度 (M3)** 和 **共峰度 (M4)** 矩阵；支持因子模型收缩。
-   **类型安全估计器 API**: `MomentConfig` dataclass 替代 `**kwargs` 散打，配合 `register_cov_estimator` / `register_mu_estimator` 装饰器支持用户自定义估计器插件注册。

### 3. 风险度量与归因 (Risk Analysis)
涵盖从经典波动率到前沿稳健度量的全方位分析：
-   **经典与修正风险**: Gaussian/Modified (Cornish-Fisher) VaR 和 ES (CVaR)。
-   **下行风险**: `SemiDeviation` / `SemiVariance`（基于 LPM p=2 的标准化接口，与 Riskfolio-Lib 对齐）、`MAD`、`semi_MAD`。
-   **回撤风险**: `CDaR` (条件回撤), `EDaR` (熵回撤), `MaxDrawdown`，以及惩罚持续深度的 **`Ulcer Index (溃疡指数)`**。
-   **现代稳健度量**: `EVaR` (熵 VaR), `RLVaR/RLDaR` (基于稳健线性规划的 VaR/DaR)。
-   **排序加权 (OWA)**: 支持 GMD、L-Moments 权重、CRM 权重等 OWA 风险度量。
-   **风险归因**: 资产级与因子级的 **MCR** (边际), **CCR** (成分), **PCR** (百分比) 贡献分解。

### 4. 优化算法与引擎 (Optimization)
集成多种求解器，适配线性、二次及非凸优化：
-   **凸优化集成 (CVXPY)**: 
    -   MVO, SOCP, MILP 极速求解。
    -   **比率全局优化 (Ratio Optimization)**: 内置 **Charnes-Cooper 变换**，使得各种风险比率（如 Sharpe Ratio, STARR, Martin Ratio）能转化为凸规划被直接秒解出全局最优点。
-   **风险平价**: `ERC` (等风险贡献) 的非线性精确求解。
-   **有效前沿**: **CLA** (关键线算法) 实现带约束的精确前沿描绘。
-   **机器学习与图论优化**:
    -   `HRP` (分层风险平价), `HERC` (真树状图分裂分层等风险贡献，支持 Two-Diff Gap 自动选簇与 `MV`/`StdDev`/`CVaR`/`CDaR`/`MAD`/`equal`/自定义风险度量), `NCO` (支持自动选簇的嵌套聚类优化)。
    -   支持 **DBHT** (有向气泡层次树) 聚类以及多相关性/距离度量（`pearson`、`spearman`、`kendall`、`abs_*`、`gerber`、`distance`、`mutual_info`、`tail` $-\log$ 距离与归一化信息变异 `variation_of_information_matrix`）。
-   **非凸与启发式搜索**: 支持 `rp_sample` (网格随机采样), `rp_grid`, 以及基于 Simplex 变换的随机生成，用于复杂非凸空间的完全覆盖搜索。

### 5. 架构与实务功能
-   **对冲基金级回测引擎**: 
    -   支持滚动窗口（Rolling）和扩张窗口（Expanding）的自动化调仓测试。
    -   支持**精细化费用建模**，可在考虑 PTC 的同时，基于精确的绝对资产规模 (AUM) 轨迹逐日计提**管理费 (Management Fee)** 并支持带有**高水位线 (High Water Mark)** 的**表现费 (Performance Fee)** 计算。
-   **层次化结构**: 支持 **Regime Switching** (状态切换) 组合和多层级嵌套组合。
-   **离散化分配**: 支持将百分比权重转换为实际股票股数。

---

## 🔬 数学保真度与交叉验证

本项目每一项核心算法均通过了与 R 语言 `PortfolioAnalytics` 原生库的对比验证：
-   **验证数据集**: 包含 `edhec` 策略数据及 2020-2026 年真实股票数据。
-   **自动化断言**: 在 `tests/` 下有超过 **450 个测试用例**（含凸优化与标量风险双向契约测试），确保 Python 与 R / Riskfolio-Lib 的计算结果在 `1e-7` 精度下一致；CI 集成 `ruff`、`ty` 静态类型检查与 `pytest`。
-   **透明逻辑**: 所有基准生成的 R / Python / Julia 脚本均保留在 `scripts/` 目录，供用户复现。

## 🚀 快速安装与开发

```bash
uv add pyfolioanalytics

# 本地开发质量门禁
uv run ruff check src tests
uv run ty check
uv run pytest -q
```

## 📚 官方文档

欢迎查阅模块化的详细开发与使用文档（包含核心数学原理说明及丰富的代码示例）：

### 实战教程系列
0. **[构建与验证量化投资组合的标准流程](docs/workflow.md)** - 涵盖从参数估计到滚动回测的完整量化流水线。
1. **[教程 1：快速入门指南 (Quickstart)](docs/tutorial_1_quickstart.md)** - 5 分钟上手构建均值-方差最优投资组合。
2. **[教程 2：高级约束配置](docs/tutorial_2_advanced_constraints.md)** - 组约束、多组叠加、换手率、交易成本与风险预算。
3. **[教程 3：滚动回测引擎](docs/tutorial_3_backtesting.md)** - 定期调仓、净值/换手/费率核算与统计指标。
4. **[教程 4：前瞻性参数估计](docs/tutorial_4_parameter_estimation.md)** - EWMA、Boudt 清洗、收缩与去噪协方差。
5. **[教程 5：前沿风险度量](docs/tutorial_5_advanced_risk_measures.md)** - CVaR、CDaR、EVaR 等尾部与回撤控制。

### 模块参考文档
- **[组合规格定义 (Portfolio Specification)](docs/portfolio_specification.md)** - 详解 `portfolio.py` 的约束、目标、Regime 与多层组合声明。
- **[参数与矩估计 (Parameter Estimation)](docs/parameter_estimation.md)** - `moments.py`、`rmt.py`、`black_litterman.py` 与自定义估计器注册。
- **[风险度量与测度 (Risk Measures)](docs/risk_measures.md)** - `risk.py` 的参数/历史尾部风险、回撤、OWA 与风险归因。
- **[核心优化引擎 (Optimization Engine)](docs/optimization.md)** - `optimize.py`、`convex_solvers.py` 与 `solvers.py` 求解器路由与配置。
- **[机器学习与图论配置 (Machine Learning)](docs/machine_learning.md)** - `ml.py`、`dbht.py` 与 `codependence.py` 的 HRP/HERC/NCO 实战。
- **[回测与可视化 (Backtesting & Plots)](docs/backtest_and_plots.md)** - `backtest.py` 引擎与 `plots.py` 交互式图表组件。

---
*量化研究的精准桥梁。*
