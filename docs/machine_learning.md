# 机器学习与图论配置 (`ml.py`、`dbht.py` & `codependence.py`)

传统的均值-方差凸优化器高度依赖协方差矩阵求逆：当历史数据存在噪音或资产高度共线时，微小的估计误差会被矩阵求逆急剧放大，产生极端集中权重（Corner Solutions）。

`PyFolioAnalytics` 完整实现了基于层次聚类与图论拓扑的现代配置体系——**HRP**、**HERC**、**NCO** 与 **DBHT**，并配套丰富的相关性与距离度量模块 `codependence.py`。

## 1. 传统最小方差（GMV）与 HRP 的对比

以 `data/edhec.csv`（13 个对冲基金策略月度指数）为例：

```python
import pandas as pd
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.optimize import optimize_portfolio

returns = pd.read_csv(
    "data/edhec.csv", index_col="date", parse_dates=True, dayfirst=True
).iloc[:100]
port = Portfolio(assets=list(returns.columns))

# 1) 传统马科维茨全局最小方差组合 (GMV)
port_gmv = port.copy()
port_gmv.add_constraint(type="full_investment").add_constraint(type="long_only")
port_gmv.add_objective(type="risk", name="StdDev")
res_gmv = optimize_portfolio(returns, port_gmv, optimize_method="ROI")

# 2) 层次风险平价 (HRP)
res_hrp = optimize_portfolio(
    returns,
    port,
    optimize_method="HRP",
    linkage_method="single",  # 聚类链接方式：single / ward / complete / average
    leaf_order=False,         # 可设为 True 开启最优叶节点排序
)
```

传统 GMV 会将超过 70% 的权重集中到单一低波策略并归零其余 8 个策略；而 HRP 通过**层次聚类 → 拟对角化 → 递归二分**避免矩阵求逆，使 13 个策略均获得合理的风险预算。

## 2. 真树状图分裂 HERC 与自动选簇 NCO

### `herc_optimization` (`optimize_method="HERC"`)
完整对齐 Raffinot (2018) 与 `Riskfolio-Lib`：
- **自动选簇**：未指定 `n_clusters` 时，采用 **Two-Difference Gap Statistic**（`max_k=10`）自动确定最优簇数 $k$。
- **真树状图分裂**：基于 `scipy.cluster.hierarchy.to_tree` 按合并距离降序遍历前 $k - 1$ 个分裂节点，跨簇进行等风险贡献分配，簇内按逆风险权重配置。
- **多风险度量支持**：通过 `rm` 参数支持 `"MV"`（默认，与 `Riskfolio-Lib` 在 `1e-7` 精度对齐）、`"StdDev"`、`"CVaR"`、`"CDaR"`、`"MAD"`、`"semi_MAD"`、`"EVaR"`、`"EDaR"`、`"UCI"`、`"equal"`，以及任意自定义函数 `Callable[[w, R_vals], float]`。

```python
from pyfolioanalytics.ml import herc_optimization, nco_optimization

# 基于 CVaR 尾部风险的 HERC 配置（自动 Two-Diff 选簇 + 最优叶排序）
w_herc_cvar = herc_optimization(
    returns,
    rm="CVaR",
    p=0.95,
    linkage_method="ward",
    codependence="spearman",
    leaf_order=True,
)

# 嵌套聚类优化 (NCO)：未指定 max_clusters 时同样自动通过 Two-Diff 选簇
w_nco = nco_optimization(returns, linkage_method="ward")
```

### DBHT（有向气泡层次树）聚类
无需指定 `linkage_method`，传入 `clustering="DBHT"` 即可利用 PMFG 平面最大过滤图自动构建拓扑聚类树并识别簇结构（已按相关性符号自动区分 `1 - dist**2` 与非负相似度矩阵 $S$）：

```python
res_dbht = optimize_portfolio(
    returns,
    port,
    optimize_method="HERC",
    clustering="DBHT",
    codependence="gerber",
    rm="MV",
)
```

## 3. 相关性与距离矩阵 (`codependence.py`)

`get_codependence_matrix(R, method=..., **kwargs)` 支持：
- 线性与秩相关：`"pearson"`, `"spearman"`, `"kendall"`, `"abs_pearson"`, `"abs_spearman"`, `"abs_kendall"`
- 稳健/非线性相关：`"gerber"`（Gerber 统计量）、`"distance"`（距离相关性）、`"mutual_info"`（归一化互信息）、`"tail"`（下尾相依系数，参数 `q=0.05`）
- 自定义矩阵：`"custom"`（传入 `custom_matrix`）

`get_distance_matrix(codependence, method=...)` 支持：
- `"standard"` ($\sqrt{0.5(1-\rho)}$)、`"absolute"` ($\sqrt{1-|\rho|}$)、`"tail"` ($-\log(\mathrm{ltd})$)、`"variation_of_information"` ($1-\rho$) 与 `"custom"`。
- 如需直接从收益率矩阵计算归一化信息变异距离 $(H(X)+H(Y)-2I(X,Y))/H(X,Y)$，可调用 `variation_of_information_matrix(R.values, bins=20)`。

## 4. 金融聚类树与网络拓扑可视化

```python
from pyfolioanalytics.plots import plot_dendrogram, plot_network_allocation

fig_tree = plot_dendrogram(returns, linkage_method="ward")
fig_mst = plot_network_allocation(res_hrp["weights"], returns)
```
