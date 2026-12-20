# 参数与矩估计 (`moments.py`、`rmt.py`、`black_litterman.py` & `meucci.py`)

在进行投资组合优化前，需对资产收益率的均值（$\mu$）、协方差矩阵（$\Sigma$）及高阶协矩（$M_3, M_4$）进行稳健估计。本模块支持声明式配置 `MomentConfig`、可插拔自定义估计器注册以及随机矩阵去噪与主观观点融合。

## 核心 API

### `set_portfolio_moments(R, portfolio, method="sample", config=None, **kwargs)`
根据指定的统计学方法从历史收益率数据中估计参数。

- **输入**:
  - `R` (`pd.DataFrame`): $T \times N$ 历史收益率矩阵。
  - `portfolio` (`Portfolio`): 组合规格实例。
  - `method` (`str`): 均值/协方差估计方法，支持：
    - `"sample"`: 样本均值与样本协方差。
    - `"ewma"` / `"ema"`: 指数加权移动平均（参数 `span` 或 `decay`）。
    - `"shrinkage"` / `"ledoit_wolf"` / `"oas"`: Ledoit-Wolf / Oracle Approximating 收缩协方差。
    - `"robust"` / `"mcd"`: 最小协方差行列式（MinCovDet）稳健估计。
    - `"factor_model"`: 统计主成分因子模型降维重建。
    - `"denoised"`: Marchenko-Pastur 随机矩阵去噪（RMT，支持 `denoise_method="fixed" | "spectral" | "shrunk"`）。
    - `"semi_covariance"`: 下行半协方差矩阵。
    - `"garch"`: CCC-GARCH(1,1) 动态条件波动率协方差。
    - `"black_litterman"`: Black-Litterman 后验估计（支持 `"he_litterman"` 与 `"meucci"` 双公式，支持 `Omega="idzorek"` 百分比置信度）。
    - `"meucci"`: Meucci 熵池（Entropy Pooling）后验矩估计。
    - `"ac_ranking"`: Almgren–Chriss 单纯形质心排序收益估计。
    - `"capm"`: CAPM 隐含收益与协方差估计。
  - `config` (`MomentConfig | None`): 类型安全的数据类配置对象，替代散打 `**kwargs`。
  - `clean_returns` (`str | None`): 收益率清洗方式（如 `"boudt"` 异常值截尾清洗）。
  - `comoment_method` (`str | None`): 高阶共偏度 $M_3$、共峰度 $M_4$ 估计（如 `"sample"`, `"shrinkage"`, `"factor_model"`）。

- **自定义估计器插件**:
  - `register_cov_estimator(name)` / `register_mu_estimator(name)`: 注册自定义协方差/均值估计器供 `set_portfolio_moments` 直接调用。

- **输出**: `dict[str, Any]`，包含 `"mu"`、`"sigma"`（以及高阶目标时的 `"m3"`、`"m4"`）。

### RMT 去噪与稳健共变 (`rmt.py`)
- `denoise_covariance(sigma, q, method="fixed", alpha=0.0, is_correlation=False)`: 基于 Marchenko-Pastur 分布（KDE 自动拟合 $\sigma^2$）执行特征值去噪，`"shrunk"` 采用 López de Prado 目标收缩公式。
- `detone_covariance(corr, n_market=1)`: 在相关系数空间移除市场共同主成分特征值并重新标准化对角线为 1。
- `gerber_statistic(R, threshold=0.5, method=1, standardize=False)`: 计算 Gerber 稳健共变统计量（支持三类公式及标准化选项）。

## 代码示例

```python
import numpy as np
import pandas as pd
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.moments import MomentConfig, set_portfolio_moments

rng = np.random.default_rng(42)
R = pd.DataFrame(
    rng.normal(0.001, 0.01, size=(120, 3)),
    columns=["Asset1", "Asset2", "Asset3"],
)
port = Portfolio(assets=list(R.columns))

# 1. 类型安全配置：EWMA + Boudt 异常值清洗
cfg = MomentConfig(method="ewma", span=36, clean_returns="boudt")
moments_ewma = set_portfolio_moments(R, port, config=cfg)

# 2. 随机矩阵理论 (RMT) 去噪
moments_rmt = set_portfolio_moments(
    R, port, method="denoised", denoise_method="shrunk"
)

# 3. 高阶协矩收缩估计（组合声明 modified VaR / ES 目标时自动计算 M3 / M4）
port_hm = port.copy().add_objective(
    type="risk", name="ES", arguments={"p": 0.95, "method": "modified"}
)
moments_higher = set_portfolio_moments(
    R, port_hm, method="sample", comoment_method="shrinkage", comoment_alpha=0.5
)
print("Coskewness Matrix Shape:", moments_higher["m3"].shape)  # (N, N^2)
```
