import numpy as np
import pandas as pd
import pytest
import riskfolio as rp

from pyfolioanalytics.ml import herc_optimization, hrp_optimization, nco_optimization


# Custom fixture: applies dayfirst parsing and column renaming required by this module's tests
@pytest.fixture(scope="module")
def ml_edhec_data():
    df = pd.read_csv("data/edhec.csv", index_col=0)
    df.index = pd.to_datetime(df.index, dayfirst=True)
    df = df.iloc[:, :5].copy()  # First 5 assets
    df.columns = [c.replace(" ", ".") for c in df.columns]
    return df


def test_hrp_real_data(stocks_data):
    w = hrp_optimization(stocks_data)
    assert isinstance(w, pd.Series)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)
    assert not np.all(w == 0)


def test_herc_real_data(stocks_data):
    w = herc_optimization(stocks_data)
    assert isinstance(w, pd.Series)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)


def test_nco_real_data(stocks_data):
    w = nco_optimization(stocks_data)
    assert isinstance(w, pd.Series)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= -1e-12)  # Allow for numerical noise


def test_hrp_cross_validation(stocks_data):
    # PyfolioAnalytics
    w_py = hrp_optimization(stocks_data, linkage_method="single")

    # Riskfolio-Lib
    port = rp.HCPortfolio(returns=stocks_data)
    w_rp = port.optimization(
        model="HRP",
        codependence="pearson",
        rm="MV",
        linkage="single",
        max_k=10,
        leaf_order=False,
    )

    # Parity check
    np.testing.assert_allclose(w_py.values, w_rp.values.flatten(), atol=1e-6)


def test_herc_cross_validation(ml_edhec_data):
    # PyfolioAnalytics
    w_py = herc_optimization(ml_edhec_data, linkage_method="ward")

    # Riskfolio-Lib
    port = rp.HCPortfolio(returns=ml_edhec_data)
    w_rp = port.optimization(
        model="HERC",
        codependence="pearson",
        rm="MV",
        linkage="ward",
        max_k=10,
        leaf_order=True,
    )

    np.testing.assert_allclose(w_py.values, w_rp.values.flatten(), atol=1e-7)


@pytest.mark.parametrize("rm", ["MV", "CVaR", "CDaR", "MAD"])
def test_herc_risk_measures_cross_validation(edhec_data, rm):
    w_py = herc_optimization(
        edhec_data, rm=rm, linkage_method="ward", max_k=10, leaf_order=True
    )
    port = rp.HCPortfolio(returns=edhec_data)
    w_rp = port.optimization(
        model="HERC",
        codependence="pearson",
        rm=rm,
        linkage="ward",
        max_k=10,
        leaf_order=True,
    )
    np.testing.assert_allclose(w_py.values, w_rp.values.flatten(), atol=1e-7)


def test_herc_custom_callable_risk(ml_edhec_data):
    def l2_loss(w, R_vals):
        port_ret = R_vals @ w
        return float(np.sqrt(np.mean(port_ret**2)))

    w = herc_optimization(ml_edhec_data, rm=l2_loss, linkage_method="ward")
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0.0)


def test_nco_auto_clusters_and_dbht(edhec_data):
    w_auto = nco_optimization(edhec_data, linkage_method="ward")
    assert np.isclose(w_auto.sum(), 1.0)
    assert np.all(w_auto >= -1e-10)

    w_dbht = herc_optimization(
        edhec_data, codependence="abs_pearson", clustering="DBHT", rm="MV"
    )
    assert np.isclose(w_dbht.sum(), 1.0)
    assert np.all(w_dbht >= 0.0)


def test_nco_cross_validation(stocks_data):
    # PyfolioAnalytics
    w_py = nco_optimization(stocks_data, linkage_method="ward", max_clusters=3)

    # Riskfolio-Lib
    port = rp.HCPortfolio(returns=stocks_data)
    w_rp = port.optimization(
        model="NCO",
        codependence="pearson",
        rm="MV",
        linkage="ward",
        max_k=3,
        leaf_order=True,
    )

    # Parity check
    np.testing.assert_allclose(w_py.values, w_rp.values.flatten(), atol=0.1)
