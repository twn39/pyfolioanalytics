import numpy as np
import pandas as pd

from pyfolioanalytics.rmt import (
    bootstrap_uncertainty_set,
    denoise_covariance,
    detone_covariance,
    gerber_statistic,
)


def test_marchenko_pastur_denoising():
    # Setup random data with high noise to signal ratio
    np.random.seed(42)
    # T > N for standard MP, but let's use a case where noise is visible
    T, N = 500, 100
    # True signal: only 2 large components
    signal_core = np.random.randn(T, 2) @ np.random.randn(2, N) * 0.5
    # Lots of pure noise
    noise = np.random.randn(T, N)
    X = signal_core + noise

    sigma = np.cov(X, rowvar=False)
    q = T / N

    # Denoise fixed
    sigma_denoised = denoise_covariance(sigma, q, method="fixed")

    assert sigma_denoised.shape == (N, N)
    # Check if eigenvalues changed
    vals_raw = np.linalg.eigvalsh(sigma)
    vals_denoised = np.linalg.eigvalsh(sigma_denoised)

    # In MP denoising, many small eigenvalues are replaced by their average
    # This should change the spectrum
    assert not np.allclose(vals_raw, vals_denoised)

    # Standard deviation should be preserved on diagonal
    std_raw = np.sqrt(np.diag(sigma))
    std_denoised = np.sqrt(np.diag(sigma_denoised))
    np.testing.assert_allclose(std_raw, std_denoised, atol=1e-10)


def test_denoise_method_spectral():
    np.random.seed(42)
    # Use small T/N to ensure lots of noise eigenvalues
    T, N = 100, 50
    X = np.random.randn(T, N)
    sigma = np.cov(X, rowvar=False)
    q = T / N

    sigma_denoised = denoise_covariance(sigma, q, method="spectral")
    vals = np.linalg.eigvalsh(sigma_denoised)
    # Some should be very small (epsilon = 1e-10)
    assert np.any(np.abs(vals) < 1e-8)


def test_denoise_method_shrunk_and_correlation():
    np.random.seed(42)
    T, N = 100, 20
    X = np.random.randn(T, N)
    sigma = np.cov(X, rowvar=False)
    q = T / N
    corr = np.corrcoef(X, rowvar=False)

    sigma_denoised_shrunk = denoise_covariance(sigma, q, method="shrunk", alpha=0.5)
    assert sigma_denoised_shrunk.shape == (N, N)

    # Test is_correlation=True
    corr_denoised = denoise_covariance(corr, q, is_correlation=True)
    np.testing.assert_allclose(np.diag(corr_denoised), 1.0, atol=1e-10)


def test_denoise_fallback():
    np.random.seed(42)
    T, N = 100, 2
    # Create very clean signal (no noise) to trigger n_noise == 0 fallback
    X = np.random.randn(T, 1) @ np.ones((1, N)) * 10
    sigma = np.cov(X, rowvar=False)
    q = T / N

    # If no eigenvalues are classified as noise, it should fallback or return original
    sigma_denoised = denoise_covariance(sigma, q, method="fixed")
    assert sigma_denoised.shape == (N, N)


def test_gerber_statistic():
    np.random.seed(42)
    T, N = 50, 3
    R = pd.DataFrame(np.random.randn(T, N), columns=["A", "B", "C"])

    # Method 0
    cov_0 = gerber_statistic(R, method=0)
    assert cov_0.shape == (3, 3)

    # Method 1
    cov_1 = gerber_statistic(R, method=1)
    assert cov_1.shape == (3, 3)

    # Method 2, with standardize
    cov_2 = gerber_statistic(R, method=2, standardize=True)
    assert cov_2.shape == (3, 3)

    import pytest

    with pytest.raises(ValueError):
        gerber_statistic(R, method=3)


def test_detone_covariance():
    # Correlated 1-factor covariance matrix with strong market mode
    std = np.array([2.0, 1.5, 1.0, 0.5])
    corr = np.full((4, 4), 0.8)
    np.fill_diagonal(corr, 1.0)
    sigma = corr * np.outer(std, std)

    detoned = detone_covariance(sigma, n_components=1)
    vals = np.linalg.eigvalsh(detoned)
    assert np.min(vals) > 0
    # Removing the market correlation mode strongly reduces the top eigenvalue
    assert np.max(vals) < np.max(np.linalg.eigvalsh(sigma)) * 0.5
    # Correlation-space detoning with is_correlation=True floors the top corr eigenvalue
    detoned_corr = detone_covariance(corr, n_components=1, is_correlation=True)
    corr_vals = np.linalg.eigvalsh(detoned_corr)
    assert np.isclose(np.min(corr_vals), 1e-8, atol=1e-10)
    assert np.allclose(corr_vals[1:], 0.2, atol=1e-10)


def test_bootstrap_uncertainty_set():
    np.random.seed(42)
    T, N = 50, 2
    R = pd.DataFrame(np.random.randn(T, N), columns=["A", "B"])

    res = bootstrap_uncertainty_set(R, n_sim=10, random_state=42)
    assert "mu_lb" in res
    assert "mu_ub" in res
    assert "mu_cov" in res
    assert "sigma_cov" in res

    assert res["mu_lb"].shape == (N,)
    assert res["mu_cov"].shape == (N, N)
    assert res["sigma_cov"].shape == (N * N, N * N)
