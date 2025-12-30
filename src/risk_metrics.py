import numpy as np
import pandas as pd


def portfolio_volatility(
    weights: pd.Series,
    covariance: pd.DataFrame
) -> float:
    """
    Compute portfolio volatility.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights.
    covariance : pd.DataFrame
        Covariance matrix of asset returns.

    Returns
    -------
    float
        Portfolio volatility.
    """
    variance = weights.T @ covariance.values @ weights
    return np.sqrt(variance)


def portfolio_return(
    weights: pd.Series,
    expected_returns: pd.Series
) -> float:
    """
    Compute expected portfolio return.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights.
    expected_returns : pd.Series
        Expected asset returns.

    Returns
    -------
    float
        Expected portfolio return.
    """
    return np.dot(weights, expected_returns)


def sharpe_ratio(
    weights: pd.Series,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0
) -> float:
    """
    Compute Sharpe Ratio of a portfolio.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights.
    expected_returns : pd.Series
        Expected asset returns.
    covariance : pd.DataFrame
        Covariance matrix.
    risk_free_rate : float
        Risk-free rate.

    Returns
    -------
    float
        Sharpe ratio.
    """
    ret = portfolio_return(weights, expected_returns)
    vol = portfolio_volatility(weights, covariance)

    return (ret - risk_free_rate) / vol


def max_drawdown(
    returns: pd.Series
) -> float:
    """
    Compute maximum drawdown from a return series.

    Parameters
    ----------
    returns : pd.Series
        Portfolio return series.

    Returns
    -------
    float
        Maximum drawdown.
    """
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak

    return drawdown.min()


def value_at_risk(
    returns: pd.Series,
    confidence_level: float = 0.95
) -> float:
    """
    Compute historical Value at Risk (VaR).

    Parameters
    ----------
    returns : pd.Series
        Portfolio return series.
    confidence_level : float
        Confidence level (e.g., 0.95).

    Returns
    -------
    float
        Value at Risk.
    """
    return np.percentile(returns, (1 - confidence_level) * 100)


def conditional_value_at_risk(
    returns: pd.Series,
    confidence_level: float = 0.95
) -> float:
    """
    Compute Conditional Value at Risk (CVaR / Expected Shortfall).

    Parameters
    ----------
    returns : pd.Series
        Portfolio return series.
    confidence_level : float
        Confidence level.

    Returns
    -------
    float
        Conditional Value at Risk.
    """
    var = value_at_risk(returns, confidence_level)
    return returns[returns <= var].mean()
