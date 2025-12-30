import numpy as np
import pandas as pd


def rolling_backtest(
    returns: pd.DataFrame,
    weight_function,
    window: int = 252,
    rebalance_frequency: int = 21,
    **weight_function_kwargs
) -> pd.Series:
    """
    Perform a rolling-window backtest for a portfolio strategy.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return data (daily), indexed by date.
    weight_function : callable
        Function that computes portfolio weights.
        Must accept a returns DataFrame and return pd.Series of weights.
    window : int
        Lookback window length (in trading days).
    rebalance_frequency : int
        Rebalancing frequency in days.
    **weight_function_kwargs :
        Additional keyword arguments passed to weight_function.

    Returns
    -------
    pd.Series
        Portfolio return series from backtest.
    """
    portfolio_returns = []
    portfolio_dates = []

    for start in range(window, len(returns), rebalance_frequency):
        end = start
        start_window = end - window

        window_returns = returns.iloc[start_window:end]

        # Compute portfolio weights using the provided function
        weights = weight_function(window_returns, **weight_function_kwargs)

        # Apply weights forward until next rebalance
        forward_returns = returns.iloc[end:end + rebalance_frequency]

        for date, row in forward_returns.iterrows():
            portfolio_returns.append(np.dot(weights, row))
            portfolio_dates.append(date)

    return pd.Series(portfolio_returns, index=portfolio_dates)


def compute_turnover(
    weight_history: pd.DataFrame
) -> pd.Series:
    """
    Compute portfolio turnover over time.

    Parameters
    ----------
    weight_history : pd.DataFrame
        DataFrame of portfolio weights over time.

    Returns
    -------
    pd.Series
        Turnover series.
    """
    turnover = weight_history.diff().abs().sum(axis=1)
    return turnover


def equal_weight_portfolio(
    returns: pd.DataFrame
) -> pd.Series:
    """
    Compute equal-weight portfolio weights (benchmark).

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return data.

    Returns
    -------
    pd.Series
        Equal-weight portfolio weights.
    """
    n_assets = returns.shape[1]
    return pd.Series(
        np.ones(n_assets) / n_assets,
        index=returns.columns
    )
