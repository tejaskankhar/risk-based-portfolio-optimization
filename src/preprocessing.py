

import pandas as pd
import numpy as np


def clean_returns(
    returns: pd.DataFrame,
    method: str = "drop"
) -> pd.DataFrame:
    """
    Clean return data by handling missing values.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return data.
    method : str
        'drop' to drop rows with NaNs,
        'fill' to forward-fill then drop remaining NaNs.

    Returns
    -------
    pd.DataFrame
        Cleaned returns DataFrame.
    """
    if method == "drop":
        cleaned = returns.dropna(how="any")

    elif method == "fill":
        cleaned = returns.fillna(method="ffill").dropna(how="any")

    else:
        raise ValueError("method must be 'drop' or 'fill'")

    return cleaned


def winsorize_returns(
    returns: pd.DataFrame,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99
) -> pd.DataFrame:
    """
    Winsorize returns to limit the effect of extreme outliers.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return data.
    lower_quantile : float
        Lower quantile cutoff.
    upper_quantile : float
        Upper quantile cutoff.

    Returns
    -------
    pd.DataFrame
        Winsorized returns DataFrame.
    """
    lower = returns.quantile(lower_quantile)
    upper = returns.quantile(upper_quantile)

    winsorized = returns.clip(lower=lower, upper=upper, axis=1)

    return winsorized


def standardize_returns(
    returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Standardize returns to zero mean and unit variance.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return data.

    Returns
    -------
    pd.DataFrame
        Standardized returns DataFrame.
    """
    mean = returns.mean()
    std = returns.std()

    standardized = (returns - mean) / std

    return standardized