

import pandas as pd
import numpy as np
from sklearn.covariance import LedoitWolf


def sample_covariance(
    returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute the sample covariance matrix of asset returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Cleaned asset return data.

    Returns
    -------
    pd.DataFrame
        Sample covariance matrix.
    """
    cov = returns.cov()
    return cov


def shrinkage_covariance(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf"
) -> pd.DataFrame:
    """
    Compute a shrinkage-based covariance matrix to reduce estimation noise.

    Parameters
    ----------
    returns : pd.DataFrame
        Cleaned asset return data.
    method : str
        Shrinkage method to use. Currently supports:
        - 'ledoit_wolf'

    Returns
    -------
    pd.DataFrame
        Shrinkage covariance matrix.
    """
    if method == "ledoit_wolf":
        lw = LedoitWolf()
        lw.fit(returns.values)
        cov = pd.DataFrame(
            lw.covariance_,
            index=returns.columns,
            columns=returns.columns
        )
    else:
        raise ValueError("Unsupported shrinkage method")

    return cov


def annualize_covariance(
    cov: pd.DataFrame,
    periods_per_year: int = 252
) -> pd.DataFrame:
    """
    Annualize a covariance matrix.

    Parameters
    ----------
    cov : pd.DataFrame
        Covariance matrix.
    periods_per_year : int
        Number of return periods per year (252 for daily data).

    Returns
    -------
    pd.DataFrame
        Annualized covariance matrix.
    """
    return cov * periods_per_year