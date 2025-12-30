import pandas as pd
import numpy as np


def load_price_data(
    file_path: str = "data/processed/return.csv",
    date_column: str = "Date"
) -> pd.DataFrame:
    """
    Load asset price data from CSV.

    Parameters
    ----------
    file_path : str
        Path to CSV file containing asset prices.
    date_column : str
        Name of the date column.
    Returns
    -------
    pd.DataFrame
        DataFrame indexed by date with asset prices.
    """
    prices = pd.read_csv(
        file_path,
        parse_dates=[date_column],
        index_col=date_column
    )

    
    prices.sort_index(inplace=True)

    
    prices.dropna(how="all", inplace=True)

    return prices


def compute_returns(
    prices: pd.DataFrame,
    method: str = "log"
) -> pd.DataFrame:
    """
    Compute asset returns from price data.

    Parameters
    ----------
    prices : pd.DataFrame
        Asset price data indexed by date.
    method : str
        'log' for log returns, 'simple' for simple returns.

    Returns
    -------
    pd.DataFrame
        Cleaned returns DataFrame.
    """
    if method == "log":
    
        returns = np.log(prices / prices.shift(1))

    elif method == "simple":
       
        returns = prices.pct_change()

    else:
        raise ValueError("method must be 'log' or 'simple'")

   
    returns.dropna(inplace=True)

    return returns