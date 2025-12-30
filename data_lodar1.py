import pandas as pd
import numpy as np

prices = pd.read_csv(
    'data/raw/asset_prices.csv',
    index_col='Date',
    parse_dates=True
)

log_returns = np.log(prices / prices.shift(1))
log_returns.dropna(inplace=True)

log_returns.to_csv('data/processed/returns.csv')