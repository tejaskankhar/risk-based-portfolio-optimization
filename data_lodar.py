import yfinance as yf
import pandas as pd

tickers = ['SPY', 'QQQ', 'EFA', 'TLT', 'GLD']

prices = yf.download(
    tickers,
    period='5y',       
    interval='1d',      
    auto_adjust=True   
)['Close']

prices.to_csv('data/raw/asset_prices.csv')