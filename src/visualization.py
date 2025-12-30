import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

def plot_price_series(
    prices: pd.DataFrame,
    title: str = "Asset Price Evolution"
):
    """
    Plot price time series for multiple assets.
    """
    prices.plot(figsize=(10, 6))
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_return_distribution(
    returns: pd.DataFrame,
    bins: int = 50,
    title: str = "Return Distributions"
):
    """
    Plot histogram of asset return distributions.
    """
    returns.hist(bins=bins, figsize=(10, 6))
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(
    returns: pd.DataFrame,
    title: str = "Correlation Matrix"
):
    """
    Plot correlation heatmap of asset returns.
    """
    corr = returns.corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(corr)
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title(title)
    plt.tight_layout()
    plt.show()



def plot_portfolio_weights(
    weights: pd.Series,
    title: str = "Portfolio Weights"
):
    """
    Plot portfolio asset weights.
    """
    weights.plot(kind="bar", figsize=(8, 5))
    plt.title(title)
    plt.ylabel("Weight")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_cumulative_returns(
    portfolio_returns: pd.Series,
    title: str = "Cumulative Portfolio Returns"
):
    """
    Plot cumulative returns of a portfolio.
    """
    cumulative = (1 + portfolio_returns).cumprod()

    plt.figure(figsize=(10, 6))
    plt.plot(cumulative)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Cumulative Growth")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
def plot_correlation_heatmap(prices: pd.DataFrame, title: str = "Return Correlation Heatmap"):
    returns = prices.pct_change().dropna()
    corr = returns.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_rolling_volatility(returns: pd.DataFrame, window: int = 60, title: str = "Rolling Volatility"):
    # returns: daily returns DataFrame
    roll_vol = returns.rolling(window).std() * np.sqrt(252)  # annualized
    plt.figure(figsize=(10, 6))
    for col in roll_vol.columns:
        plt.plot(roll_vol.index, roll_vol[col], label=col, lw=1)
    plt.legend(loc="upper left", ncol=2)
    plt.title(title + f" (window={window})")
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_drawdowns(cumulative_returns: pd.Series, title: str = "Drawdown"):
    # cumulative_returns: series of cumulative returns (1+returns).cumprod() or portfolio value normalized to 1
    cum = cumulative_returns
    peak = cum.cummax()
    drawdown = (cum - peak) / peak
    plt.figure(figsize=(10,4))
    plt.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.4)
    plt.plot(drawdown.index, drawdown.values, color="red", lw=1)
    md = drawdown.min()
    md_date = drawdown.idxmin()
    plt.title(f"{title} (max drawdown {md:.1%} on {md_date.date()})")
    plt.ylabel("Drawdown")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_efficient_frontier(prices: pd.DataFrame, n_portfolios: int = 5000, title: str = "Monte Carlo Efficient Frontier"):
    # Monte Carlo random portfolios
    returns = prices.pct_change().dropna()
    mu = returns.mean() * 252
    cov = returns.cov() * 252
    n_assets = returns.shape[1]
    results = np.zeros((3, n_portfolios))
    weights_record = []
    for i in range(n_portfolios):
        w = np.random.rand(n_assets)
        w /= w.sum()
        port_ret = w.dot(mu)
        port_vol = np.sqrt(w.T.dot(cov).dot(w))
        sharpe = port_ret / port_vol if port_vol != 0 else 0
        results[0,i] = port_vol
        results[1,i] = port_ret
        results[2,i] = sharpe
        weights_record.append(w)
    plt.figure(figsize=(10,6))
    sc = plt.scatter(results[0], results[1], c=results[2], cmap="viridis", s=8)
    plt.colorbar(sc, label="Sharpe")
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return results, np.array(weights_record)  # useful for selecting candidate portfolios

def plot_risk_contribution(weights: np.ndarray, cov: pd.DataFrame, asset_names=None, title: str = "Marginal Risk Contribution"):
    # weights: 1D array matching cov columns
    w = np.array(weights)
    sigma = np.sqrt(w.T.dot(cov).dot(w))
    mrc = cov.dot(w) / sigma          # marginal risk contributions
    contrib = w * mrc                 # component risk contributions
    pct_contrib = contrib / contrib.sum()
    if asset_names is None:
        asset_names = cov.columns
    plt.figure(figsize=(8,4))
    sns.barplot(x=list(asset_names), y=pct_contrib)
    plt.ylabel("Fraction of Portfolio Volatility")
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()