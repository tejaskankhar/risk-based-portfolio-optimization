import numpy as np
import pandas as pd
import cvxpy as cp


def mean_variance_optimization(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    allow_short: bool = False
) -> pd.Series:
    """
    Compute the Minimum Variance Portfolio (MVP).

    Parameters
    ----------
    expected_returns : pd.Series
        Expected returns of assets (not used in MVP but kept for extensibility).
    covariance : pd.DataFrame
        Covariance matrix of asset returns.
    allow_short : bool
        Whether short-selling is allowed.

    Returns
    -------
    pd.Series
        Optimal portfolio weights.
    """
    n_assets = len(covariance)
    cov_matrix = covariance.values

    # Decision variable: asset weights
    weights = cp.Variable(n_assets)

    # Portfolio variance objective
    portfolio_variance = cp.quad_form(weights, cov_matrix)
    objective = cp.Minimize(portfolio_variance)

    # Constraints
    constraints = [cp.sum(weights) == 1]

    if not allow_short:
        constraints.append(weights >= 0)

    # Solve optimization
    problem = cp.Problem(objective, constraints)
    problem.solve()

    return pd.Series(weights.value, index=covariance.columns)


def equal_risk_contribution(
    covariance: pd.DataFrame,
    max_iter: int = 1000,
    tol: float = 1e-8
) -> pd.Series:
    """
    Compute Equal Risk Contribution (ERC) portfolio weights
    using an iterative algorithm.

    Parameters
    ----------
    covariance : pd.DataFrame
        Covariance matrix of asset returns.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance.

    Returns
    -------
    pd.Series
        ERC portfolio weights.
    """
    cov = covariance.values
    n_assets = cov.shape[0]

    # Initialize equal weights
    weights = np.ones(n_assets) / n_assets

    for _ in range(max_iter):
        portfolio_var = weights.T @ cov @ weights
        marginal_risk = cov @ weights
        risk_contribution = weights * marginal_risk

        # Target risk contribution
        target = portfolio_var / n_assets

        # Update weights
        weights = weights * (target / risk_contribution)

        # Normalize weights
        weights = weights / weights.sum()

        # Check convergence
        if np.max(np.abs(risk_contribution - target)) < tol:
            break

    return pd.Series(weights, index=covariance.columns)


def portfolio_performance(
    weights: pd.Series,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0
) -> dict:
    """
    Compute portfolio performance metrics.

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
    dict
        Dictionary containing return, volatility, and Sharpe ratio.
    """
    port_return = np.dot(weights, expected_returns)
    port_variance = weights.T @ covariance.values @ weights
    port_volatility = np.sqrt(port_variance)

    sharpe = (port_return - risk_free_rate) / port_volatility

    return {
        "return": port_return,
        "volatility": port_volatility,
        "sharpe_ratio": sharpe
    }
