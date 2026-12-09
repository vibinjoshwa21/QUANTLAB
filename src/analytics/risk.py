"""Risk metrics for portfolio analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_annualized_volatility(
    daily_returns: pd.Series,
    trading_days: int = 252,
) -> float:
    """Calculate annualized volatility of daily returns.

    Args:
        daily_returns: Series of daily returns.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized volatility as a decimal.
        Returns 0.0 if fewer than 2 observations.
    """
    if len(daily_returns) < 2:
        return 0.0
    return float(daily_returns.std(ddof=1) * np.sqrt(trading_days))


def calculate_sharpe_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> float:
    """Calculate the annualized Sharpe ratio.

    Formula::

        excess_mean = mean(daily_returns) - risk_free_rate / trading_days
        sharpe = (excess_mean * trading_days) / (std * sqrt(trading_days))

    Args:
        daily_returns: Series of daily returns.
        risk_free_rate: Annual risk-free rate as a decimal.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized Sharpe ratio.  Returns 0.0 when standard deviation is
        zero or there are fewer than 2 observations.
    """
    if len(daily_returns) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days
    excess = daily_returns - daily_rf
    std = float(excess.std(ddof=1))
    if std == 0.0:
        return 0.0
    excess_mean = float(excess.mean())
    return (excess_mean * trading_days) / (std * np.sqrt(trading_days))


def calculate_sortino_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> float:
    """Calculate the annualized Sortino ratio.

    Uses downside deviation (std of negative excess returns) instead of
    total standard deviation.

    Args:
        daily_returns: Series of daily returns.
        risk_free_rate: Annual risk-free rate as a decimal.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized Sortino ratio.  Returns 0.0 when downside deviation
        is zero or there are fewer than 2 observations.
    """
    if len(daily_returns) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days
    excess = daily_returns - daily_rf
    downside = excess[excess < 0.0]
    if len(downside) < 1:
        return 0.0
    downside_std = float(downside.std(ddof=1))
    if downside_std == 0.0 or np.isnan(downside_std):
        return 0.0
    excess_mean = float(excess.mean())
    return (excess_mean * trading_days) / (downside_std * np.sqrt(trading_days))


def calculate_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """Calculate the running drawdown from peak for an equity curve.

    Drawdown values are expressed as positive decimals (e.g. 0.10 means
    the portfolio is 10% below its peak).

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Series of drawdown values (non-negative).
    """
    if equity_curve.empty:
        return pd.Series(dtype=float)
    running_max = equity_curve.cummax()
    drawdown = (running_max - equity_curve) / running_max
    # Replace NaN/inf that may arise from a zero running max.
    drawdown = drawdown.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return drawdown


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown from an equity curve.

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Maximum drawdown as a positive decimal (e.g. 0.15 for 15%).
        Returns 0.0 for empty series.
    """
    if equity_curve.empty:
        return 0.0
    dd = calculate_drawdown_series(equity_curve)
    return float(dd.max())


def calculate_calmar_ratio(cagr: float, max_drawdown: float) -> float:
    """Calculate the Calmar ratio (CAGR / max drawdown).

    Args:
        cagr: Compound annual growth rate as a decimal.
        max_drawdown: Maximum drawdown as a positive decimal.

    Returns:
        Calmar ratio.  Returns 0.0 if *max_drawdown* is zero.
    """
    if max_drawdown == 0.0:
        return 0.0
    return cagr / max_drawdown
