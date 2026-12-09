"""Return calculation utilities for portfolio analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_daily_returns(prices: pd.Series) -> pd.Series:
    """Calculate daily percentage returns from a price series.

    Args:
        prices: Series of asset prices indexed by date.

    Returns:
        Series of daily returns with the first value set to 0.0.
    """
    if prices.empty:
        return pd.Series(dtype=float)
    returns = prices.pct_change()
    returns.iloc[0] = 0.0
    return returns


def calculate_cumulative_returns(daily_returns: pd.Series) -> pd.Series:
    """Calculate cumulative returns from daily returns.

    Uses the formula: ``(1 + r).cumprod() - 1``.

    Args:
        daily_returns: Series of daily returns.

    Returns:
        Series of cumulative returns.
    """
    if daily_returns.empty:
        return pd.Series(dtype=float)
    return (1.0 + daily_returns).cumprod() - 1.0


def calculate_total_return(equity_curve: pd.Series) -> float:
    """Calculate total return from an equity curve.

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Total return as a decimal (e.g. 0.15 for 15%).
        Returns 0.0 for empty series or if the initial value is zero.
    """
    if equity_curve.empty:
        return 0.0
    initial = equity_curve.iloc[0]
    final = equity_curve.iloc[-1]
    if initial == 0.0:
        return 0.0
    return (final / initial) - 1.0


def calculate_cagr(total_return: float, num_years: float) -> float:
    """Calculate compound annual growth rate.

    Args:
        total_return: Total return as a decimal (e.g. 0.15 for 15%).
        num_years: Number of years over which the return was earned.

    Returns:
        CAGR as a decimal.  Returns 0.0 if *num_years* <= 0 or if the
        computation is otherwise undefined (e.g. negative total return
        that would require a complex root).
    """
    if num_years <= 0.0:
        return 0.0
    if total_return < -1.0:
        # Lost more than 100% — CAGR is undefined in real terms.
        return -1.0
    try:
        return (1.0 + total_return) ** (1.0 / num_years) - 1.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def calculate_annualized_return(
    daily_returns: pd.Series,
    trading_days: int = 252,
) -> float:
    """Calculate annualized return from daily returns.

    Annualization is done by scaling the mean daily return:
    ``mean_daily * trading_days``.

    Args:
        daily_returns: Series of daily returns.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized return as a decimal.  Returns 0.0 for empty input.
    """
    if daily_returns.empty:
        return 0.0
    return float(daily_returns.mean() * trading_days)
