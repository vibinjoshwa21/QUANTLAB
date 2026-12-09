"""Benchmark comparison utilities for portfolio analytics."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics.metrics import PerformanceMetrics, compute_all_metrics
from src.analytics.returns import (
    calculate_cagr,
    calculate_daily_returns,
    calculate_total_return,
)
from src.analytics.risk import (
    calculate_annualized_volatility,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
)
from src.engine.costs import TransactionCosts

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkResult:
    """Result of a benchmark (buy-and-hold) simulation."""

    equity_curve: pd.Series
    daily_returns: pd.Series
    total_return: float
    cagr: float
    sharpe_ratio: float
    max_drawdown: float
    annualized_volatility: float
    transaction_costs_applied: bool
    cost_description: str


@dataclass(frozen=True)
class ComparisonResult:
    """Side-by-side comparison of a strategy against a benchmark."""

    strategy_metrics: PerformanceMetrics
    benchmark: BenchmarkResult
    excess_return: float
    excess_sharpe: float
    tracking_error: float


# ---------------------------------------------------------------------------
# Buy-and-hold benchmark
# ---------------------------------------------------------------------------

def calculate_buy_and_hold(
    prices: pd.DataFrame,
    initial_capital: float = 100_000.0,
    costs: TransactionCosts | None = None,
) -> BenchmarkResult:
    """Calculate a buy-and-hold benchmark from price data.

    The benchmark buys on the first available day, holds through the last
    day, and optionally deducts entry/exit transaction costs.

    Args:
        prices: DataFrame with at least a ``Close`` column and a
            ``DatetimeIndex`` sorted ascending.
        initial_capital: Starting portfolio value.
        costs: Optional transaction cost model.  When provided, an entry
            cost is applied on the first day and an exit cost on the last.

    Returns:
        ``BenchmarkResult`` with the full equity curve and summary stats.
    """
    if prices.empty or "Close" not in prices.columns:
        return BenchmarkResult(
            equity_curve=pd.Series(dtype=float),
            daily_returns=pd.Series(dtype=float),
            total_return=0.0,
            cagr=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            annualized_volatility=0.0,
            transaction_costs_applied=costs is not None,
            cost_description="No data",
        )

    close = prices["Close"].copy()
    daily_ret = calculate_daily_returns(close)

    # Build equity curve --------------------------------------------------
    equity = initial_capital * (1.0 + daily_ret).cumprod()

    # Apply transaction costs (entry on first day, exit on last day) ------
    cost_applied = False
    cost_desc = "No transaction costs applied."
    if costs is not None:
        cost_rate = costs.total_cost_rate
        # Entry cost reduces the invested capital on day 1.
        entry_cost = initial_capital * cost_rate
        # Exit cost reduces the final value.
        exit_cost = equity.iloc[-1] * cost_rate if len(equity) > 0 else 0.0

        # Scale entire equity curve down by entry cost fraction.
        equity = equity * (1.0 - cost_rate)
        # Deduct exit cost from the last point.
        if len(equity) > 0:
            equity.iloc[-1] -= exit_cost * (1.0 - cost_rate)

        cost_applied = True
        cost_desc = (
            f"Entry cost: {cost_rate*100:.4f}% of capital "
            f"({entry_cost:,.2f}). "
            f"Exit cost: {cost_rate*100:.4f}% of final value "
            f"({exit_cost:,.2f}). "
            f"Commission: {costs.commission_bps} bps, "
            f"Slippage: {costs.slippage_bps} bps."
        )

    # Recompute daily returns from (possibly adjusted) equity curve.
    adj_daily_ret = calculate_daily_returns(equity)

    # Summary statistics ---------------------------------------------------
    total_ret = calculate_total_return(equity)
    if len(equity) >= 2:
        num_days = (equity.index[-1] - equity.index[0]).days
        num_years = num_days / 365.25
    else:
        num_years = 0.0
    cagr = calculate_cagr(total_ret, num_years)
    sharpe = calculate_sharpe_ratio(adj_daily_ret)
    max_dd = calculate_max_drawdown(equity)
    ann_vol = calculate_annualized_volatility(adj_daily_ret)

    return BenchmarkResult(
        equity_curve=equity,
        daily_returns=adj_daily_ret,
        total_return=total_ret,
        cagr=cagr,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        annualized_volatility=ann_vol,
        transaction_costs_applied=cost_applied,
        cost_description=cost_desc,
    )


# ---------------------------------------------------------------------------
# Strategy vs benchmark comparison
# ---------------------------------------------------------------------------

def compare_strategy_to_benchmark(
    portfolio_result,  # PortfolioResult — imported lazily to avoid cycles
    benchmark: BenchmarkResult,
    trading_days: int = 252,
    risk_free_rate: float = 0.0,
) -> ComparisonResult:
    """Compare a strategy's portfolio result against a benchmark.

    Args:
        portfolio_result: ``PortfolioResult`` from the backtesting engine.
        benchmark: ``BenchmarkResult`` from :func:`calculate_buy_and_hold`.
        trading_days: Number of trading days per year.
        risk_free_rate: Annual risk-free rate as a decimal.

    Returns:
        ``ComparisonResult`` with excess return, excess Sharpe, and
        tracking error.
    """
    strategy_metrics = compute_all_metrics(
        portfolio_result,
        trading_days=trading_days,
        risk_free_rate=risk_free_rate,
    )

    excess_return = strategy_metrics.total_return - benchmark.total_return
    excess_sharpe = strategy_metrics.sharpe_ratio - benchmark.sharpe_ratio

    # Tracking error: annualized std of return differences.
    strat_ret = portfolio_result.daily_returns
    bench_ret = benchmark.daily_returns

    # Align on common dates.
    common_idx = strat_ret.index.intersection(bench_ret.index)
    if len(common_idx) >= 2:
        diff = strat_ret.loc[common_idx] - bench_ret.loc[common_idx]
        tracking_error = float(diff.std(ddof=1) * np.sqrt(trading_days))
    else:
        tracking_error = 0.0

    return ComparisonResult(
        strategy_metrics=strategy_metrics,
        benchmark=benchmark,
        excess_return=excess_return,
        excess_sharpe=excess_sharpe,
        tracking_error=tracking_error,
    )
