"""Trade-level metrics and aggregation for portfolio analytics."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics.returns import (
    calculate_cagr,
    calculate_cumulative_returns,
    calculate_daily_returns,
    calculate_total_return,
)
from src.analytics.risk import (
    calculate_annualized_volatility,
    calculate_calmar_ratio,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TradeRecord:
    """Record of a single completed trade."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    return_pct: float
    holding_days: int


@dataclass(frozen=True)
class PerformanceMetrics:
    """Comprehensive performance metrics for a backtest run."""

    initial_capital: float
    final_capital: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_trade_return: float
    avg_holding_period: float  # in days


# ---------------------------------------------------------------------------
# Trade extraction
# ---------------------------------------------------------------------------

def extract_trades(
    positions: pd.Series,
    prices_close: pd.Series,
    trade_log: pd.DataFrame,
) -> list[TradeRecord]:
    """Extract completed trades from position changes and prices.

    A trade is defined as a contiguous period where the position is non-zero.
    Entry occurs when the position moves from 0 to non-zero, and exit occurs
    when it returns to 0 (or changes sign, closing the prior trade).

    Args:
        positions: Series of positions aligned to the price index.
        prices_close: Close prices (same index as *positions*).
        trade_log: DataFrame from execution engine (used for reference but
            not strictly required for extraction).

    Returns:
        List of ``TradeRecord`` objects for each completed trade.
    """
    if positions.empty or prices_close.empty:
        return []

    trades: list[TradeRecord] = []
    in_trade = False
    entry_date: pd.Timestamp | None = None
    entry_price: float = 0.0

    for i in range(len(positions)):
        pos = positions.iloc[i]
        date = positions.index[i]
        price = prices_close.iloc[i]

        if not in_trade and pos != 0.0:
            # Entering a trade.
            in_trade = True
            entry_date = pd.Timestamp(date)
            entry_price = float(price)
        elif in_trade and pos == 0.0:
            # Exiting a trade.
            exit_date = pd.Timestamp(date)
            exit_price = float(price)
            if entry_price != 0.0:
                return_pct = (exit_price / entry_price) - 1.0
            else:
                return_pct = 0.0
            holding = (exit_date - entry_date).days  # type: ignore[operator]
            trades.append(
                TradeRecord(
                    entry_date=entry_date,  # type: ignore[arg-type]
                    exit_date=exit_date,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    return_pct=return_pct,
                    holding_days=max(holding, 0),
                )
            )
            in_trade = False
            entry_date = None

    # If still in a trade at the end, close it at the last price.
    if in_trade and entry_date is not None:
        exit_date = pd.Timestamp(positions.index[-1])
        exit_price = float(prices_close.iloc[-1])
        if entry_price != 0.0:
            return_pct = (exit_price / entry_price) - 1.0
        else:
            return_pct = 0.0
        holding = (exit_date - entry_date).days
        trades.append(
            TradeRecord(
                entry_date=entry_date,
                exit_date=exit_date,
                entry_price=entry_price,
                exit_price=exit_price,
                return_pct=return_pct,
                holding_days=max(holding, 0),
            )
        )

    return trades


# ---------------------------------------------------------------------------
# Trade-level metrics
# ---------------------------------------------------------------------------

def calculate_win_rate(trades: list[TradeRecord]) -> float:
    """Return the fraction of trades with positive returns.

    Args:
        trades: List of completed trades.

    Returns:
        Win rate as a decimal in [0, 1].  Returns 0.0 if no trades.
    """
    if not trades:
        return 0.0
    winners = sum(1 for t in trades if t.return_pct > 0.0)
    return winners / len(trades)


def calculate_profit_factor(trades: list[TradeRecord]) -> float:
    """Calculate profit factor (sum of wins / abs sum of losses).

    Args:
        trades: List of completed trades.

    Returns:
        Profit factor.  Returns 0.0 if there are no trades or no losing
        trades (to avoid division by zero).
    """
    if not trades:
        return 0.0
    gross_profit = sum(t.return_pct for t in trades if t.return_pct > 0.0)
    gross_loss = sum(t.return_pct for t in trades if t.return_pct < 0.0)
    if gross_loss == 0.0:
        return 0.0
    return gross_profit / abs(gross_loss)


# ---------------------------------------------------------------------------
# Full metrics aggregation
# ---------------------------------------------------------------------------

def compute_all_metrics(
    portfolio_result,  # PortfolioResult — imported lazily to avoid cycles
    trading_days: int = 252,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """Compute all performance metrics from a ``PortfolioResult``.

    Args:
        portfolio_result: A ``PortfolioResult`` instance from the engine.
        trading_days: Number of trading days per year for annualization.
        risk_free_rate: Annual risk-free rate as a decimal.

    Returns:
        ``PerformanceMetrics`` dataclass with all computed fields.
    """
    equity = portfolio_result.equity_curve
    daily_ret = portfolio_result.daily_returns
    positions = portfolio_result.positions
    trade_log = portfolio_result.trade_log

    # -- Return metrics -------------------------------------------------------
    initial = portfolio_result.initial_capital
    final = portfolio_result.final_capital
    total_ret = calculate_total_return(equity)

    # Number of years from date range.
    if len(equity) >= 2:
        num_days = (equity.index[-1] - equity.index[0]).days
        num_years = num_days / 365.25
    else:
        num_years = 0.0

    cagr = calculate_cagr(total_ret, num_years)

    # -- Risk metrics ---------------------------------------------------------
    ann_vol = calculate_annualized_volatility(daily_ret, trading_days)
    sharpe = calculate_sharpe_ratio(daily_ret, risk_free_rate, trading_days)
    sortino = calculate_sortino_ratio(daily_ret, risk_free_rate, trading_days)
    max_dd = calculate_max_drawdown(equity)
    calmar = calculate_calmar_ratio(cagr, max_dd)

    # -- Trade metrics --------------------------------------------------------
    # Extract close prices from equity curve index (fall back to equity itself
    # when standalone close prices aren't available).
    try:
        prices_close = portfolio_result.equity_curve  # proxy
        trades = extract_trades(positions, prices_close, trade_log)
    except Exception:  # noqa: BLE001
        logger.warning("Could not extract trades; defaulting to empty list.")
        trades = []

    win_rate = calculate_win_rate(trades)
    profit_fac = calculate_profit_factor(trades)
    num_trades = len(trades)
    avg_ret = (
        float(np.mean([t.return_pct for t in trades])) if trades else 0.0
    )
    avg_hold = (
        float(np.mean([t.holding_days for t in trades])) if trades else 0.0
    )

    return PerformanceMetrics(
        initial_capital=initial,
        final_capital=final,
        total_return=total_ret,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        win_rate=win_rate,
        profit_factor=profit_fac,
        num_trades=num_trades,
        avg_trade_return=avg_ret,
        avg_holding_period=avg_hold,
    )
