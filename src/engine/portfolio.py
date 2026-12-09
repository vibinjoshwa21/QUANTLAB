"""Portfolio simulation – turns positions and prices into an equity curve.

Given a price series, an already-shifted position series (from
:func:`engine.execution.apply_execution_timing`), and a cost model, this
module computes daily returns (gross and net of costs), the equity curve,
and aggregated cost information.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.engine.costs import TransactionCosts

logger = logging.getLogger(__name__)


@dataclass
class PortfolioResult:
    """Complete output of a portfolio simulation.

    Attributes:
        equity_curve: Daily portfolio value starting from *initial_capital*.
        daily_returns: Daily portfolio returns **net** of transaction costs.
        gross_returns: Daily portfolio returns **before** transaction costs.
        cumulative_returns: ``(1 + net_return).cumprod()`` series.
        positions: The position series that was used.
        trade_log: Trade-level log produced by the execution layer.
        transaction_costs: Daily cost series (decimal fractions).
        total_costs: Lifetime transaction costs in **currency** terms.
        initial_capital: Starting portfolio value.
        final_capital: Ending portfolio value.
    """

    equity_curve: pd.Series
    daily_returns: pd.Series
    gross_returns: pd.Series
    cumulative_returns: pd.Series
    positions: pd.Series
    trade_log: pd.DataFrame
    transaction_costs: pd.Series
    total_costs: float
    initial_capital: float
    final_capital: float


def simulate_portfolio(
    prices: pd.DataFrame,
    positions: pd.Series,
    position_changes: pd.Series,
    costs: TransactionCosts,
    initial_capital: float = 100_000.0,
    trade_log: pd.DataFrame | None = None,
) -> PortfolioResult:
    """Simulate a portfolio given shifted positions and a cost model.

    Parameters
    ----------
    prices : pd.DataFrame
        OHLCV DataFrame with at least a ``Close`` column and a
        ``DatetimeIndex``.
    positions : pd.Series
        Position series **already shifted** (output of
        :func:`execution.apply_execution_timing`).
    position_changes : pd.Series
        Absolute position changes (output of
        :func:`execution.apply_execution_timing`).
    costs : TransactionCosts
        Transaction-cost specification.
    initial_capital : float, default 100 000
        Starting portfolio value.
    trade_log : pd.DataFrame, optional
        Trade log from the execution layer, stored verbatim in the result.

    Returns
    -------
    PortfolioResult

    Notes
    -----
    Return arithmetic:

    .. code-block:: text

        asset_return[t] = Close[t] / Close[t-1] - 1
        gross_return[t] = asset_return[t] * position[t]
        cost[t]         = |Δposition[t]| * cost_rate
        net_return[t]   = gross_return[t] - cost[t]
        equity[t]       = initial_capital * Π(1 + net_return)

    The first day's asset return (NaN from ``pct_change``) is replaced
    with 0.  If the final position is non-zero, an additional liquidation
    cost is added on the last day.
    """
    if initial_capital <= 0:
        raise ValueError(
            f"initial_capital must be positive, got {initial_capital}"
        )

    # ---- Handle degenerate inputs ----
    if prices.empty or positions.empty:
        return _empty_result(initial_capital, trade_log)

    # ---- Asset returns (day-over-day) ----
    close = prices["Close"]
    asset_returns = close.pct_change()
    asset_returns.iloc[0] = 0.0  # first day has no prior close

    # ---- Align positions & changes to price index ----
    positions_aligned = positions.reindex(close.index, fill_value=0.0)
    changes_aligned = position_changes.reindex(close.index, fill_value=0.0)

    # ---- Gross returns ----
    gross_returns = asset_returns * positions_aligned

    # ---- Transaction costs ----
    cost_series = costs.calculate_costs(changes_aligned)

    # ---- Final liquidation cost ----
    final_position = positions_aligned.iloc[-1] if len(positions_aligned) > 0 else 0.0
    if final_position != 0.0:
        liquidation_cost = abs(final_position) * costs.total_cost_rate
        cost_series.iloc[-1] = cost_series.iloc[-1] + liquidation_cost
        logger.debug(
            "Added liquidation cost of %.6f on final day (position=%.4f)",
            liquidation_cost,
            final_position,
        )

    # ---- Net returns ----
    net_returns = gross_returns - cost_series

    # ---- Cumulative returns & equity curve ----
    cumulative_returns = (1.0 + net_returns).cumprod()
    equity_curve = initial_capital * cumulative_returns

    # ---- Total costs in currency ----
    # Sum costs weighted by running equity to get approximate currency cost.
    # A simpler (and spec-compliant) approach: sum of cost fractions * initial.
    # We use the equity-weighted approach for accuracy:
    #   cost_currency[t] = cost_rate[t] * equity[t-1]
    # But equity[t-1] itself depends on prior costs – so for simplicity and
    # spec compliance we calculate as: sum of (cost_series * equity at start
    # of day).  The start-of-day equity is equity_curve shifted by one day.
    equity_start_of_day = equity_curve.shift(1).fillna(initial_capital)
    total_costs_currency = (cost_series * equity_start_of_day).sum()

    final_capital = equity_curve.iloc[-1] if len(equity_curve) > 0 else initial_capital

    return PortfolioResult(
        equity_curve=equity_curve,
        daily_returns=net_returns,
        gross_returns=gross_returns,
        cumulative_returns=cumulative_returns,
        positions=positions_aligned,
        trade_log=trade_log if trade_log is not None else pd.DataFrame(),
        transaction_costs=cost_series,
        total_costs=float(total_costs_currency),
        initial_capital=initial_capital,
        final_capital=float(final_capital),
    )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _empty_result(
    initial_capital: float,
    trade_log: pd.DataFrame | None,
) -> PortfolioResult:
    """Return a neutral result for empty inputs."""
    empty = pd.Series(dtype=float)
    return PortfolioResult(
        equity_curve=empty,
        daily_returns=empty,
        gross_returns=empty,
        cumulative_returns=empty,
        positions=empty,
        trade_log=trade_log if trade_log is not None else pd.DataFrame(),
        transaction_costs=empty,
        total_costs=0.0,
        initial_capital=initial_capital,
        final_capital=initial_capital,
    )
