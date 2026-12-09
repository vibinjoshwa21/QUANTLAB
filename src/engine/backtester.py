"""Main backtest orchestrator.

The :class:`Backtester` ties together signal generation, execution timing,
and portfolio simulation into a single ``run()`` call.  It is deliberately
strategy-agnostic: all it knows is the :class:`Strategy` interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.strategies.base import Strategy, StrategySignal
from src.engine.costs import TransactionCosts
from src.engine.execution import apply_execution_timing
from src.engine.portfolio import PortfolioResult, simulate_portfolio

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Complete result of a single backtest run.

    Attributes:
        portfolio: Full portfolio simulation output (equity curve, returns,
            costs, etc.).
        strategy_name: Human-readable strategy name.
        strategy_params: Dictionary of strategy parameters used.
        signal: The raw :class:`StrategySignal` produced by the strategy.
        start_date: First date in the price data.
        end_date: Last date in the price data.
    """

    portfolio: PortfolioResult
    strategy_name: str
    strategy_params: dict[str, Any]
    signal: StrategySignal
    start_date: pd.Timestamp
    end_date: pd.Timestamp


class Backtester:
    """Strategy-agnostic backtesting engine.

    Parameters
    ----------
    costs : TransactionCosts or None
        Transaction-cost model.  If *None*, defaults are used
        (10 bps commission + 5 bps slippage).
    initial_capital : float
        Starting portfolio value in currency units.

    Example
    -------
    >>> from src.engine.backtester import Backtester
    >>> bt = Backtester()
    >>> result = bt.run(prices_df, my_strategy)
    >>> result.portfolio.final_capital
    105432.10
    """

    def __init__(
        self,
        costs: TransactionCosts | None = None,
        initial_capital: float = 100_000.0,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError(
                f"initial_capital must be positive, got {initial_capital}"
            )
        self._costs = costs if costs is not None else TransactionCosts()
        self._initial_capital = initial_capital

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, prices: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        """Run a complete backtest.

        Pipeline
        --------
        1. **Validate** the input prices DataFrame.
        2. **Generate signals** via ``strategy.generate_signals(prices)``.
        3. **Apply execution timing** – shift positions by 1 day.
        4. **Simulate portfolio** with costs and compounding.
        5. **Return** a :class:`BacktestResult` with everything attached.

        Parameters
        ----------
        prices : pd.DataFrame
            OHLCV DataFrame with a ``DatetimeIndex`` and at least a
            ``Close`` column, sorted by date ascending.
        strategy : Strategy
            Any object satisfying the :class:`Strategy` interface.

        Returns
        -------
        BacktestResult

        Raises
        ------
        ValueError
            If *prices* is missing required columns or has an invalid
            index.
        """
        # ---- Step 0: Validate ----
        self._validate_prices(prices)

        strategy_name = strategy.name
        strategy_params = strategy.get_parameters()
        logger.info(
            "Starting backtest: strategy=%s, params=%s, rows=%d",
            strategy_name,
            strategy_params,
            len(prices),
        )

        # ---- Step 1: Generate signals ----
        logger.info("Generating signals …")
        signal: StrategySignal = strategy.generate_signals(prices)
        logger.info(
            "Signals generated: %d data points, non-zero positions: %d",
            len(signal.positions),
            (signal.positions != 0).sum(),
        )

        # ---- Step 2: Apply execution timing ----
        logger.info("Applying execution timing (1-day shift) …")
        execution = apply_execution_timing(signal.positions)
        logger.info(
            "Execution timing applied: %d position changes",
            (execution.position_changes > 0).sum(),
        )

        # ---- Step 3: Simulate portfolio ----
        logger.info("Simulating portfolio …")
        portfolio: PortfolioResult = simulate_portfolio(
            prices=prices,
            positions=execution.positions,
            position_changes=execution.position_changes,
            costs=self._costs,
            initial_capital=self._initial_capital,
            trade_log=execution.trade_log,
        )
        logger.info(
            "Portfolio simulation complete: initial=%.2f, final=%.2f, "
            "total_costs=%.2f",
            portfolio.initial_capital,
            portfolio.final_capital,
            portfolio.total_costs,
        )

        # ---- Step 4: Assemble result ----
        start_date = pd.Timestamp(prices.index[0])
        end_date = pd.Timestamp(prices.index[-1])

        return BacktestResult(
            portfolio=portfolio,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            signal=signal,
            start_date=start_date,
            end_date=end_date,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_prices(prices: pd.DataFrame) -> None:
        """Raise ``ValueError`` if *prices* cannot be used for backtesting."""
        if prices.empty:
            raise ValueError("prices DataFrame is empty.")

        if not isinstance(prices.index, pd.DatetimeIndex):
            raise ValueError(
                f"prices must have a DatetimeIndex, got {type(prices.index).__name__}."
            )

        required_columns = {"Close"}
        missing = required_columns - set(prices.columns)
        if missing:
            raise ValueError(
                f"prices is missing required column(s): {missing}"
            )

        if len(prices) < 2:
            raise ValueError(
                "prices must contain at least 2 rows for a meaningful "
                f"backtest, got {len(prices)}."
            )
