"""Moving Average Crossover strategy implementation."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .base import Strategy, StrategySignal

logger = logging.getLogger(__name__)


class MovingAverageCrossover(Strategy):
    """Long-only Moving Average Crossover strategy.

    Generates a buy signal (1) when the short-window simple moving average
    crosses above the long-window simple moving average, and a flat signal (0)
    otherwise.  During the initial lookback period where either MA is undefined,
    the position is kept at 0.

    Parameters:
        short_window: Lookback for the fast moving average (default 20).
        long_window:  Lookback for the slow moving average (default 50).
    """

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        """Initialise and validate parameters.

        Args:
            short_window: Number of bars for the fast MA.  Must be > 0.
            long_window:  Number of bars for the slow MA.  Must be > short_window.

        Raises:
            ValueError: If parameter constraints are violated.
        """
        if short_window <= 0:
            raise ValueError(
                f"short_window must be > 0, got {short_window}"
            )
        if long_window <= 0:
            raise ValueError(
                f"long_window must be > 0, got {long_window}"
            )
        if short_window >= long_window:
            raise ValueError(
                f"short_window ({short_window}) must be less than "
                f"long_window ({long_window})"
            )

        self._short_window: int = short_window
        self._long_window: int = long_window

        logger.info(
            "MovingAverageCrossover initialised: short_window=%d, long_window=%d",
            self._short_window,
            self._long_window,
        )

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Return the strategy name."""
        return "MovingAverageCrossover"

    def generate_signals(self, prices: pd.DataFrame) -> StrategySignal:
        """Generate crossover signals from OHLCV data.

        Args:
            prices: DataFrame with at least a ``Close`` column and a
                    DatetimeIndex sorted ascending.

        Returns:
            A ``StrategySignal`` whose *signal* and *positions* are 1 (long)
            when the short MA exceeds the long MA, and 0 otherwise.  The
            metadata dict contains the ``short_ma`` and ``long_ma`` series
            (NaN values preserved).
        """
        close: pd.Series = prices["Close"]

        # Compute moving averages (NaN for insufficient lookback)
        short_ma: pd.Series = close.rolling(window=self._short_window).mean()
        long_ma: pd.Series = close.rolling(window=self._long_window).mean()

        # Raw signal: 1 where short_ma > long_ma, 0 otherwise.
        # Where either MA is NaN (insufficient data), signal is 0.
        signal: pd.Series = pd.Series(0, index=close.index, dtype=int)
        valid_mask: pd.Series = short_ma.notna() & long_ma.notna()
        signal[valid_mask] = (short_ma[valid_mask] > long_ma[valid_mask]).astype(int)

        # Positions mirror signal for a long-only strategy.
        positions: pd.Series = signal.copy()

        return StrategySignal(
            signal=signal,
            positions=positions,
            metadata={
                "short_ma": short_ma,
                "long_ma": long_ma,
            },
        )

    def get_parameters(self) -> dict[str, Any]:
        """Return current strategy parameters."""
        return {
            "short_window": self._short_window,
            "long_window": self._long_window,
        }
