"""Base classes and data structures for trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class StrategySignal:
    """Container for strategy output.

    Attributes:
        signal: Raw signal values (e.g., 1 for long, 0 for flat).
        positions: Target positions after signal logic.
        metadata: Strategy-specific data (e.g., moving averages, z-scores).
    """

    signal: pd.Series  # Raw signal values
    positions: pd.Series  # Target positions after signal logic
    metadata: dict[str, Any]  # Strategy-specific data


class Strategy(ABC):
    """Base class for all trading strategies.

    Subclasses must implement:
        - ``name`` property returning the strategy identifier.
        - ``generate_signals`` producing a ``StrategySignal`` from OHLCV data.
        - ``get_parameters`` returning the current parameter dict.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the human-readable strategy name."""
        ...

    @abstractmethod
    def generate_signals(self, prices: pd.DataFrame) -> StrategySignal:
        """Generate trading signals from OHLCV price data.

        Args:
            prices: DataFrame with OHLCV columns and a DatetimeIndex,
                    sorted ascending by date.

        Returns:
            StrategySignal with signal, positions, and metadata.
        """
        ...

    @abstractmethod
    def get_parameters(self) -> dict[str, Any]:
        """Return current strategy parameters."""
        ...
