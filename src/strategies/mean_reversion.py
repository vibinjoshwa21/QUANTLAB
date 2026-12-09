"""Mean Reversion (Z-score) strategy implementation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .base import Strategy, StrategySignal

logger = logging.getLogger(__name__)


class MeanReversion(Strategy):
    """Stateful Mean Reversion strategy based on rolling Z-scores.

    The strategy enters a long position (1) when the Z-score of the closing
    price drops below ``entry_threshold``, and exits (0) when the Z-score
    rises back to or above ``exit_threshold``.  Position state is carried
    forward bar-to-bar, so the logic is inherently sequential.

    Parameters:
        lookback_period:  Rolling window for mean and std (default 20).
        entry_threshold:  Z-score level to open a position (default −2.0).
        exit_threshold:   Z-score level to close a position (default 0.0).
    """

    def __init__(
        self,
        lookback_period: int = 20,
        entry_threshold: float = -2.0,
        exit_threshold: float = 0.0,
    ) -> None:
        """Initialise and validate parameters.

        Args:
            lookback_period: Must be > 1.
            entry_threshold: Must be strictly less than ``exit_threshold``.
            exit_threshold:  Must be strictly greater than ``entry_threshold``.

        Raises:
            ValueError: If any parameter constraint is violated.
        """
        if lookback_period <= 1:
            raise ValueError(
                f"lookback_period must be > 1, got {lookback_period}"
            )
        if entry_threshold >= exit_threshold:
            raise ValueError(
                f"entry_threshold ({entry_threshold}) must be less than "
                f"exit_threshold ({exit_threshold})"
            )

        self._lookback_period: int = lookback_period
        self._entry_threshold: float = entry_threshold
        self._exit_threshold: float = exit_threshold

        logger.info(
            "MeanReversion initialised: lookback_period=%d, "
            "entry_threshold=%.4f, exit_threshold=%.4f",
            self._lookback_period,
            self._entry_threshold,
            self._exit_threshold,
        )

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Return the strategy name."""
        return "MeanReversion"

    def generate_signals(self, prices: pd.DataFrame) -> StrategySignal:
        """Generate mean-reversion signals from OHLCV data.

        Args:
            prices: DataFrame with at least a ``Close`` column and a
                    DatetimeIndex sorted ascending.

        Returns:
            A ``StrategySignal`` whose *positions* track the stateful
            entry / exit logic.  Metadata contains ``z_score``,
            ``rolling_mean``, and ``rolling_std`` series.
        """
        close: pd.Series = prices["Close"]

        # Rolling statistics (NaN during lookback)
        rolling_mean: pd.Series = close.rolling(window=self._lookback_period).mean()
        rolling_std: pd.Series = close.rolling(window=self._lookback_period).std()

        # Z-score, handling zero std (set z-score to 0.0 where std == 0)
        z_score: pd.Series = pd.Series(np.nan, index=close.index, dtype=float)
        valid_mask: pd.Series = rolling_std.notna()
        zero_std_mask: pd.Series = valid_mask & (rolling_std == 0.0)
        nonzero_std_mask: pd.Series = valid_mask & (rolling_std != 0.0)

        z_score[zero_std_mask] = 0.0
        z_score[nonzero_std_mask] = (
            (close[nonzero_std_mask] - rolling_mean[nonzero_std_mask])
            / rolling_std[nonzero_std_mask]
        )

        # ------------------------------------------------------------------
        # Stateful position logic (sequential iteration)
        # ------------------------------------------------------------------
        positions: np.ndarray = np.zeros(len(close), dtype=int)
        z_values: np.ndarray = z_score.to_numpy()

        in_position: bool = False
        for i in range(len(z_values)):
            z: float = z_values[i]

            # During insufficient lookback (z is NaN), stay flat.
            if np.isnan(z):
                positions[i] = 0
                continue

            if not in_position:
                if z < self._entry_threshold:
                    in_position = True
                    positions[i] = 1
                else:
                    positions[i] = 0
            else:  # in position
                if z >= self._exit_threshold:
                    in_position = False
                    positions[i] = 0
                else:
                    positions[i] = 1

        positions_series: pd.Series = pd.Series(
            positions, index=close.index, dtype=int
        )

        # Signal mirrors the positions for this strategy.
        signal: pd.Series = positions_series.copy()

        return StrategySignal(
            signal=signal,
            positions=positions_series,
            metadata={
                "z_score": z_score,
                "rolling_mean": rolling_mean,
                "rolling_std": rolling_std,
            },
        )

    def get_parameters(self) -> dict[str, Any]:
        """Return current strategy parameters."""
        return {
            "lookback_period": self._lookback_period,
            "entry_threshold": self._entry_threshold,
            "exit_threshold": self._exit_threshold,
        }
