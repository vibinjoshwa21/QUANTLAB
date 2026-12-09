"""Execution-timing logic – the anti-look-ahead-bias layer.

The single most important rule in the backtester:

    Signal generated from close(t) data  →  position held during the
    close(t) → close(t+1) return period.

This module enforces that rule by shifting raw signal positions forward by
one trading day before they reach the portfolio simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass
class ExecutionResult:
    """Container for execution-timing output.

    Attributes:
        positions: Position series aligned to the price index, shifted
            forward by one day relative to the raw signal.
        position_changes: Absolute change in position from day to day.
        trade_log: DataFrame with columns ``date``, ``old_pos``,
            ``new_pos``, ``action`` recording every position change.
    """

    positions: pd.Series
    position_changes: pd.Series
    trade_log: pd.DataFrame


def apply_execution_timing(signal_positions: pd.Series) -> ExecutionResult:
    """Apply execution timing to raw strategy positions.

    Shifts signal positions forward by **1 day** so that a signal derived
    from close(t) determines the position held during the return period
    close(t) → close(t+1).

    Parameters
    ----------
    signal_positions : pd.Series
        Raw target positions produced by a strategy, indexed by the
        date on which the signal was generated.

    Returns
    -------
    ExecutionResult
        Shifted positions, their absolute changes, and a trade log.

    Notes
    -----
    - The first day's position is always 0 (no signal has been observed
      yet), which is enforced via ``fillna(0.0)`` after the shift.
    - This is the **only** place in the backtester that handles
      look-ahead-bias prevention.
    """
    if signal_positions.empty:
        empty_positions = pd.Series(dtype=float)
        empty_changes = pd.Series(dtype=float)
        empty_log = pd.DataFrame(
            columns=["date", "old_pos", "new_pos", "action"]
        )
        return ExecutionResult(
            positions=empty_positions,
            position_changes=empty_changes,
            trade_log=empty_log,
        )

    # ---- Core anti-look-ahead logic ----
    positions = signal_positions.shift(1).fillna(0.0)

    # ---- Position changes (absolute turnover) ----
    position_changes = positions.diff().abs()
    # First element: diff() yields NaN; the real change is from 0 → pos[0].
    position_changes.iloc[0] = abs(positions.iloc[0])

    # ---- Trade log ----
    trade_log = _build_trade_log(positions)

    return ExecutionResult(
        positions=positions,
        position_changes=position_changes,
        trade_log=trade_log,
    )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _classify_action(old: float, new: float) -> str:
    """Return a human-readable trade action label."""
    if old == 0.0 and new != 0.0:
        return "ENTRY"
    if old != 0.0 and new == 0.0:
        return "EXIT"
    if old != new:
        return "ADJUST"
    return "HOLD"


def _build_trade_log(positions: pd.Series) -> pd.DataFrame:
    """Build a DataFrame that logs every position transition."""
    dates: List[object] = []
    old_positions: List[float] = []
    new_positions: List[float] = []
    actions: List[str] = []

    prev = 0.0
    for date, pos in positions.items():
        action = _classify_action(prev, pos)
        dates.append(date)
        old_positions.append(prev)
        new_positions.append(pos)
        actions.append(action)
        prev = pos

    return pd.DataFrame(
        {
            "date": dates,
            "old_pos": old_positions,
            "new_pos": new_positions,
            "action": actions,
        }
    )
