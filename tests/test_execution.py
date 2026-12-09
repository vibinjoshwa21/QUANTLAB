"""Unit tests for execution timing and look-ahead bias prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from src.engine.execution import apply_execution_timing


def test_execution_timing_shifts_by_one_day():
    """Verify that signal on day t becomes position on day t+1."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    # Signal generated on day 1 (index 1)
    raw_signals = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0], index=dates)

    exec_result = apply_execution_timing(raw_signals)

    # Day 0: position must be 0 (no signal yet)
    # Day 1: signal is 1, but position during Day 1 is 0
    # Day 2: position is 1 (executed after Day 1 close)
    # Day 3: position is 1
    # Day 4: position is 0 (signal became 0 on Day 3)
    expected_positions = pd.Series([0.0, 0.0, 1.0, 1.0, 0.0], index=dates)
    pd.testing.assert_series_equal(exec_result.positions, expected_positions)


def test_execution_timing_position_changes():
    """Verify calculation of absolute position turnover."""
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    raw_signals = pd.Series([1.0, 1.0, 0.0, 0.0], index=dates)
    # Shifted: [0.0, 1.0, 1.0, 0.0]
    exec_result = apply_execution_timing(raw_signals)

    # Changes: Day 0: 0.0, Day 1: 1.0, Day 2: 0.0, Day 3: 1.0
    expected_changes = pd.Series([0.0, 1.0, 0.0, 1.0], index=dates)
    pd.testing.assert_series_equal(exec_result.position_changes, expected_changes)


def test_trade_log_actions():
    """Verify that ENTRY and EXIT actions are accurately classified."""
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    raw_signals = pd.Series([1.0, 1.0, 0.0, 0.0], index=dates)
    # Shifted positions: [0, 1, 1, 0]
    exec_result = apply_execution_timing(raw_signals)
    trade_log = exec_result.trade_log

    assert len(trade_log) == 4
    # Day 0: 0 -> 0 (HOLD)
    assert trade_log["action"].iloc[0] == "HOLD"
    # Day 1: 0 -> 1 (ENTRY)
    assert trade_log["action"].iloc[1] == "ENTRY"
    # Day 2: 1 -> 1 (HOLD)
    assert trade_log["action"].iloc[2] == "HOLD"
    # Day 3: 1 -> 0 (EXIT)
    assert trade_log["action"].iloc[3] == "EXIT"


def test_execution_timing_empty_series():
    """Verify that empty signal series returns empty result without crashing."""
    empty_series = pd.Series(dtype=float)
    exec_result = apply_execution_timing(empty_series)
    assert exec_result.positions.empty
    assert exec_result.position_changes.empty
    assert exec_result.trade_log.empty
