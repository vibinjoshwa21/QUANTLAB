"""Unit tests for transaction cost model."""

from __future__ import annotations

import pandas as pd
import pytest

from src.engine.costs import TransactionCosts


def test_transaction_costs_rate_calculation():
    """Verify conversion of basis points to decimal fraction."""
    # 10 bps commission + 5 bps slippage = 15 bps = 0.0015
    costs = TransactionCosts(commission_bps=10.0, slippage_bps=5.0)
    assert pytest.approx(costs.total_cost_rate, rel=1e-6) == 0.0015


def test_transaction_costs_negative_bps():
    """Verify that negative basis points raise ValueError."""
    with pytest.raises(ValueError):
        TransactionCosts(commission_bps=-1.0)
    with pytest.raises(ValueError):
        TransactionCosts(slippage_bps=-1.0)


def test_transaction_costs_on_turnover():
    """Verify cost application based on position turnover."""
    costs = TransactionCosts(commission_bps=10.0, slippage_bps=5.0)  # 0.0015
    changes = pd.Series([0.0, 1.0, 0.0, 1.0, 0.5])

    cost_series = costs.calculate_costs(changes)

    expected = pd.Series([
        0.0,
        1.0 * 0.0015,
        0.0,
        1.0 * 0.0015,
        0.5 * 0.0015,
    ])
    pd.testing.assert_series_equal(cost_series, expected)


def test_transaction_costs_zero_when_no_costs():
    """Verify cost series is exactly zero when commission and slippage are zero."""
    costs = TransactionCosts(commission_bps=0.0, slippage_bps=0.0)
    changes = pd.Series([1.0, 0.5, 1.0])
    cost_series = costs.calculate_costs(changes)
    assert (cost_series == 0.0).all()


def test_transaction_costs_empty_series():
    """Verify handling of empty series."""
    costs = TransactionCosts()
    cost_series = costs.calculate_costs(pd.Series(dtype=float))
    assert cost_series.empty
