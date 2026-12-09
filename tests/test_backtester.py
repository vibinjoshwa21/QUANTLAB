"""Integration and end-to-end tests for the Backtesting engine and benchmark comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.benchmark import calculate_buy_and_hold, compare_strategy_to_benchmark
from src.analytics.metrics import compute_all_metrics
from src.engine.backtester import BacktestResult, Backtester
from src.engine.costs import TransactionCosts
from src.strategies.moving_average import MovingAverageCrossover


@pytest.fixture
def deterministic_prices() -> pd.DataFrame:
    """10-day deterministic price series with clear price trajectory."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    # Day 0: 100, Day 1: 100, Day 2: 100, Day 3: 110, Day 4: 121, Day 5: 121, Day 6: 110, Day 7: 99, Day 8: 99, Day 9: 99
    close = [100.0, 100.0, 100.0, 110.0, 121.0, 121.0, 110.0, 99.0, 99.0, 99.0]
    return pd.DataFrame(
        {
            "Open": close,
            "High": [p * 1.01 for p in close],
            "Low": [p * 0.99 for p in close],
            "Close": close,
            "Volume": 10000,
        },
        index=dates,
    )


# ===========================================================================
# End-to-End Backtest Tests
# ===========================================================================

def test_backtest_run_execution_timing_anti_lookahead(deterministic_prices: pd.DataFrame):
    """Test that Backtester executes signals strictly on the day AFTER signal is generated."""
    strategy = MovingAverageCrossover(short_window=2, long_window=3)
    bt = Backtester(costs=TransactionCosts(commission_bps=0.0, slippage_bps=0.0), initial_capital=100_000.0)

    result: BacktestResult = bt.run(deterministic_prices, strategy)

    # Inspect signals vs positions
    raw_signals = result.signal.positions
    executed_positions = result.portfolio.positions

    # Verify executed position is shifted by exactly 1 day
    for i in range(1, len(deterministic_prices)):
        assert executed_positions.iloc[i] == raw_signals.iloc[i - 1]
    assert executed_positions.iloc[0] == 0.0


def test_backtest_costs_reduce_returns(deterministic_prices: pd.DataFrame):
    """Verify that net returns are strictly less than gross returns when costs > 0."""
    strategy = MovingAverageCrossover(short_window=2, long_window=3)

    # 1. Zero cost backtest
    bt_zero = Backtester(costs=TransactionCosts(commission_bps=0.0, slippage_bps=0.0), initial_capital=100_000.0)
    res_zero = bt_zero.run(deterministic_prices, strategy)

    # 2. Non-zero cost backtest (50 bps)
    bt_cost = Backtester(costs=TransactionCosts(commission_bps=25.0, slippage_bps=25.0), initial_capital=100_000.0)
    res_cost = bt_cost.run(deterministic_prices, strategy)

    # Total costs in res_cost must be positive
    assert res_cost.portfolio.total_costs > 0.0
    # Final capital under costs must be strictly lower than without costs
    assert res_cost.portfolio.final_capital < res_zero.portfolio.final_capital


def test_backtest_manual_calculation_verification():
    """Verify exact daily return calculations step by step against manual math."""
    # 4 days, close: [100.0, 110.0, 121.0, 121.0]
    # Asset returns: [0.0, +10%, +10%, 0%]
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"Close": [100.0, 110.0, 121.0, 121.0]},
        index=dates,
    )

    # Mock strategy that signals 1.0 on Day 1 (index 1), so position holds during Day 2 (index 2)
    class CustomStrategy:
        name = "Custom"
        def generate_signals(self, p):
            sig = pd.Series([0.0, 1.0, 0.0, 0.0], index=p.index)
            from src.strategies.base import StrategySignal
            return StrategySignal(signal=sig, positions=sig, metadata={})
        def get_parameters(self):
            return {}

    # Cost = 10 bps total = 0.0010
    costs = TransactionCosts(commission_bps=10.0, slippage_bps=0.0)
    bt = Backtester(costs=costs, initial_capital=100_000.0)
    res = bt.run(prices, CustomStrategy())

    # Raw signal: [0, 1, 0, 0]
    # Shifted positions: [0, 0, 1, 0]
    # Day 0: return = 0, cost = 0, net = 0, eq = 100,000
    # Day 1: return = 0 (pos was 0), cost = 0, net = 0, eq = 100,000
    # Day 2: entered position! Turnover = 1.0 -> cost = 0.0010 (100).
    #        Asset return = (121 - 110)/110 = 0.10. Gross = 0.10.
    #        Net return = 0.10 - 0.0010 = 0.0990.
    #        eq = 100,000 * 1.0990 = 109,900.
    # Day 3: exited position! Turnover = 1.0 -> cost = 0.0010.
    #        Asset return = 0. Gross = 0.
    #        Net return = 0 - 0.0010 = -0.0010.
    #        eq = 109,900 * (1 - 0.0010) = 109,790.10.
    eq = res.portfolio.equity_curve
    assert pytest.approx(eq.iloc[0], rel=1e-5) == 100_000.0
    assert pytest.approx(eq.iloc[1], rel=1e-5) == 100_000.0
    assert pytest.approx(eq.iloc[2], rel=1e-4) == 109_900.0
    assert pytest.approx(eq.iloc[3], rel=1e-4) == 109_790.10


# ===========================================================================
# Benchmark Comparison Tests
# ===========================================================================

def test_buy_and_hold_benchmark(deterministic_prices: pd.DataFrame):
    """Test buy-and-hold benchmark calculates cumulative returns over the exact same period."""
    costs = TransactionCosts(commission_bps=10.0, slippage_bps=5.0)
    bench = calculate_buy_and_hold(deterministic_prices, initial_capital=100_000.0, costs=costs)

    assert len(bench.equity_curve) == len(deterministic_prices)
    assert bench.transaction_costs_applied
    assert bench.equity_curve.index.equals(deterministic_prices.index)


def test_strategy_benchmark_comparison(deterministic_prices: pd.DataFrame):
    """Test side-by-side comparison between strategy and benchmark."""
    strategy = MovingAverageCrossover(short_window=2, long_window=3)
    bt = Backtester(initial_capital=100_000.0)
    res = bt.run(deterministic_prices, strategy)

    bench = calculate_buy_and_hold(deterministic_prices, initial_capital=100_000.0)
    comparison = compare_strategy_to_benchmark(res.portfolio, bench)

    assert comparison.strategy_metrics.initial_capital == 100_000.0
    assert comparison.benchmark.total_return is not None
    assert isinstance(comparison.excess_return, float)
    assert isinstance(comparison.tracking_error, float)
