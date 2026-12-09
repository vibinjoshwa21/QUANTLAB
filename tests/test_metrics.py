"""Unit tests for performance and risk analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.metrics import (
    TradeRecord,
    calculate_profit_factor,
    calculate_win_rate,
    compute_all_metrics,
    extract_trades,
)
from src.analytics.returns import (
    calculate_annualized_return,
    calculate_cagr,
    calculate_cumulative_returns,
    calculate_daily_returns,
    calculate_total_return,
)
from src.analytics.risk import (
    calculate_annualized_volatility,
    calculate_calmar_ratio,
    calculate_drawdown_series,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from src.engine.portfolio import PortfolioResult


# ===========================================================================
# Returns Tests
# ===========================================================================

def test_calculate_daily_returns():
    """Verify daily returns calculation with first value = 0."""
    prices = pd.Series([100.0, 105.0, 99.75])
    returns = calculate_daily_returns(prices)
    assert returns.iloc[0] == 0.0
    assert pytest.approx(returns.iloc[1], rel=1e-5) == 0.05
    assert pytest.approx(returns.iloc[2], rel=1e-5) == -0.05


def test_calculate_total_return():
    """Verify total return from equity curve."""
    equity = pd.Series([100_000.0, 110_000.0, 120_000.0])
    assert pytest.approx(calculate_total_return(equity), rel=1e-5) == 0.20


def test_calculate_cagr():
    """Verify CAGR calculation against manual expectation."""
    # Doubling in 2 years: (1 + 1.0)**(1/2) - 1 = sqrt(2) - 1 ≈ 0.4142
    total_ret = 1.0
    num_years = 2.0
    cagr = calculate_cagr(total_ret, num_years)
    assert pytest.approx(cagr, rel=1e-4) == 0.4142


def test_calculate_cagr_zero_or_negative_years():
    """Verify safe fallback for non-positive years."""
    assert calculate_cagr(0.10, 0.0) == 0.0
    assert calculate_cagr(0.10, -1.0) == 0.0


# ===========================================================================
# Risk & Drawdown Tests
# ===========================================================================

def test_annualized_volatility_deterministic():
    """Verify volatility scaling by sqrt(252)."""
    # Deterministic daily returns
    returns = pd.Series([0.01, -0.01, 0.01, -0.01, 0.01])
    std = returns.std(ddof=1)
    expected_vol = std * np.sqrt(252)
    actual_vol = calculate_annualized_volatility(returns, trading_days=252)
    assert pytest.approx(actual_vol, rel=1e-6) == expected_vol


def test_sharpe_ratio_deterministic():
    """Verify Sharpe ratio formula: (mean * 252) / (std * sqrt(252))."""
    returns = pd.Series([0.01, 0.02, 0.015, 0.005, 0.012])
    mean = returns.mean()
    std = returns.std(ddof=1)
    expected_sharpe = (mean * 252) / (std * np.sqrt(252))
    actual_sharpe = calculate_sharpe_ratio(returns, risk_free_rate=0.0, trading_days=252)
    assert pytest.approx(actual_sharpe, rel=1e-6) == expected_sharpe


def test_sharpe_ratio_zero_std():
    """Verify Sharpe ratio returns 0.0 when returns are constant (zero std)."""
    constant_returns = pd.Series([0.01, 0.01, 0.01, 0.01])
    assert calculate_sharpe_ratio(constant_returns) == 0.0


def test_sortino_ratio_downside_deviation():
    """Verify Sortino ratio ignores positive excess returns in the denominator."""
    returns = pd.Series([0.05, 0.02, -0.01, -0.02, 0.03])
    sortino = calculate_sortino_ratio(returns, risk_free_rate=0.0)
    assert sortino > 0.0

    # If no negative returns exist, downside std is 0 -> Sortino is 0.0
    all_positive = pd.Series([0.01, 0.02, 0.03])
    assert calculate_sortino_ratio(all_positive) == 0.0


def test_max_drawdown_calculation():
    """Verify maximum drawdown is returned as positive decimal."""
    # Peak at 100, drops to 80 (20% dd), rises to 120, drops to 96 (20% dd)
    equity = pd.Series([100.0, 90.0, 80.0, 110.0, 120.0, 96.0])
    max_dd = calculate_max_drawdown(equity)
    assert pytest.approx(max_dd, rel=1e-5) == 0.20


def test_calmar_ratio():
    """Verify Calmar ratio = CAGR / max_drawdown."""
    assert pytest.approx(calculate_calmar_ratio(0.20, 0.10), rel=1e-5) == 2.0
    assert calculate_calmar_ratio(0.20, 0.0) == 0.0  # Zero drawdown handled safely


# ===========================================================================
# Trade-Level Metrics Tests
# ===========================================================================

def test_extract_trades_single_and_multiple():
    """Verify trade extraction from positions and prices."""
    dates = pd.date_range("2023-01-01", periods=6, freq="D")
    positions = pd.Series([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], index=dates)
    prices = pd.Series([100.0, 102.0, 108.0, 106.0, 110.0, 115.0], index=dates)

    trades = extract_trades(positions, prices, pd.DataFrame())
    assert len(trades) == 2

    # Trade 1: Entry at 102 (idx 1), Exit at 106 (idx 3) -> +3.92%
    t1 = trades[0]
    assert t1.entry_price == 102.0
    assert t1.exit_price == 106.0
    assert pytest.approx(t1.return_pct, rel=1e-4) == (106.0 / 102.0) - 1.0

    # Trade 2: Entry at 110 (idx 4), Exit at 115 (idx 5) -> +4.55%
    t2 = trades[1]
    assert t2.entry_price == 110.0
    assert t2.exit_price == 115.0


def test_win_rate_and_profit_factor():
    """Verify win rate and profit factor calculation."""
    d = pd.Timestamp("2023-01-01")
    trades = [
        TradeRecord(d, d, 100.0, 110.0, 0.10, 5),   # win (+10%)
        TradeRecord(d, d, 100.0, 105.0, 0.05, 5),   # win (+5%)
        TradeRecord(d, d, 100.0, 95.0, -0.05, 5),   # loss (-5%)
    ]

    win_rate = calculate_win_rate(trades)
    assert pytest.approx(win_rate, rel=1e-5) == 2.0 / 3.0

    profit_factor = calculate_profit_factor(trades)
    # Total wins: 0.15, Total losses: 0.05 -> 0.15 / 0.05 = 3.0
    assert pytest.approx(profit_factor, rel=1e-5) == 3.0


def test_profit_factor_no_losses():
    """Verify profit factor with only winning trades returns 0.0 to prevent division by zero."""
    d = pd.Timestamp("2023-01-01")
    trades = [TradeRecord(d, d, 100.0, 110.0, 0.10, 5)]
    assert calculate_profit_factor(trades) == 0.0


def test_empty_metrics_handling():
    """Verify analytics handle empty series gracefully without raising exceptions."""
    empty = pd.Series(dtype=float)
    assert calculate_annualized_volatility(empty) == 0.0
    assert calculate_sharpe_ratio(empty) == 0.0
    assert calculate_sortino_ratio(empty) == 0.0
    assert calculate_max_drawdown(empty) == 0.0
    assert calculate_win_rate([]) == 0.0
    assert calculate_profit_factor([]) == 0.0
