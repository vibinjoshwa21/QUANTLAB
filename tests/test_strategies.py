"""Unit tests for trading strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.base import StrategySignal
from src.strategies.mean_reversion import MeanReversion
from src.strategies.moving_average import MovingAverageCrossover


@pytest.fixture
def trending_prices() -> pd.DataFrame:
    """Create a price series where short MA clearly crosses above and below long MA."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    # First 50 days flat at 100
    prices_part1 = np.full(50, 100.0)
    # Next 25 days sharp rise to 150 (short MA > long MA)
    prices_part2 = np.linspace(100.0, 150.0, 25)
    # Next 25 days sharp drop to 80 (short MA < long MA)
    prices_part3 = np.linspace(150.0, 80.0, 25)

    close = np.concatenate([prices_part1, prices_part2, prices_part3])
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(100, 10000),
        },
        index=dates,
    )


# ===========================================================================
# Moving Average Crossover Tests
# ===========================================================================

def test_moving_average_parameter_validation():
    """Test validation of moving average windows."""
    # short >= long must raise
    with pytest.raises(ValueError):
        MovingAverageCrossover(short_window=50, long_window=20)
    with pytest.raises(ValueError):
        MovingAverageCrossover(short_window=20, long_window=20)
    with pytest.raises(ValueError):
        MovingAverageCrossover(short_window=-5, long_window=20)


def test_moving_average_lookback_period(trending_prices: pd.DataFrame):
    """Test that positions are 0 during the initial lookback period."""
    strategy = MovingAverageCrossover(short_window=5, long_window=15)
    sig: StrategySignal = strategy.generate_signals(trending_prices)

    # During first long_window - 1 bars, position must be 0
    assert (sig.positions.iloc[:14] == 0.0).all()
    # Metadata contains short and long MAs
    assert "short_ma" in sig.metadata
    assert "long_ma" in sig.metadata
    # MAs must have NaNs during lookback (not silently filled with zeros)
    assert np.isnan(sig.metadata["short_ma"].iloc[0])
    assert np.isnan(sig.metadata["long_ma"].iloc[0])


def test_moving_average_crossover_signals(trending_prices: pd.DataFrame):
    """Test that signals and positions accurately reflect MA crossovers."""
    strategy = MovingAverageCrossover(short_window=5, long_window=20)
    sig: StrategySignal = strategy.generate_signals(trending_prices)

    short_ma = sig.metadata["short_ma"]
    long_ma = sig.metadata["long_ma"]

    valid_mask = ~np.isnan(long_ma)
    expected_signal = (short_ma[valid_mask] > long_ma[valid_mask]).astype(int)
    actual_signal = sig.signal[valid_mask]

    pd.testing.assert_series_equal(actual_signal, expected_signal, check_names=False)


# ===========================================================================
# Mean Reversion Tests
# ===========================================================================

def test_mean_reversion_parameter_validation():
    """Test validation of mean reversion parameters."""
    with pytest.raises(ValueError):
        MeanReversion(lookback_period=1)
    with pytest.raises(ValueError):
        MeanReversion(entry_threshold=0.0, exit_threshold=-1.0)  # entry >= exit


def test_mean_reversion_zero_std_handling():
    """Test that constant prices (zero standard deviation) are handled safely."""
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    df = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 100.0,
            "Low": 100.0,
            "Close": 100.0,
            "Volume": 1000,
        },
        index=dates,
    )
    strategy = MeanReversion(lookback_period=10, entry_threshold=-2.0, exit_threshold=0.0)
    sig: StrategySignal = strategy.generate_signals(df)

    # All z-scores should be finite (0.0), no infinities or uncaught errors
    z = sig.metadata["z_score"]
    assert np.all(np.isfinite(z.dropna()))
    assert (sig.positions == 0.0).all()


def test_mean_reversion_state_maintenance():
    """Test stateful entry and exit: position holds until exit threshold is crossed."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    # Fabricate prices that create a known z-score pattern:
    # 5 flat, 1 sharp plunge (z < -2), 2 below mean, 1 crosses mean (z >= 0)
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 70.0, 80.0, 85.0, 105.0, 100.0]
    df = pd.DataFrame({"Close": prices}, index=dates)

    strategy = MeanReversion(lookback_period=5, entry_threshold=-1.5, exit_threshold=0.0)
    sig: StrategySignal = strategy.generate_signals(df)

    # Once entered, positions must stay 1.0 until exit condition is met
    positions = sig.positions
    z_score = sig.metadata["z_score"]

    for i in range(1, len(positions)):
        prev_pos = positions.iloc[i - 1]
        curr_pos = positions.iloc[i]
        z = z_score.iloc[i]

        if prev_pos == 0.0:
            if not np.isnan(z) and z < -1.5:
                assert curr_pos == 1.0
            else:
                assert curr_pos == 0.0
        elif prev_pos == 1.0:
            if not np.isnan(z) and z >= 0.0:
                assert curr_pos == 0.0
            else:
                assert curr_pos == 1.0
