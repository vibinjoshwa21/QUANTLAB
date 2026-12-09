"""Unit tests for data loading, validation, and preprocessing modules."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_csv
from src.data.processor import (
    filter_date_range,
    get_available_tickers,
    prepare_ohlcv,
    select_ticker,
)
from src.data.providers import CSVProvider
from src.data.validator import ValidationResult, validate_dataframe


@pytest.fixture
def valid_csv_content() -> str:
    """Deterministic valid OHLCV CSV string."""
    return (
        "Date,Open,High,Low,Close,Volume\n"
        "2023-01-03,100.0,105.0,99.0,104.0,1000000\n"
        "2023-01-04,104.0,106.0,103.0,105.0,1200000\n"
        "2023-01-05,105.0,107.0,102.0,103.0,900000\n"
        "2023-01-06,103.0,108.0,101.0,107.0,1500000\n"
    )


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Deterministic valid OHLCV DataFrame with DatetimeIndex."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 102.0, 101.0, 104.0, 103.0],
            "High": [103.0, 105.0, 104.0, 106.0, 105.0],
            "Low": [99.0, 100.0, 98.0, 102.0, 101.0],
            "Close": [102.0, 101.0, 104.0, 103.0, 105.0],
            "Volume": [10000, 15000, 12000, 18000, 20000],
        },
        index=dates,
    )


# ===========================================================================
# Data Loader Tests
# ===========================================================================

def test_load_csv_from_buffer(valid_csv_content: str):
    """Test loading CSV from a StringIO buffer."""
    buf = io.StringIO(valid_csv_content)
    df = load_csv(buf)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert len(df) == 4
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df.index.is_monotonic_increasing


def test_load_csv_sorting():
    """Test that CSV rows with out-of-order dates are sorted ascending."""
    unsorted_csv = (
        "Date,Open,High,Low,Close,Volume\n"
        "2023-01-05,105.0,107.0,102.0,103.0,900000\n"
        "2023-01-03,100.0,105.0,99.0,104.0,1000000\n"
    )
    df = load_csv(io.StringIO(unsorted_csv))
    assert df.index[0] == pd.Timestamp("2023-01-03")
    assert df.index[1] == pd.Timestamp("2023-01-05")


def test_load_csv_missing_date_column():
    """Test error raised when Date column is missing."""
    invalid_csv = "Foo,Open,High,Low,Close,Volume\n2023-01-03,100,105,99,104,1000\n"
    with pytest.raises(ValueError, match="No date column found"):
        load_csv(io.StringIO(invalid_csv))


def test_load_csv_file_path(valid_csv_content: str):
    """Test loading CSV from a file path."""
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".csv") as tmp:
        tmp.write(valid_csv_content)
        tmp_path = Path(tmp.name)

    try:
        df = load_csv(tmp_path)
        assert len(df) == 4
        assert df["Close"].iloc[0] == 104.0
    finally:
        tmp_path.unlink(missing_ok=True)


# ===========================================================================
# Data Validator Tests
# ===========================================================================

def test_validate_valid_dataframe(sample_ohlcv_df: pd.DataFrame):
    """Test that a correctly structured DataFrame passes validation."""
    result = validate_dataframe(sample_ohlcv_df)
    assert result.is_valid
    assert len(result.errors) == 0


def test_validate_missing_columns():
    """Test detection of missing required OHLCV columns."""
    df = pd.DataFrame(
        {"Close": [100.0, 101.0]},
        index=pd.date_range("2023-01-01", periods=2),
    )
    result = validate_dataframe(df)
    assert not result.is_valid
    assert any("Open" in e for e in result.errors)
    assert any("Volume" in e for e in result.errors)


def test_validate_duplicate_dates():
    """Test detection of duplicate date indices."""
    dates = [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02")]
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 101.0],
            "High": [105.0, 105.0, 106.0],
            "Low": [99.0, 99.0, 100.0],
            "Close": [102.0, 102.0, 103.0],
            "Volume": [1000, 1000, 1200],
        },
        index=dates,
    )
    result = validate_dataframe(df)
    assert not result.is_valid
    assert any("duplicate" in e.lower() for e in result.errors)


def test_validate_high_less_than_low():
    """Test detection of High < Low pricing anomalies."""
    dates = pd.date_range("2023-01-01", periods=2)
    df = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [95.0, 105.0],  # 95 < 98 -> invalid
            "Low": [98.0, 100.0],
            "Close": [97.0, 103.0],
            "Volume": [1000, 1200],
        },
        index=dates,
    )
    result = validate_dataframe(df)
    assert not result.is_valid
    assert any("High < Low" in e for e in result.errors)


def test_validate_negative_and_zero_prices():
    """Test detection of negative prices and zero close prices."""
    dates = pd.date_range("2023-01-01", periods=2)
    df = pd.DataFrame(
        {
            "Open": [-10.0, 101.0],
            "High": [105.0, 105.0],
            "Low": [-15.0, 100.0],
            "Close": [0.0, 103.0],  # zero close
            "Volume": [1000, 1200],
        },
        index=dates,
    )
    result = validate_dataframe(df)
    assert not result.is_valid
    assert any("negative" in e.lower() for e in result.errors)
    assert any("zero" in e.lower() for e in result.errors)


def test_validate_insufficient_rows():
    """Test validation fails with fewer than 2 rows."""
    dates = pd.date_range("2023-01-01", periods=1)
    df = pd.DataFrame(
        {"Open": [100.0], "High": [105.0], "Low": [99.0], "Close": [102.0], "Volume": [1000]},
        index=dates,
    )
    result = validate_dataframe(df)
    assert not result.is_valid
    assert any("at least 2" in e.lower() for e in result.errors)


# ===========================================================================
# Data Processor Tests
# ===========================================================================

def test_select_ticker_and_get_available():
    """Test filtering by ticker in a multi-ticker dataset."""
    df = pd.DataFrame({
        "Ticker": ["AAPL", "AAPL", "MSFT", "MSFT"],
        "Close": [150.0, 152.0, 250.0, 255.0],
    })
    tickers = get_available_tickers(df, "Ticker")
    assert sorted(tickers) == ["AAPL", "MSFT"]

    aapl_df = select_ticker(df, "Ticker", "AAPL")
    assert len(aapl_df) == 2
    assert "Close" in aapl_df.columns
    assert "Ticker" not in aapl_df.columns


def test_filter_date_range(sample_ohlcv_df: pd.DataFrame):
    """Test date range slicing."""
    filtered = filter_date_range(sample_ohlcv_df, "2023-01-02", "2023-01-04")
    assert len(filtered) == 3
    assert filtered.index[0] == pd.Timestamp("2023-01-02")
    assert filtered.index[-1] == pd.Timestamp("2023-01-04")


def test_prepare_ohlcv_immutability(sample_ohlcv_df: pd.DataFrame):
    """Test prepare_ohlcv returns a copy and does not mutate the source."""
    prepared = prepare_ohlcv(sample_ohlcv_df)
    prepared.iloc[0, 0] = 9999.0
    assert sample_ohlcv_df.iloc[0, 0] == 100.0


def test_prepare_ohlcv_adj_close(sample_ohlcv_df: pd.DataFrame):
    """Test replacing Close with Adj Close when requested."""
    df_with_adj = sample_ohlcv_df.copy()
    df_with_adj["Adj Close"] = [90.0, 91.0, 92.0, 93.0, 94.0]
    prepared = prepare_ohlcv(df_with_adj, use_adj_close=True)
    assert prepared["Close"].iloc[0] == 90.0


# ===========================================================================
# Data Providers Tests
# ===========================================================================

def test_csv_provider(valid_csv_content: str):
    """Test CSVProvider loads files from directory."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "TEST.csv"
        csv_path.write_text(valid_csv_content)

        provider = CSVProvider(tmp_dir)
        df = provider.fetch("TEST")
        assert len(df) == 4
        assert "Close" in df.columns
