"""
Data-processing helpers for OHLCV DataFrames.

All functions return **copies** of the input data to maintain immutability.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

OHLCV_COLUMNS: list[str] = ["Open", "High", "Low", "Close", "Volume"]


def select_ticker(
    df: pd.DataFrame,
    ticker_column: str,
    ticker: str,
) -> pd.DataFrame:
    """Filter a multi-ticker DataFrame to a single ticker.

    Args:
        df: DataFrame that contains a column identifying tickers.
        ticker_column: Name of the column holding ticker symbols.
        ticker: The ticker to select (case-sensitive).

    Returns:
        A new DataFrame containing only rows for *ticker*, with the
        *ticker_column* dropped.

    Raises:
        KeyError: If *ticker_column* does not exist.
        ValueError: If *ticker* is not found in the column.
    """
    if ticker_column not in df.columns:
        raise KeyError(f"Ticker column '{ticker_column}' not found in DataFrame")

    mask = df[ticker_column] == ticker
    if not mask.any():
        available = df[ticker_column].unique().tolist()
        raise ValueError(
            f"Ticker '{ticker}' not found. Available tickers: {available}"
        )

    result = df.loc[mask].copy()
    result = result.drop(columns=[ticker_column])
    logger.info("Selected ticker '%s': %d rows", ticker, len(result))
    return result


def get_available_tickers(
    df: pd.DataFrame,
    ticker_column: str,
) -> list[str]:
    """Return sorted unique ticker symbols from a multi-ticker DataFrame.

    Args:
        df: DataFrame with a ticker identifier column.
        ticker_column: Name of the column holding ticker symbols.

    Returns:
        Sorted list of unique ticker strings.

    Raises:
        KeyError: If *ticker_column* does not exist.
    """
    if ticker_column not in df.columns:
        raise KeyError(f"Ticker column '{ticker_column}' not found in DataFrame")
    return sorted(df[ticker_column].unique().tolist())


def filter_date_range(
    df: pd.DataFrame,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """Return rows within the inclusive date range ``[start_date, end_date]``.

    Args:
        df: DataFrame with a :class:`~pandas.DatetimeIndex`.
        start_date: Lower bound (inclusive).  ``None`` means no lower bound.
        end_date: Upper bound (inclusive).  ``None`` means no upper bound.

    Returns:
        A new DataFrame restricted to the requested range.
    """
    result = df.copy()

    if start_date is not None:
        start_date = pd.Timestamp(start_date)
        result = result.loc[result.index >= start_date]

    if end_date is not None:
        end_date = pd.Timestamp(end_date)
        result = result.loc[result.index <= end_date]

    logger.info(
        "Date filter applied: %d → %d rows (%s to %s)",
        len(df),
        len(result),
        start_date or "start",
        end_date or "end",
    )
    return result


def prepare_ohlcv(
    df: pd.DataFrame,
    use_adj_close: bool = False,
) -> pd.DataFrame:
    """Extract and normalise OHLCV columns from a DataFrame.

    Args:
        df: Source DataFrame (not modified).
        use_adj_close: If ``True`` and an ``Adj Close`` column exists,
            replace ``Close`` with adjusted close values.

    Returns:
        A new DataFrame with exactly the five OHLCV columns as ``float64``.

    Raises:
        KeyError: If any required OHLCV column is missing.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required OHLCV columns: {missing}")

    result = df[OHLCV_COLUMNS].copy()

    if use_adj_close:
        if "Adj Close" in df.columns:
            result["Close"] = df["Adj Close"].copy()
            logger.info("Replaced Close with Adj Close values")
        else:
            logger.warning(
                "use_adj_close=True but 'Adj Close' column not found; "
                "using original Close values"
            )

    # Ensure numeric dtypes
    for col in OHLCV_COLUMNS:
        result[col] = result[col].astype("float64")

    return result
