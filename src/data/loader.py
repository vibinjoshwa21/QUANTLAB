"""
CSV data loading utilities for QuantLab.

Supports loading OHLCV market data from local CSV files or in-memory buffers
(e.g. Streamlit ``UploadedFile`` objects).
"""
from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path
from typing import IO, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

# Common date formats tried during auto-detection (order matters)
_DATE_FORMATS: list[str] = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%m-%d-%Y",
    "%d-%m-%Y",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%d-%b-%Y",
    "%b %d, %Y",
]


def _resolve_buffer(path_or_buffer: Union[str, Path, IO]) -> Union[str, IO]:
    """Normalise *path_or_buffer* into something :func:`pd.read_csv` accepts."""
    if isinstance(path_or_buffer, Path):
        return str(path_or_buffer)
    # Streamlit UploadedFile and similar objects expose a `.read()` method.
    if hasattr(path_or_buffer, "read"):
        content = path_or_buffer.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        # Reset for potential re-reads by the caller.
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        return StringIO(content)
    return path_or_buffer  # str path


def _find_date_column(df: pd.DataFrame) -> Optional[str]:
    """Return the name of the first column that looks like a date column."""
    for col in df.columns:
        if col.strip().lower() in {"date", "datetime", "timestamp", "time"}:
            return col
    return None


def _parse_dates(
    series: pd.Series,
    date_format: Optional[str] = None,
) -> pd.Series:
    """Parse a string series to datetime, trying *date_format* first."""
    if date_format is not None:
        try:
            return pd.to_datetime(series, format=date_format)
        except (ValueError, TypeError):
            logger.warning(
                "Explicit date_format '%s' failed; falling back to auto-detection",
                date_format,
            )

    # Try each known format
    for fmt in _DATE_FORMATS:
        try:
            parsed = pd.to_datetime(series, format=fmt)
            logger.debug("Auto-detected date format: %s", fmt)
            return parsed
        except (ValueError, TypeError):
            continue

    # Last resort – let pandas infer
    logger.info("All explicit formats failed; using pandas inference for dates")
    return pd.to_datetime(series, infer_datetime_format=True)


def load_csv(
    path_or_buffer: Union[str, Path, IO],
    date_format: Optional[str] = None,
) -> pd.DataFrame:
    """Load a CSV file into a date-indexed :class:`~pandas.DataFrame`.

    The function expects at least a *Date* column and the standard OHLCV
    columns (``Open``, ``High``, ``Low``, ``Close``, ``Volume``).

    Args:
        path_or_buffer: File path, :class:`~pathlib.Path`, or readable buffer
            (e.g. a Streamlit ``UploadedFile``).
        date_format: Optional :func:`~datetime.datetime.strftime` format
            string.  When ``None`` the format is auto-detected.

    Returns:
        A :class:`~pandas.DataFrame` sorted by date ascending with the
        date column set as the index.

    Raises:
        ValueError: If no date-like column is found in the CSV.
        FileNotFoundError: If *path_or_buffer* is a path that does not exist.
    """
    source = _resolve_buffer(path_or_buffer)

    if isinstance(source, str) and not Path(source).exists():
        raise FileNotFoundError(f"CSV file not found: {source}")

    logger.info("Loading CSV data from %s", source if isinstance(source, str) else "buffer")

    df: pd.DataFrame = pd.read_csv(source)

    # Strip leading/trailing whitespace from column names
    df.columns = df.columns.str.strip()

    # Identify and parse the date column
    date_col = _find_date_column(df)
    if date_col is None:
        raise ValueError(
            "No date column found. Expected one of: Date, Datetime, Timestamp, Time. "
            f"Got columns: {list(df.columns)}"
        )

    df[date_col] = _parse_dates(df[date_col], date_format=date_format)
    df = df.rename(columns={date_col: "Date"})
    df = df.set_index("Date")
    df = df.sort_index(ascending=True)

    logger.info(
        "Loaded %d rows × %d columns (date range: %s to %s)",
        len(df),
        len(df.columns),
        df.index.min(),
        df.index.max(),
    )

    return df
