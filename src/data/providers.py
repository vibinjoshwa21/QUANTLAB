"""
Data-provider abstraction layer for QuantLab.

Defines a common interface (:class:`DataProvider`) that every data source must
implement, and ships a :class:`CSVProvider` for local CSV files.  Additional
providers (APIs, databases, etc.) can be added by subclassing
:class:`DataProvider`.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.data.loader import load_csv

logger = logging.getLogger(__name__)


class DataProvider(ABC):
    """Abstract base class for all market-data providers.

    Subclasses must implement :meth:`fetch` to return an OHLCV DataFrame
    indexed by date.
    """

    @abstractmethod
    def fetch(
        self,
        ticker: str,
        start: Optional[Union[str, datetime]] = None,
        end: Optional[Union[str, datetime]] = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV data for a given ticker and date range.

        Args:
            ticker: Instrument symbol (e.g. ``"AAPL"``).
            start: Start date (inclusive).  ``None`` means earliest available.
            end: End date (inclusive).  ``None`` means latest available.

        Returns:
            A :class:`~pandas.DataFrame` with a :class:`~pandas.DatetimeIndex`
            and at least ``Open``, ``High``, ``Low``, ``Close``, ``Volume``
            columns.
        """
        ...  # pragma: no cover


class CSVProvider(DataProvider):
    """Load OHLCV data from CSV files stored in a local directory.

    The provider looks for a file named ``<ticker>.csv`` inside *directory*.

    Args:
        directory: Root directory containing per-ticker CSV files.
    """

    def __init__(self, directory: Union[str, Path]) -> None:
        self._directory = Path(directory)
        if not self._directory.is_dir():
            raise NotADirectoryError(
                f"CSV directory does not exist: {self._directory}"
            )
        logger.info("CSVProvider initialised with directory: %s", self._directory)

    def fetch(
        self,
        ticker: str,
        start: Optional[Union[str, datetime]] = None,
        end: Optional[Union[str, datetime]] = None,
    ) -> pd.DataFrame:
        """Load ``<ticker>.csv`` from the configured directory.

        Args:
            ticker: File stem (e.g. ``"AAPL"`` → ``AAPL.csv``).
            start: If provided, rows before this date are dropped.
            end: If provided, rows after this date are dropped.

        Returns:
            Date-indexed OHLCV DataFrame.

        Raises:
            FileNotFoundError: If the CSV for *ticker* does not exist.
        """
        csv_path = self._directory / f"{ticker}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"No CSV file found for ticker '{ticker}' at {csv_path}"
            )

        logger.info("CSVProvider: loading %s", csv_path)
        df = load_csv(csv_path)

        # Apply optional date bounds
        if start is not None:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df.loc[df.index <= pd.Timestamp(end)]

        return df
