"""
DataFrame validation for OHLCV market data.

Provides comprehensive checks for data quality before it enters the analytics
or backtesting pipeline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: list[str] = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS: list[str] = ["Open", "High", "Low", "Close"]


@dataclass
class ValidationResult:
    """Outcome of a :func:`validate_dataframe` call.

    Attributes:
        is_valid: ``True`` when no errors were found.
        errors: Critical issues that must be fixed before use.
        warnings: Non-critical observations the user should know about.
    """

    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        """Record an error and mark the result invalid."""
        self.errors.append(msg)
        self.is_valid = False

    def add_warning(self, msg: str) -> None:
        """Record a non-critical warning."""
        self.warnings.append(msg)

    def __str__(self) -> str:
        status = "VALID" if self.is_valid else "INVALID"
        parts = [f"ValidationResult: {status}"]
        for err in self.errors:
            parts.append(f"  ERROR: {err}")
        for warn in self.warnings:
            parts.append(f"  WARNING: {warn}")
        return "\n".join(parts)


def validate_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Run all quality checks on an OHLCV :class:`~pandas.DataFrame`.

    The DataFrame is expected to have a :class:`~pandas.DatetimeIndex` named
    ``Date`` and columns ``Open``, ``High``, ``Low``, ``Close``, ``Volume``.

    Args:
        df: The DataFrame to validate.

    Returns:
        A :class:`ValidationResult` summarising errors and warnings.
    """
    result = ValidationResult()

    if df is None or not isinstance(df, pd.DataFrame):
        result.add_error("Input is not a valid pandas DataFrame")
        return result

    # --- Minimum row count ---------------------------------------------------
    if len(df) < 2:
        result.add_error(f"DataFrame has only {len(df)} row(s); at least 2 are required")
        return result

    # --- Date index type ------------------------------------------------------
    if not isinstance(df.index, pd.DatetimeIndex):
        result.add_error(
            f"Index must be a DatetimeIndex, got {type(df.index).__name__}"
        )

    # --- Required columns -----------------------------------------------------
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        result.add_error(f"Missing required columns: {missing_cols}")
        # Many subsequent checks depend on these columns, so return early.
        return result

    # --- Duplicate dates ------------------------------------------------------
    if isinstance(df.index, pd.DatetimeIndex):
        dup_count = int(df.index.duplicated().sum())
        if dup_count > 0:
            result.add_error(f"Found {dup_count} duplicate date(s) in the index")

    # --- Missing values in OHLCV ----------------------------------------------
    for col in REQUIRED_COLUMNS:
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            result.add_error(f"Column '{col}' has {na_count} missing value(s)")

    # --- Negative prices ------------------------------------------------------
    for col in PRICE_COLUMNS:
        neg_count = int((df[col].dropna() < 0).sum())
        if neg_count > 0:
            result.add_error(f"Column '{col}' has {neg_count} negative value(s)")

    # --- High < Low -----------------------------------------------------------
    invalid_hl = int((df["High"].dropna() < df["Low"].dropna()).sum())
    if invalid_hl > 0:
        result.add_error(f"Found {invalid_hl} row(s) where High < Low")

    # --- Zero Close prices ----------------------------------------------------
    zero_close = int((df["Close"].dropna() == 0).sum())
    if zero_close > 0:
        result.add_error(f"Column 'Close' has {zero_close} zero value(s)")

    # --- Warnings -------------------------------------------------------------
    if (df["Volume"].dropna() == 0).all():
        result.add_warning("All Volume values are zero — volume data may be missing")

    if "Adj Close" not in df.columns:
        result.add_warning("'Adj Close' column is not present")

    # --- Log summary ----------------------------------------------------------
    if result.is_valid:
        logger.info("Validation passed with %d warning(s)", len(result.warnings))
    else:
        logger.warning(
            "Validation failed: %d error(s), %d warning(s)",
            len(result.errors),
            len(result.warnings),
        )

    return result
