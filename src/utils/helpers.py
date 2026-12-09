"""
General-purpose utility helpers used across QuantLab.
"""
from __future__ import annotations

import logging
from typing import Union

logger = logging.getLogger(__name__)

Numeric = Union[int, float]


def validate_positive(value: Numeric, name: str) -> None:
    """Raise :class:`ValueError` if *value* is not strictly positive.

    Args:
        value: The numeric value to check.
        name: Human-readable label used in the error message.

    Raises:
        TypeError: If *value* is not a number.
        ValueError: If *value* is not positive (``<= 0``).
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a float as a human-readable percentage string.

    Args:
        value: Fractional value (e.g. ``0.1234`` → ``"12.34%"``).
        decimals: Number of decimal places in the output.

    Returns:
        Formatted string such as ``"12.34%"``.
    """
    return f"{value * 100:.{decimals}f}%"


def format_currency(value: float, decimals: int = 2) -> str:
    """Format a float as a US-dollar currency string.

    Args:
        value: Monetary amount.
        decimals: Number of decimal places.

    Returns:
        Formatted string such as ``"$1,234.56"`` or ``"-$500.00"`` for
        negative values.
    """
    if value < 0:
        return f"-${abs(value):,.{decimals}f}"
    return f"${value:,.{decimals}f}"


def safe_division(
    numerator: float,
    denominator: float,
    default: float = 0.0,
) -> float:
    """Divide *numerator* by *denominator*, returning *default* on zero.

    Args:
        numerator: The dividend.
        denominator: The divisor.
        default: Value returned when *denominator* is zero.

    Returns:
        Result of the division, or *default* if *denominator* is zero.
    """
    if denominator == 0:
        logger.debug(
            "Division by zero avoided (numerator=%s); returning default=%s",
            numerator,
            default,
        )
        return default
    return numerator / denominator
