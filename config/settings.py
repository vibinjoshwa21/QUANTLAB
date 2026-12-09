"""QuantLab configuration management.

Loads default configuration from YAML and provides typed access
to backtesting, strategy, and analytics parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default_config.yaml"


@dataclass(frozen=True)
class BacktestConfig:
    """Backtesting engine configuration."""

    initial_capital: float = 100_000.0
    commission_bps: float = 10.0
    slippage_bps: float = 5.0
    position_size: float = 1.0


@dataclass(frozen=True)
class MovingAverageConfig:
    """Moving average crossover strategy parameters."""

    short_window: int = 20
    long_window: int = 50


@dataclass(frozen=True)
class MeanReversionConfig:
    """Mean reversion strategy parameters."""

    lookback_period: int = 20
    entry_threshold: float = -2.0
    exit_threshold: float = 0.0


@dataclass(frozen=True)
class AnalyticsConfig:
    """Analytics and risk calculation parameters."""

    risk_free_rate: float = 0.0
    trading_days_per_year: int = 252


@dataclass(frozen=True)
class DataConfig:
    """Data loading and validation configuration."""

    required_columns: list[str] = field(
        default_factory=lambda: ["Date", "Open", "High", "Low", "Close", "Volume"]
    )
    optional_columns: list[str] = field(default_factory=lambda: ["Adj Close"])
    date_format: str | None = None


@dataclass(frozen=True)
class QuantLabConfig:
    """Top-level application configuration."""

    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    moving_average: MovingAverageConfig = field(default_factory=MovingAverageConfig)
    mean_reversion: MeanReversionConfig = field(default_factory=MeanReversionConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    data: DataConfig = field(default_factory=DataConfig)


def load_config(path: Path | None = None) -> QuantLabConfig:
    """Load configuration from YAML file.

    Args:
        path: Path to YAML config file. Uses default if None.

    Returns:
        Populated QuantLabConfig instance.
    """
    config_path = path or DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}

    if config_path.exists():
        with open(config_path) as f:
            raw = yaml.safe_load(f) or {}
        logger.info("Loaded configuration from %s", config_path)
    else:
        logger.warning("Config file not found at %s, using defaults", config_path)

    bt = raw.get("backtesting", {})
    ma = raw.get("strategies", {}).get("moving_average", {})
    mr = raw.get("strategies", {}).get("mean_reversion", {})
    an = raw.get("analytics", {})
    da = raw.get("data", {})

    return QuantLabConfig(
        backtest=BacktestConfig(
            initial_capital=bt.get("initial_capital", 100_000.0),
            commission_bps=bt.get("commission_bps", 10.0),
            slippage_bps=bt.get("slippage_bps", 5.0),
            position_size=bt.get("position_size", 1.0),
        ),
        moving_average=MovingAverageConfig(
            short_window=ma.get("short_window", 20),
            long_window=ma.get("long_window", 50),
        ),
        mean_reversion=MeanReversionConfig(
            lookback_period=mr.get("lookback_period", 20),
            entry_threshold=mr.get("entry_threshold", -2.0),
            exit_threshold=mr.get("exit_threshold", 0.0),
        ),
        analytics=AnalyticsConfig(
            risk_free_rate=an.get("risk_free_rate", 0.0),
            trading_days_per_year=an.get("trading_days_per_year", 252),
        ),
        data=DataConfig(
            required_columns=da.get(
                "required_columns", ["Date", "Open", "High", "Low", "Close", "Volume"]
            ),
            optional_columns=da.get("optional_columns", ["Adj Close"]),
            date_format=da.get("date_format"),
        ),
    )
