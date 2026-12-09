"""Transaction cost model for backtesting.

Provides a simple, symmetric cost model based on basis points for commission
and slippage.  Costs are applied to the absolute value of position changes
(turnover), so they are identical for entries and exits.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TransactionCosts:
    """Immutable transaction-cost specification.

    Attributes:
        commission_bps: Brokerage commission in basis points (1 bp = 0.01%).
        slippage_bps: Estimated market-impact / slippage in basis points.

    Notes:
        Costs are **symmetric** – the same rate is charged on both entry
        (buying) and exit (selling) legs of a trade.
    """

    commission_bps: float = 10.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if self.commission_bps < 0:
            raise ValueError(
                f"commission_bps must be non-negative, got {self.commission_bps}"
            )
        if self.slippage_bps < 0:
            raise ValueError(
                f"slippage_bps must be non-negative, got {self.slippage_bps}"
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def total_cost_rate(self) -> float:
        """Total one-way cost as a decimal fraction.

        Example
        -------
        >>> TransactionCosts(commission_bps=10, slippage_bps=5).total_cost_rate
        0.0015
        """
        return (self.commission_bps + self.slippage_bps) / 10_000

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate_costs(self, position_changes: pd.Series) -> pd.Series:
        """Calculate transaction costs from absolute position turnover.

        Parameters
        ----------
        position_changes : pd.Series
            Series of **absolute** position changes (``|Δposition|``).
            Values must be non-negative.

        Returns
        -------
        pd.Series
            Transaction costs for each period as decimal fractions of
            portfolio value.  Always non-negative; zero on days without
            position changes.

        Notes
        -----
        ``cost[t] = |position_change[t]| * total_cost_rate``

        Costs are symmetric: buying and selling incur the same rate.
        """
        if position_changes.empty:
            return pd.Series(dtype=float)

        # Defensive abs() – callers *should* pass absolute values but we
        # guard against sign errors without raising.
        costs = position_changes.abs() * self.total_cost_rate
        return costs
