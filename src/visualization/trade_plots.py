"""Trade-level visualizations: signals on price, return distributions, rolling Sharpe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _empty_figure(message: str, title: str) -> go.Figure:
    """Return a blank figure with a centered annotation."""
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=500,
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16, color="gray"),
            )
        ],
    )
    return fig


# ---------------------------------------------------------------------------
# Signals on price
# ---------------------------------------------------------------------------

def plot_signals_on_price(
    prices: pd.Series,
    positions: pd.Series,
    strategy_name: str = "Strategy",
    title: str = "Price with Trading Signals",
) -> go.Figure:
    """Plot price chart with entry/exit markers and position shading.

    Entry is detected where position transitions from 0 → non-zero.
    Exit is detected where position transitions from non-zero → 0.

    Args:
        prices: Price series indexed by datetime.
        positions: Position series (0 = flat, 1 = long) aligned with *prices*.
        strategy_name: Label used in the legend.
        title: Chart title.

    Returns:
        A Plotly Figure.
    """
    if prices is None or prices.empty:
        return _empty_figure("No price data available", title)
    if positions is None or positions.empty:
        return _empty_figure("No position data available", title)

    # Align the two series on a common index
    prices, positions = prices.align(positions, join="inner")

    fig = go.Figure()

    # --- Price line ---
    fig.add_trace(
        go.Scatter(
            x=prices.index,
            y=prices.values,
            mode="lines",
            name=f"{strategy_name} Price",
            line=dict(color="#1f77b4", width=1.5),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Price: $%{y:,.2f}<extra></extra>",
        )
    )

    # --- Detect entries (0→1) and exits (1→0) ---
    pos_shifted = positions.shift(1, fill_value=0)
    entries = positions.index[(pos_shifted == 0) & (positions != 0)]
    exits = positions.index[(pos_shifted != 0) & (positions == 0)]

    if len(entries) > 0:
        fig.add_trace(
            go.Scatter(
                x=entries,
                y=prices.loc[entries].values,
                mode="markers",
                name="Entry",
                marker=dict(
                    symbol="triangle-up",
                    size=12,
                    color="#2ca02c",
                    line=dict(width=1, color="darkgreen"),
                ),
                hovertemplate="ENTRY<br>Date: %{x|%Y-%m-%d}<br>Price: $%{y:,.2f}<extra></extra>",
            )
        )

    if len(exits) > 0:
        fig.add_trace(
            go.Scatter(
                x=exits,
                y=prices.loc[exits].values,
                mode="markers",
                name="Exit",
                marker=dict(
                    symbol="triangle-down",
                    size=12,
                    color="#d62728",
                    line=dict(width=1, color="darkred"),
                ),
                hovertemplate="EXIT<br>Date: %{x|%Y-%m-%d}<br>Price: $%{y:,.2f}<extra></extra>",
            )
        )

    # --- Shade long-position periods ---
    in_position = False
    start_dt = None
    for dt, pos in positions.items():
        if pos != 0 and not in_position:
            in_position = True
            start_dt = dt
        elif pos == 0 and in_position:
            in_position = False
            fig.add_vrect(
                x0=start_dt,
                x1=dt,
                fillcolor="rgba(44, 160, 44, 0.08)",
                line_width=0,
                layer="below",
            )
    # Handle position still open at end of data
    if in_position and start_dt is not None:
        fig.add_vrect(
            x0=start_dt,
            x1=positions.index[-1],
            fillcolor="rgba(44, 160, 44, 0.08)",
            line_width=0,
            layer="below",
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price ($)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.2f",
        template="plotly_white",
        height=500,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig


# ---------------------------------------------------------------------------
# Trade return distribution
# ---------------------------------------------------------------------------

def plot_trade_returns_distribution(
    trade_returns: list[float],
    title: str = "Trade Return Distribution",
) -> go.Figure:
    """Histogram of individual trade returns.

    Positive returns are shown in green, negative in red, with a vertical
    reference line at zero and a win-rate annotation.

    Args:
        trade_returns: List of per-trade return values (decimals, e.g. 0.05
            for a 5 % gain).
        title: Chart title.

    Returns:
        A Plotly Figure.
    """
    if not trade_returns:
        return _empty_figure("No trade data available", title)

    returns_pct = [r * 100 for r in trade_returns]
    winners = [r for r in returns_pct if r > 0]
    losers = [r for r in returns_pct if r <= 0]
    win_rate = len(winners) / len(returns_pct) * 100

    fig = go.Figure()

    # Determine shared bins
    all_min = min(returns_pct)
    all_max = max(returns_pct)
    bin_size = max((all_max - all_min) / 30, 0.5)

    if winners:
        fig.add_trace(
            go.Histogram(
                x=winners,
                name="Winners",
                marker_color="#2ca02c",
                opacity=0.8,
                xbins=dict(start=0, size=bin_size),
                hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
            )
        )

    if losers:
        fig.add_trace(
            go.Histogram(
                x=losers,
                name="Losers",
                marker_color="#d62728",
                opacity=0.8,
                xbins=dict(end=0, size=bin_size),
                hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
            )
        )

    # Zero reference line
    fig.add_vline(x=0, line_dash="dash", line_color="black", line_width=1)

    # Win-rate annotation
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.98,
        y=0.95,
        text=f"Win Rate: {win_rate:.1f}%<br>Trades: {len(returns_pct)}",
        showarrow=False,
        font=dict(size=13),
        bgcolor="white",
        bordercolor="gray",
        borderwidth=1,
        borderpad=6,
        align="right",
    )

    fig.update_layout(
        title=title,
        xaxis_title="Trade Return (%)",
        yaxis_title="Number of Trades",
        xaxis_ticksuffix="%",
        barmode="overlay",
        template="plotly_white",
        height=450,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig


# ---------------------------------------------------------------------------
# Rolling Sharpe ratio
# ---------------------------------------------------------------------------

def plot_rolling_sharpe(
    daily_returns: pd.Series,
    window: int = 63,
    trading_days: int = 252,
    title: str = "Rolling Sharpe Ratio",
) -> go.Figure:
    """Plot rolling annualised Sharpe ratio.

    The rolling Sharpe is computed as::

        rolling_mean / rolling_std * sqrt(trading_days)

    over the specified *window* of trading days.

    Args:
        daily_returns: Daily simple returns indexed by datetime.
        window: Look-back window in trading days (default ≈ 3 months).
        trading_days: Number of trading days per year for annualisation.
        title: Chart title.

    Returns:
        A Plotly Figure.
    """
    if daily_returns is None or daily_returns.empty:
        return _empty_figure("No return data available", title)

    if len(daily_returns) < window:
        return _empty_figure(
            f"Insufficient data (need ≥ {window} observations)", title
        )

    rolling_mean = daily_returns.rolling(window).mean()
    rolling_std = daily_returns.rolling(window).std()

    # Avoid division by zero: where std is 0 Sharpe is undefined → NaN
    rolling_sharpe = np.where(
        rolling_std != 0,
        (rolling_mean / rolling_std) * np.sqrt(trading_days),
        np.nan,
    )
    rolling_sharpe_series = pd.Series(
        rolling_sharpe, index=daily_returns.index, name="Rolling Sharpe"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=rolling_sharpe_series.index,
            y=rolling_sharpe_series.values,
            mode="lines",
            name=f"Rolling Sharpe ({window}d)",
            line=dict(color="#ff7f0e", width=1.5),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
        )
    )

    # Reference lines
    fig.add_hline(y=0, line_dash="dot", line_color="black", line_width=0.5)
    fig.add_hline(
        y=1,
        line_dash="dash",
        line_color="green",
        line_width=0.5,
        annotation_text="Sharpe = 1",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=-1,
        line_dash="dash",
        line_color="red",
        line_width=0.5,
        annotation_text="Sharpe = -1",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Annualised Sharpe Ratio",
        template="plotly_white",
        height=400,
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig
