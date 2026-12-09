"""Drawdown chart and monthly returns heatmap visualizations."""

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


def plot_drawdown(
    drawdown_series: pd.Series,
    title: str = "Portfolio Drawdown",
) -> go.Figure:
    """Plot drawdown chart as a filled area below zero.

    Args:
        drawdown_series: Series of drawdown values (negative or zero) indexed
            by datetime.  Values should already be in decimal form (e.g. -0.15
            for a 15 % drawdown).
        title: Chart title.

    Returns:
        A Plotly Figure with the drawdown area and maximum-drawdown annotation.
    """
    if drawdown_series is None or drawdown_series.empty:
        return _empty_figure("No drawdown data available", title)

    # Ensure values are non-positive (convention: drawdowns ≤ 0)
    dd = drawdown_series.copy()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values * 100,  # display as percentage
            mode="lines",
            name="Drawdown",
            line=dict(color="#d62728", width=1),
            fill="tozeroy",
            fillcolor="rgba(214, 39, 40, 0.25)",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )

    # Annotate maximum drawdown point
    max_dd_idx = dd.idxmin()
    max_dd_val = dd.loc[max_dd_idx]

    fig.add_annotation(
        x=max_dd_idx,
        y=max_dd_val * 100,
        text=f"Max DD: {max_dd_val * 100:.2f}%",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#d62728",
        font=dict(color="#d62728", size=12),
        bgcolor="white",
        bordercolor="#d62728",
        borderwidth=1,
        borderpad=4,
        ax=0,
        ay=-40,
    )

    # Zero reference line
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=0.5)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        yaxis_ticksuffix="%",
        template="plotly_white",
        height=400,
        showlegend=False,
        hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig


_MONTH_LABELS: list[str] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def plot_monthly_returns_heatmap(
    daily_returns: pd.Series,
    title: str = "Monthly Returns",
) -> go.Figure:
    """Create a monthly return heatmap.

    Rows represent years and columns represent months (Jan–Dec).  Daily returns
    are aggregated to monthly via ``(1 + r).prod() - 1``.

    Args:
        daily_returns: Daily simple returns indexed by datetime.
        title: Chart title.

    Returns:
        A Plotly Figure with the annotated heatmap.
    """
    if daily_returns is None or daily_returns.empty:
        return _empty_figure("No return data available", title)

    # Aggregate daily → monthly returns
    monthly = daily_returns.groupby(
        [daily_returns.index.year, daily_returns.index.month]
    ).apply(lambda r: (1 + r).prod() - 1)

    # Build a year × month matrix
    years = sorted(set(idx[0] for idx in monthly.index))
    matrix: list[list[float | None]] = []
    text_matrix: list[list[str]] = []

    for year in years:
        row: list[float | None] = []
        text_row: list[str] = []
        for month in range(1, 13):
            if (year, month) in monthly.index:
                val = float(monthly.loc[(year, month)])
                row.append(val * 100)  # percentage for display
                text_row.append(f"{val * 100:.2f}%")
            else:
                row.append(None)
                text_row.append("")
        matrix.append(row)
        text_matrix.append(text_row)

    z = np.array(matrix, dtype=float)

    # Symmetric color range centred on zero
    abs_max = float(np.nanmax(np.abs(z))) if not np.all(np.isnan(z)) else 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=_MONTH_LABELS,
            y=[str(y) for y in years],
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorscale=[
                [0.0, "#d62728"],   # red  – most negative
                [0.5, "white"],     # zero
                [1.0, "#2ca02c"],   # green – most positive
            ],
            zmin=-abs_max,
            zmax=abs_max,
            colorbar=dict(title="Return (%)", ticksuffix="%"),
            hovertemplate=(
                "Year: %{y}<br>Month: %{x}<br>Return: %{text}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Year",
        yaxis_autorange="reversed",  # most recent year on top
        template="plotly_white",
        height=max(300, 60 * len(years) + 100),
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig
