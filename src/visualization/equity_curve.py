"""Equity curve and cumulative returns visualizations."""

from __future__ import annotations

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


def plot_equity_curve(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series | None = None,
    title: str = "Portfolio Equity Curve",
    strategy_name: str = "Strategy",
) -> go.Figure:
    """Plot equity curve with optional benchmark overlay.

    Args:
        equity_curve: Series indexed by datetime with portfolio value.
        benchmark_curve: Optional benchmark equity series for comparison.
        title: Chart title.
        strategy_name: Label for the strategy trace.

    Returns:
        A Plotly Figure (caller decides whether to show/save it).
    """
    if equity_curve is None or equity_curve.empty:
        return _empty_figure("No equity data available", title)

    fig = go.Figure()

    # Strategy equity line
    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=equity_curve.values,
            mode="lines",
            name=strategy_name,
            line=dict(color="#1f77b4", width=2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: $%{y:,.2f}<extra></extra>",
        )
    )

    # Optional benchmark overlay
    if benchmark_curve is not None and not benchmark_curve.empty:
        fig.add_trace(
            go.Scatter(
                x=benchmark_curve.index,
                y=benchmark_curve.values,
                mode="lines",
                name="Benchmark",
                line=dict(color="gray", width=1.5, dash="dash"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: $%{y:,.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        template="plotly_white",
        height=500,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig


def plot_cumulative_returns(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    title: str = "Cumulative Returns",
) -> go.Figure:
    """Plot cumulative returns comparison.

    Cumulative returns are computed as ``(1 + r).cumprod() - 1`` so that the
    series starts at 0 %.

    Args:
        strategy_returns: Daily simple returns for the strategy.
        benchmark_returns: Optional daily simple returns for the benchmark.
        title: Chart title.

    Returns:
        A Plotly Figure.
    """
    if strategy_returns is None or strategy_returns.empty:
        return _empty_figure("No return data available", title)

    cum_strategy = (1 + strategy_returns).cumprod() - 1

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=cum_strategy.index,
            y=cum_strategy.values * 100,
            mode="lines",
            name="Strategy",
            line=dict(color="#1f77b4", width=2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Return: %{y:.2f}%<extra></extra>",
        )
    )

    if benchmark_returns is not None and not benchmark_returns.empty:
        cum_bench = (1 + benchmark_returns).cumprod() - 1
        fig.add_trace(
            go.Scatter(
                x=cum_bench.index,
                y=cum_bench.values * 100,
                mode="lines",
                name="Benchmark",
                line=dict(color="gray", width=1.5, dash="dash"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Return: %{y:.2f}%<extra></extra>",
            )
        )

    # Zero reference line
    fig.add_hline(y=0, line_dash="dot", line_color="black", line_width=0.5)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        yaxis_ticksuffix="%",
        template="plotly_white",
        height=500,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
    )

    return fig
