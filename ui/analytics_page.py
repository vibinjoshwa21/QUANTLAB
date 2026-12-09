"""Analytics page: comprehensive performance and risk analytics, benchmark comparison, and charts."""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from src.analytics.benchmark import BenchmarkResult, compare_strategy_to_benchmark
from src.analytics.metrics import PerformanceMetrics, compute_all_metrics, extract_trades
from src.analytics.risk import calculate_drawdown_series
from src.engine.backtester import BacktestResult
from src.visualization.drawdown import plot_drawdown, plot_monthly_returns_heatmap
from src.visualization.equity_curve import plot_cumulative_returns
from src.visualization.trade_plots import (
    plot_rolling_sharpe,
    plot_trade_returns_distribution,
)

logger = logging.getLogger(__name__)


def render_analytics_page() -> None:
    """Render the detailed analytics, benchmark comparison, and risk visualizers."""
    st.header("📊 Performance & Risk Analytics")
    st.markdown(
        "Mathematically rigorous performance attribution, drawdown analysis, and "
        "benchmark comparisons over identical evaluation windows."
    )

    if "backtest_result" not in st.session_state or st.session_state["backtest_result"] is None:
        st.warning("⚠️ No backtest results available. Please run a backtest on the **Backtest** page first.")
        return

    result: BacktestResult = st.session_state["backtest_result"]
    portfolio = result.portfolio
    benchmark: BenchmarkResult | None = st.session_state.get("benchmark_result")

    # Compute comprehensive metrics
    metrics: PerformanceMetrics = compute_all_metrics(portfolio)

    # 1. Performance Overview Cards
    st.subheader("🎯 Key Risk & Return Metrics")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Total Return", f"{metrics.total_return * 100:+.2f}%")
    r1.metric("CAGR", f"{metrics.cagr * 100:+.2f}%")

    r2.metric("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
    r2.metric("Sortino Ratio", f"{metrics.sortino_ratio:.2f}")

    r3.metric("Annualized Volatility", f"{metrics.annualized_volatility * 100:.2f}%")
    r3.metric("Maximum Drawdown", f"{metrics.max_drawdown * 100:.2f}%")

    r4.metric("Calmar Ratio", f"{metrics.calmar_ratio:.2f}")
    r4.metric("Profit Factor", f"{metrics.profit_factor:.2f}")

    # Trade-level statistics cards
    st.subheader("🎲 Trade Execution & Attribution Statistics")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Completed Trades", f"{metrics.num_trades}")
    t2.metric("Win Rate", f"{metrics.win_rate * 100:.1f}%")
    t3.metric("Avg Trade Return", f"{metrics.avg_trade_return * 100:+.2f}%")
    t4.metric("Avg Holding Period", f"{metrics.avg_holding_period:.1f} days")

    # 2. Side-by-side Benchmark Comparison
    if benchmark is not None:
        st.subheader("⚖️ Strategy vs Buy-and-Hold Benchmark Comparison")
        comp = compare_strategy_to_benchmark(portfolio, benchmark)

        comparison_data = {
            "Metric": [
                "Cumulative Total Return",
                "Compound Annual Growth Rate (CAGR)",
                "Annualized Volatility",
                "Sharpe Ratio (Rf=0%)",
                "Maximum Drawdown",
                "Friction / Costs Applied",
            ],
            f"Strategy ({result.strategy_name})": [
                f"{metrics.total_return * 100:+.2f}%",
                f"{metrics.cagr * 100:+.2f}%",
                f"{metrics.annualized_volatility * 100:.2f}%",
                f"{metrics.sharpe_ratio:.2f}",
                f"{metrics.max_drawdown * 100:.2f}%",
                f"${portfolio.total_costs:,.2f}",
            ],
            "Buy & Hold Benchmark": [
                f"{benchmark.total_return * 100:+.2f}%",
                f"{benchmark.cagr * 100:+.2f}%",
                f"{benchmark.annualized_volatility * 100:.2f}%",
                f"{benchmark.sharpe_ratio:.2f}",
                f"{benchmark.max_drawdown * 100:.2f}%",
                benchmark.cost_description,
            ],
            "Alpha / Difference": [
                f"{comp.excess_return * 100:+.2f}%",
                f"{(metrics.cagr - benchmark.cagr) * 100:+.2f}%",
                f"{(metrics.annualized_volatility - benchmark.annualized_volatility) * 100:+.2f}%",
                f"{comp.excess_sharpe:+.2f}",
                f"{(benchmark.max_drawdown - metrics.max_drawdown) * 100:+.2f}% (Lower is better)",
                "-",
            ],
        }
        df_comp = pd.DataFrame(comparison_data)
        st.table(df_comp)

        st.caption(f"**Tracking Error (Annualized):** `{comp.tracking_error * 100:.2f}%`")

    # 3. Drawdown Analysis
    st.subheader("📉 Drawdown Underwater Chart")
    drawdown_series = calculate_drawdown_series(portfolio.equity_curve)
    fig_dd = plot_drawdown(drawdown_series, title=f"Underwater Drawdown ({result.strategy_name})")
    st.plotly_chart(fig_dd, use_container_width=True)

    # 4. Monthly Returns Heatmap
    st.subheader("🗓️ Monthly Returns Heatmap")
    fig_heatmap = plot_monthly_returns_heatmap(
        portfolio.daily_returns,
        title=f"Monthly Net Returns (%) — {result.strategy_name}",
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    # 5. Trade Returns Distribution & Rolling Sharpe
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("📊 Trade Return Distribution")
        ohlcv = st.session_state.get("active_ohlcv")
        if ohlcv is not None and "Close" in ohlcv.columns:
            trades = extract_trades(portfolio.positions, ohlcv["Close"], portfolio.trade_log)
            trade_returns = [t.return_pct for t in trades]
            fig_dist = plot_trade_returns_distribution(
                trade_returns,
                title="Trade Returns Histogram",
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.caption("Trade returns distribution requires active close prices.")

    with col_g2:
        st.subheader("🌊 Rolling Sharpe Ratio")
        fig_rolling = plot_rolling_sharpe(
            portfolio.daily_returns,
            window=63,  # ~3 months
            title="63-Day Rolling Sharpe Ratio",
        )
        st.plotly_chart(fig_rolling, use_container_width=True)
