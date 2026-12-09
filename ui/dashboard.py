"""Dashboard Overview page: system status, quick navigation, and workflow overview."""

from __future__ import annotations

import streamlit as st

from src.analytics.metrics import compute_all_metrics
from src.engine.backtester import BacktestResult


def render_dashboard_page() -> None:
    """Render the main Overview dashboard."""
    st.title("🔬 QuantLab — Quantitative Backtesting Platform")
    st.markdown(
        """
        **QuantLab** is an institutional-grade, vectorized quantitative trading backtesting system.
        It models real-world execution frictions, enforces strict look-ahead bias prevention,
        and computes comprehensive performance and risk analytics.
        """
    )

    # Status Cards
    st.subheader("System Status")
    c1, c2, c3, c4 = st.columns(4)

    has_data = "active_ohlcv" in st.session_state and st.session_state["active_ohlcv"] is not None
    has_strategy = "active_strategy" in st.session_state and st.session_state["active_strategy"] is not None
    has_backtest = "backtest_result" in st.session_state and st.session_state["backtest_result"] is not None

    with c1:
        if has_data:
            df = st.session_state["active_ohlcv"]
            st.success(f"**Data Loaded**\n\n{len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")
        else:
            st.info("**Data**\n\nNo dataset loaded")

    with c2:
        if has_strategy:
            strat = st.session_state["active_strategy"]
            st.success(f"**Strategy**\n\n`{strat.name}`")
        else:
            st.info("**Strategy**\n\nMoving Average (Default)")

    with c3:
        capital = st.session_state.get("initial_capital", 100_000.0)
        costs = st.session_state.get("active_costs")
        comm = costs.commission_bps if costs else 10.0
        slip = costs.slippage_bps if costs else 5.0
        st.success(f"**Capital & Costs**\n\n${capital:,.0f} | {comm+slip:.1f} bps friction")

    with c4:
        if has_backtest:
            res: BacktestResult = st.session_state["backtest_result"]
            pnl = res.portfolio.final_capital - res.portfolio.initial_capital
            pnl_pct = (res.portfolio.final_capital / res.portfolio.initial_capital - 1) * 100
            st.success(f"**Backtest Status**\n\nNet P&L: **{pnl_pct:+.2f}%** (${pnl:+,.2f})")
        else:
            st.warning("**Backtest Status**\n\nPending Execution")

    st.divider()

    # If a backtest is available, show high-level executive summary
    if has_backtest:
        st.subheader("⚡ Latest Backtest Performance Highlights")
        res = st.session_state["backtest_result"]
        metrics = compute_all_metrics(res.portfolio)

        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Total Return", f"{metrics.total_return * 100:+.2f}%")
        h2.metric("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
        h3.metric("Max Drawdown", f"{metrics.max_drawdown * 100:.2f}%")
        h4.metric("Win Rate", f"{metrics.win_rate * 100:.1f}%")
        h5.metric("Completed Trades", f"{metrics.num_trades}")

        st.info("💡 For deep-dive risk decomposition, drawdown charts, and benchmark comparisons, navigate to the **Analytics** page.")
        st.divider()

    # Systematic Workflow Guide
    st.subheader("🗺️ Recommended Quantitative Research Workflow")
    w1, w2, w3, w4 = st.columns(4)

    with w1:
        st.markdown("### 1. Load Data")
        st.markdown(
            "Go to **Market Data** to inspect historical OHLCV data. "
            "Validate price integrity, filter date windows, or test multi-ticker series."
        )

    with w2:
        st.markdown("### 2. Configure Strategy")
        st.markdown(
            "Go to **Strategies** to select between Moving Average Crossover and Mean Reversion. "
            "Tune lookback windows, Z-score thresholds, and transaction frictions."
        )

    with w3:
        st.markdown("### 3. Run Simulation")
        st.markdown(
            "Go to **Backtest** to execute the simulation. "
            "Review anti-lookahead signal execution, position trade logs, and export CSVs."
        )

    with w4:
        st.markdown("### 4. Analyze & Compare")
        st.markdown(
            "Go to **Analytics** to evaluate Sharpe/Sortino ratios, underwater drawdowns, "
            "monthly heatmaps, and compare against the Buy-and-Hold benchmark."
        )

    st.divider()

    # Core Engineering Principles
    st.subheader("🏛️ Engineering & Mathematical Foundations")
    st.markdown(
        """
        - **Zero Look-Ahead Bias:** Signals established at close($t$) dictate positions for the close($t$) to close($t+1$) period.
        - **Realistic Frictions:** Symmetric brokerage commission and market impact slippage charged on absolute position turnover.
        - **Vectorized Performance:** Core execution runs with vectorized NumPy and pandas routines without unoptimized bar loops.
        - **Benchmark Parity:** Strategies are evaluated against a buy-and-hold benchmark evaluated over the exact same historical timeline.
        """
    )
