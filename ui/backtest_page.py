"""Backtest execution page: run simulation, display execution summary, trade log, and equity curves."""

from __future__ import annotations

import logging
from io import StringIO

import pandas as pd
import streamlit as st

from src.analytics.benchmark import calculate_buy_and_hold
from src.engine.backtester import BacktestResult, Backtester
from src.engine.costs import TransactionCosts
from src.strategies.base import Strategy
from src.strategies.moving_average import MovingAverageCrossover
from src.visualization.equity_curve import plot_equity_curve
from src.visualization.trade_plots import plot_signals_on_price

logger = logging.getLogger(__name__)


def render_backtest_page() -> None:
    """Render the Backtest execution and simulation view."""
    st.header("⚡ Backtest Execution & Simulation Engine")
    st.markdown(
        "Execute vectorized historical simulation with strict look-ahead bias prevention, "
        "turnover cost accounting, and position tracking."
    )

    # Check prerequisites
    if "active_ohlcv" not in st.session_state or st.session_state["active_ohlcv"] is None:
        st.warning("⚠️ No market data loaded. Please visit the **Market Data** page first to load a dataset.")
        return

    ohlcv: pd.DataFrame = st.session_state["active_ohlcv"]

    # Default strategy & costs if not yet explicitly set
    if "active_strategy" not in st.session_state or st.session_state["active_strategy"] is None:
        st.session_state["active_strategy"] = MovingAverageCrossover(short_window=20, long_window=50)

    if "active_costs" not in st.session_state or st.session_state["active_costs"] is None:
        st.session_state["active_costs"] = TransactionCosts(commission_bps=10.0, slippage_bps=5.0)

    if "initial_capital" not in st.session_state:
        st.session_state["initial_capital"] = 100_000.0

    strategy: Strategy = st.session_state["active_strategy"]
    costs: TransactionCosts = st.session_state["active_costs"]
    initial_capital: float = float(st.session_state["initial_capital"])

    # Execution controls
    col_info1, col_info2, col_btn = st.columns([1.5, 1.5, 1.0])
    with col_info1:
        st.markdown(f"**Strategy:** `{strategy.name}`")
        st.markdown(f"**Parameters:** `{strategy.get_parameters()}`")
    with col_info2:
        st.markdown(f"**Initial Capital:** `${initial_capital:,.2f}`")
        st.markdown(f"**Total Friction:** `{costs.total_cost_rate * 10000:.1f} bps` ({costs.commission_bps} comm + {costs.slippage_bps} slip)")

    with col_btn:
        st.write("")
        run_btn = st.button("🚀 Run Backtest", type="primary", use_container_width=True)

    # Trigger simulation
    if run_btn or ("backtest_result" not in st.session_state and st.session_state.get("auto_run", True)):
        st.session_state["auto_run"] = False
        with st.spinner("Simulating portfolio and executing strategy signals..."):
            bt = Backtester(costs=costs, initial_capital=initial_capital)
            try:
                result: BacktestResult = bt.run(ohlcv, strategy)
                st.session_state["backtest_result"] = result

                # Precompute benchmark over identical dates and initial capital
                bench_result = calculate_buy_and_hold(ohlcv, initial_capital=initial_capital, costs=costs)
                st.session_state["benchmark_result"] = bench_result
                st.success("Backtest simulation completed successfully!")
            except Exception as e:
                st.error(f"Backtesting error: {e}")
                logger.exception("Error executing backtest")
                return

    if "backtest_result" not in st.session_state or st.session_state["backtest_result"] is None:
        st.info("Click **Run Backtest** above to execute the simulation.")
        return

    result = st.session_state["backtest_result"]
    portfolio = result.portfolio
    benchmark = st.session_state.get("benchmark_result")

    # High-level summary metrics
    st.subheader("📋 Execution Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Initial Capital", f"${portfolio.initial_capital:,.2f}")
    c2.metric("Final Capital", f"${portfolio.final_capital:,.2f}")
    net_pnl = portfolio.final_capital - portfolio.initial_capital
    net_return_pct = (portfolio.final_capital / portfolio.initial_capital - 1.0) * 100
    c3.metric("Net P&L", f"${net_pnl:+,.2f}", delta=f"{net_return_pct:+.2f}%")
    c4.metric("Total Frictions Paid", f"${portfolio.total_costs:,.2f}")
    num_trades = (portfolio.positions.diff().abs() > 0).sum()
    c5.metric("Position Changes", f"{int(num_trades)}")

    # Equity Curve
    st.subheader("📈 Portfolio Equity Curve")
    bench_curve = benchmark.equity_curve if benchmark is not None else None
    fig_equity = plot_equity_curve(
        equity_curve=portfolio.equity_curve,
        benchmark_curve=bench_curve,
        title=f"Equity Growth: {result.strategy_name} vs Buy-and-Hold Benchmark",
        strategy_name=result.strategy_name,
    )
    st.plotly_chart(fig_equity, use_container_width=True)

    # Strategy Signal & Positions Chart
    st.subheader("🎯 Price & Strategy Signal Markers")
    fig_signals = plot_signals_on_price(
        prices=ohlcv["Close"],
        positions=portfolio.positions,
        strategy_name=result.strategy_name,
        title="Close Price with Executed Long Position Windows",
    )
    st.plotly_chart(fig_signals, use_container_width=True)

    # Trade Log & Position History
    st.subheader("📜 Executed Trade & Position Log")
    col_filter, col_export = st.columns([2, 1])

    with col_filter:
        action_filter = st.multiselect(
            "Filter Actions",
            ["ENTRY", "EXIT", "HOLD", "ADJUST"],
            default=["ENTRY", "EXIT"],
        )

    trade_log = portfolio.trade_log
    if not trade_log.empty and "action" in trade_log.columns:
        filtered_log = trade_log[trade_log["action"].isin(action_filter)]
    else:
        filtered_log = trade_log

    st.dataframe(filtered_log, use_container_width=True, height=280)

    # CSV Export
    with col_export:
        st.write("")
        # Create consolidated export CSV
        export_df = pd.DataFrame({
            "Date": portfolio.equity_curve.index,
            "Close": ohlcv["Close"].values,
            "Position": portfolio.positions.values,
            "Gross_Return": portfolio.gross_returns.values,
            "Transaction_Cost": portfolio.transaction_costs.values,
            "Net_Return": portfolio.daily_returns.values,
            "Equity": portfolio.equity_curve.values,
        })
        if benchmark is not None:
            export_df["Benchmark_Equity"] = benchmark.equity_curve.values

        csv_buffer = StringIO()
        export_df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()

        st.download_button(
            label="📥 Download Backtest CSV",
            data=csv_data,
            file_name=f"quantlab_backtest_{result.strategy_name}.csv",
            mime="text/csv",
            use_container_width=True,
        )
