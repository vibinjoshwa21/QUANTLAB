"""Strategy Configuration page: select and configure strategies, capital, and transaction costs."""

from __future__ import annotations

import streamlit as st

from src.engine.costs import TransactionCosts
from src.strategies.base import Strategy
from src.strategies.mean_reversion import MeanReversion
from src.strategies.moving_average import MovingAverageCrossover


def render_strategy_config_page() -> None:
    """Render the strategy and execution parameters configuration page."""
    st.header("⚙️ Trading Strategy & Cost Configuration")
    st.markdown(
        "Configure your quantitative trading strategy parameters, starting capital, and realistic "
        "execution frictions (brokerage commissions and market-impact slippage)."
    )

    col_strat, col_costs = st.columns([1.2, 1.0])

    with col_strat:
        st.subheader("1. Strategy Selection")
        strategy_type = st.selectbox(
            "Select Quantitative Model",
            ["Moving Average Crossover", "Mean Reversion (Rolling Z-Score)"],
            index=0 if st.session_state.get("strategy_type", "") != "Mean Reversion (Rolling Z-Score)" else 1,
        )

        selected_strategy: Strategy

        if strategy_type == "Moving Average Crossover":
            st.markdown(
                """
                **Strategy Rules:**
                - **Long Entry (1):** Generated when the short-term rolling simple moving average is strictly above the long-term simple moving average.
                - **Exit (0):** Generated when the short-term MA crosses at or below the long-term MA.
                - **Execution Timing:** Signals from day *t* close are executed for the holding period *t+1* to prevent look-ahead bias.
                """
            )
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                short_window = st.number_input(
                    "Short MA Window (days)",
                    min_value=2,
                    max_value=200,
                    value=int(st.session_state.get("ma_short", 20)),
                    step=1,
                    help="Lookback period for the fast moving average.",
                )
            with col_p2:
                long_window = st.number_input(
                    "Long MA Window (days)",
                    min_value=3,
                    max_value=500,
                    value=int(st.session_state.get("ma_long", 50)),
                    step=1,
                    help="Lookback period for the slow moving average. Must be > Short MA Window.",
                )

            if short_window >= long_window:
                st.error("Short MA Window must be strictly less than Long MA Window.")
                return

            selected_strategy = MovingAverageCrossover(
                short_window=int(short_window),
                long_window=int(long_window),
            )
            st.session_state["ma_short"] = short_window
            st.session_state["ma_long"] = long_window

        else:
            st.markdown(
                """
                **Strategy Rules:**
                - **Rolling Z-Score:** $Z_t = \\frac{P_t - \\mu_t}{\\sigma_t}$ computed over the rolling lookback window.
                - **Long Entry (1):** Triggered when $Z_t < \\text{Entry Threshold}$ (price is statistically oversold).
                - **Exit (0):** Triggered when $Z_t \\ge \\text{Exit Threshold}$ (price reverts towards rolling equilibrium).
                - **Stateful Holding:** Position is maintained until the exit threshold is reached (no repeated entries).
                """
            )
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                lookback = st.number_input(
                    "Lookback Period (days)",
                    min_value=3,
                    max_value=200,
                    value=int(st.session_state.get("mr_lookback", 20)),
                    step=1,
                    help="Lookback window for rolling mean and standard deviation.",
                )
            with col_p2:
                entry_threshold = st.number_input(
                    "Entry Z-Score (Oversold)",
                    min_value=-5.0,
                    max_value=0.0,
                    value=float(st.session_state.get("mr_entry", -2.0)),
                    step=0.1,
                    help="Z-score threshold below which long positions are opened.",
                )
            with col_p3:
                exit_threshold = st.number_input(
                    "Exit Z-Score (Mean)",
                    min_value=-2.0,
                    max_value=5.0,
                    value=float(st.session_state.get("mr_exit", 0.0)),
                    step=0.1,
                    help="Z-score threshold at or above which positions are closed.",
                )

            if entry_threshold >= exit_threshold:
                st.error("Entry Z-Score threshold must be strictly less than Exit Z-Score threshold.")
                return

            selected_strategy = MeanReversion(
                lookback_period=int(lookback),
                entry_threshold=float(entry_threshold),
                exit_threshold=float(exit_threshold),
            )
            st.session_state["mr_lookback"] = lookback
            st.session_state["mr_entry"] = entry_threshold
            st.session_state["mr_exit"] = exit_threshold

        st.session_state["strategy_type"] = strategy_type
        st.session_state["active_strategy"] = selected_strategy

    with col_costs:
        st.subheader("2. Portfolio & Transaction Frictions")
        initial_capital = st.number_input(
            "Initial Capital ($)",
            min_value=1_000.0,
            max_value=100_000_000.0,
            value=float(st.session_state.get("initial_capital", 100_000.0)),
            step=5_000.0,
            format="%.2f",
        )

        commission_bps = st.number_input(
            "Brokerage Commission (basis points)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.get("commission_bps", 10.0)),
            step=1.0,
            help="1 basis point = 0.01% = 0.0001 decimal. Applied per trade turnover.",
        )

        slippage_bps = st.number_input(
            "Execution Slippage (basis points)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.get("slippage_bps", 5.0)),
            step=1.0,
            help="Estimated market impact / spread crossing cost per trade turnover.",
        )

        total_cost_pct = (commission_bps + slippage_bps) / 100.0
        st.info(
            f"**Total One-Way Friction:** **{total_cost_pct:.4f}%** "
            f"({commission_bps + slippage_bps:.1f} bps) per position turnover.\n\n"
            f"• A round-trip trade (buy then sell) incurs **{total_cost_pct * 2:.4f}%** total friction."
        )

        costs = TransactionCosts(
            commission_bps=float(commission_bps),
            slippage_bps=float(slippage_bps),
        )

        st.session_state["initial_capital"] = initial_capital
        st.session_state["commission_bps"] = commission_bps
        st.session_state["slippage_bps"] = slippage_bps
        st.session_state["active_costs"] = costs

    st.success("✅ Strategy and execution configuration saved! Proceed to the **Backtest** page to run the simulation.")
