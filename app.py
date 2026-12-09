"""QuantLab — Quantitative Trading Backtesting Application.

Main Streamlit application entry point. Coordinates navigation, session
state initialization, and view rendering.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from config.settings import load_config
from src.data.loader import load_csv
from src.data.processor import prepare_ohlcv
from src.engine.costs import TransactionCosts
from src.strategies.moving_average import MovingAverageCrossover
from src.utils.logging import setup_logging
from ui.analytics_page import render_analytics_page
from ui.backtest_page import render_backtest_page
from ui.dashboard import render_dashboard_page
from ui.market_data import render_market_data_page
from ui.strategy_config import render_strategy_config_page

# Configure logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)

# Application constants
SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "data" / "sample"


def init_session_state() -> None:
    """Initialize default session state on application startup."""
    cfg = load_config()

    if "initial_capital" not in st.session_state:
        st.session_state["initial_capital"] = cfg.backtest.initial_capital
    if "commission_bps" not in st.session_state:
        st.session_state["commission_bps"] = cfg.backtest.commission_bps
    if "slippage_bps" not in st.session_state:
        st.session_state["slippage_bps"] = cfg.backtest.slippage_bps

    if "active_costs" not in st.session_state:
        st.session_state["active_costs"] = TransactionCosts(
            commission_bps=cfg.backtest.commission_bps,
            slippage_bps=cfg.backtest.slippage_bps,
        )

    if "active_strategy" not in st.session_state:
        st.session_state["active_strategy"] = MovingAverageCrossover(
            short_window=cfg.moving_average.short_window,
            long_window=cfg.moving_average.long_window,
        )
        st.session_state["strategy_type"] = "Moving Average Crossover"

    # Auto-load default SPY sample dataset if no data loaded yet
    if "active_ohlcv" not in st.session_state:
        spy_sample = SAMPLE_DATA_DIR / "SPY_daily.csv"
        if spy_sample.exists():
            try:
                raw_df = load_csv(spy_sample)
                st.session_state["loaded_data"] = raw_df
                st.session_state["active_ohlcv"] = prepare_ohlcv(raw_df)
                st.session_state["is_data_valid"] = True
                logger.info("Auto-loaded default SPY sample data on startup.")
            except Exception as e:
                logger.warning("Could not auto-load default sample data: %s", e)


def main() -> None:
    """Main application routine."""
    st.set_page_config(
        page_title="QuantLab — Quantitative Backtesting",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    # Sidebar Header & Navigation
    st.sidebar.title("📈 QuantLab")
    st.sidebar.caption("Institutional Quantitative Research")

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Overview",
            "📊 Market Data",
            "⚙️ Strategies",
            "⚡ Backtest",
            "📈 Analytics",
        ],
        index=0,
    )

    st.sidebar.divider()

    # Sidebar Status Summary
    st.sidebar.subheader("Active Configuration")
    if "active_ohlcv" in st.session_state and st.session_state["active_ohlcv"] is not None:
        df = st.session_state["active_ohlcv"]
        st.sidebar.write(f"• **Bars:** `{len(df):,}`")
        st.sidebar.write(f"• **Range:** `{df.index.min().date()}` → `{df.index.max().date()}`")
    else:
        st.sidebar.write("• **Data:** `None`")

    strat = st.session_state.get("active_strategy")
    if strat:
        st.sidebar.write(f"• **Strategy:** `{strat.name}`")

    costs = st.session_state.get("active_costs")
    if costs:
        st.sidebar.write(f"• **Friction:** `{costs.total_cost_rate * 10000:.1f} bps`")

    capital = st.session_state.get("initial_capital", 100000.0)
    st.sidebar.write(f"• **Capital:** `${capital:,.0f}`")

    st.sidebar.divider()
    st.sidebar.markdown(
        """
        <small style="color: gray;">
        <b>QuantLab v1.0.0</b><br/>
        Vectorized Simulation Engine<br/>
        Zero Look-Ahead Bias Enforced
        </small>
        """,
        unsafe_allow_html=True,
    )

    # Route to page
    if page == "🏠 Overview":
        render_dashboard_page()
    elif page == "📊 Market Data":
        render_market_data_page()
    elif page == "⚙️ Strategies":
        render_strategy_config_page()
    elif page == "⚡ Backtest":
        render_backtest_page()
    elif page == "📈 Analytics":
        render_analytics_page()


if __name__ == "__main__":
    main()
