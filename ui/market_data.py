"""Market Data page: CSV upload, sample data selection, data inspection, and validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.loader import load_csv
from src.data.processor import (
    filter_date_range,
    get_available_tickers,
    prepare_ohlcv,
    select_ticker,
)
from src.data.validator import validate_dataframe

logger = logging.getLogger(__name__)

SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def render_market_data_page() -> None:
    """Render the Market Data management view."""
    st.header("📊 Market Data Management")
    st.markdown(
        "Upload your own historical market data or load one of the built-in deterministic datasets. "
        "All data is validated for strict OHLCV consistency and price integrity."
    )

    data_source = st.radio(
        "Select Data Source",
        ["Use Built-in Sample Data", "Upload Custom CSV File"],
        horizontal=True,
    )

    raw_df: pd.DataFrame | None = None

    if data_source == "Use Built-in Sample Data":
        sample_files = list(SAMPLE_DATA_DIR.glob("*.csv"))
        if not sample_files:
            st.error("No sample datasets found in `data/sample/`.")
            return

        file_names = [f.name for f in sample_files]
        selected_file_name = st.selectbox("Choose a sample dataset:", file_names)
        if selected_file_name:
            selected_path = SAMPLE_DATA_DIR / selected_file_name
            try:
                raw_df = load_csv(selected_path)
                st.success(f"Loaded **{selected_file_name}** successfully!")
            except Exception as e:
                st.error(f"Error loading sample file: {e}")
                return

    else:
        uploaded_file = st.file_uploader(
            "Upload OHLCV CSV file (Required columns: Date, Open, High, Low, Close, Volume)",
            type=["csv"],
        )
        if uploaded_file is not None:
            try:
                raw_df = load_csv(uploaded_file)
                st.success(f"Uploaded **{uploaded_file.name}** successfully!")
            except Exception as e:
                st.error(f"Error parsing uploaded file: {e}")
                return
        else:
            if "loaded_data" in st.session_state and st.session_state["loaded_data"] is not None:
                raw_df = st.session_state["loaded_data"]
                st.info("Using previously loaded dataset.")
            else:
                st.info("Please upload a CSV file or switch to 'Use Built-in Sample Data'.")
                return

    if raw_df is None or raw_df.empty:
        return

    # Check for multiple tickers
    active_df = raw_df
    ticker_col = None
    for candidate in ["Ticker", "ticker", "Symbol", "symbol"]:
        if candidate in raw_df.columns:
            ticker_col = candidate
            break

    if ticker_col is not None:
        available_tickers = get_available_tickers(raw_df, ticker_col)
        selected_ticker = st.selectbox("Multiple tickers detected. Select ticker:", available_tickers)
        active_df = select_ticker(raw_df, ticker_col, selected_ticker)
        st.caption(f"Filtered dataset to ticker: **{selected_ticker}** ({len(active_df)} rows)")

    # Data Validation
    st.subheader("🛡️ Data Validation Report")
    val_result = validate_dataframe(active_df)

    if val_result.is_valid:
        st.success("✅ **Dataset passed all validation checks!** No missing values, pricing anomalies, or invalid sequences.")
    else:
        st.error("❌ **Validation Failed! Critical issues detected:**")
        for err in val_result.errors:
            st.error(f"• {err}")

    if val_result.warnings:
        for warn in val_result.warnings:
            st.warning(f"⚠️ {warn}")

    # Use Adjusted Close toggle
    col_opt1, col_opt2 = st.columns(2)
    use_adj_close = False
    with col_opt1:
        if "Adj Close" in active_df.columns:
            use_adj_close = st.checkbox("Use 'Adj Close' as Close price for total-return adjustments", value=False)
        else:
            st.caption("ℹ️ 'Adj Close' column not present; using standard 'Close'.")

    # Date range filtering
    min_date = active_df.index.min().date()
    max_date = active_df.index.max().date()

    with col_opt2:
        date_range = st.date_input(
            "Filter Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = date_range
        active_df = filter_date_range(active_df, str(start_d), str(end_d))

    # Prepare final clean OHLCV
    clean_ohlcv = prepare_ohlcv(active_df, use_adj_close=use_adj_close)

    # Save to session state
    st.session_state["loaded_data"] = raw_df
    st.session_state["active_ohlcv"] = clean_ohlcv
    st.session_state["is_data_valid"] = val_result.is_valid

    # Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Bars", f"{len(clean_ohlcv):,}")
    m2.metric("Start Date", str(clean_ohlcv.index.min().date()))
    m3.metric("End Date", str(clean_ohlcv.index.max().date()))
    latest_close = clean_ohlcv["Close"].iloc[-1]
    first_close = clean_ohlcv["Close"].iloc[0]
    raw_return = (latest_close / first_close - 1) * 100
    m4.metric("Last Close", f"${latest_close:,.2f}", delta=f"{raw_return:+.2f}%")

    # Candlestick / Price Chart
    st.subheader("📈 Historical Price Chart")
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=clean_ohlcv.index,
            open=clean_ohlcv["Open"],
            high=clean_ohlcv["High"],
            low=clean_ohlcv["Low"],
            close=clean_ohlcv["Close"],
            name="OHLC",
        )
    )
    fig.update_layout(
        title="OHLC Price Series",
        yaxis_title="Price ($)",
        xaxis_title="Date",
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Data preview table
    st.subheader("🔍 Data Preview (First & Last Rows)")
    st.dataframe(pd.concat([clean_ohlcv.head(5), clean_ohlcv.tail(5)]), use_container_width=True)
