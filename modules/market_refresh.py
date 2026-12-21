import pandas as pd
import numpy as np
import yfinance as yf

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from modules.custom_portfolio import (
    get_available_assets
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SNAPSHOT_FILE = (
    DATA_DIR / "market_snapshot.csv"
)


def refresh_market_data():

    tickers = get_available_assets() + [
        "^NSEI"
    ]

    raw = yf.download(

        tickers=tickers,

        period="3mo",

        interval="1d",

        auto_adjust=False,

        group_by="column",

        progress=False,

        threads=False,

        timeout=20

    )

    if raw is None or raw.empty:

        raise RuntimeError(
            "Market data download failed."
        )

    if isinstance(
        raw.columns, pd.MultiIndex
    ):

        close_level = next(

            (
                level
                for level in range(
                    raw.columns.nlevels
                )
                if "Close" in
                raw.columns.get_level_values(level)
            ),

            None

        )

        if close_level is None:

            raise RuntimeError(
                "Close price field not found."
            )

        close = raw.xs(
            "Close",
            axis=1,
            level=close_level
        )

    else:

        raise RuntimeError(
            "Unexpected market data format."
        )

    close = close.reindex(
        columns=tickers
    ).sort_index()

    close = close.apply(
        pd.to_numeric,
        errors="coerce"
    )

    close = close.replace(
        [np.inf, -np.inf],
        np.nan
    )

    close = close.where(close > 0)

    missing = [

        ticker

        for ticker in tickers

        if close[ticker].dropna().empty

    ]

    if missing:

        raise RuntimeError(
            "Missing market data for: "
            + ", ".join(missing)
        )

    close.index = pd.to_datetime(
        close.index
    )

    if close.index.tz is not None:

        close.index = close.index.tz_localize(
            None
        )

    close.index.name = "Date"

    snapshot = close.reset_index().melt(

        id_vars="Date",

        var_name="Asset",

        value_name="Close"

    ).dropna()

    snapshot["Fetched At IST"] = (
        datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).isoformat(timespec="seconds")
    )

    snapshot = snapshot.sort_values(
        ["Asset", "Date"]
    )

    assert snapshot["Close"].gt(0).all()

    assert not snapshot.duplicated(
        ["Date", "Asset"]
    ).any()

    # Save separately from research datasets

    temp_file = SNAPSHOT_FILE.with_suffix(
        ".tmp"
    )

    snapshot.to_csv(
        temp_file,
        index=False
    )

    temp_file.replace(SNAPSHOT_FILE)

    return snapshot


def render_market_refresh():

    import streamlit as st
    import plotly.express as px

    st.title("Latest Market Snapshot")

    st.caption(
        "Refresh recent daily market prices "
        "without changing historical research datasets."
    )

    if st.button(
        "Refresh Market Data",
        type="primary"
    ):

        try:

            with st.spinner(
                "Fetching latest available prices..."
            ):

                refresh_market_data()

            st.success(
                "Market snapshot updated successfully."
            )

        except Exception as error:

            st.error(str(error))

            st.caption(
                "Previous saved snapshot retained "
                "if available."
            )


    if not SNAPSHOT_FILE.exists():

        st.info(
            "Click Refresh Market Data "
            "to create the first snapshot."
        )

        return


    snapshot = pd.read_csv(
        SNAPSHOT_FILE,
        parse_dates=["Date"]
    )

    st.caption(
        "Fetched at: "
        + snapshot["Fetched At IST"].iloc[-1]
    )

    asset = st.selectbox(
        "Select Market Instrument",
        snapshot["Asset"].unique()
    )

    selected = snapshot.loc[
        snapshot["Asset"] == asset
    ].sort_values("Date")

    latest = selected.iloc[-1]

    c1, c2 = st.columns(2)

    if asset == "^NSEI":

        price_text = (
            f"{latest['Close']:,.2f} pts"
        )

    else:

        price_text = (
            f"₹{latest['Close']:,.2f}"
        )

    c1.metric(
        "Latest Available Daily Price",
        price_text
    )

    c2.metric(
        "Price Observation Date",
        latest["Date"].strftime("%d %b %Y")
    )

    fig = px.line(
        selected,
        x="Date",
        y="Close",
        title=f"{asset} Recent Price History"
    )

    st.plotly_chart(fig)

    latest_prices = (

        snapshot.sort_values("Date")

        .groupby("Asset", as_index=False)

        .tail(1)

        [["Asset", "Date", "Close"]]

    )

    st.subheader("Market Snapshot")

    st.dataframe(
        latest_prices.round(2),
        hide_index=True
    )

    st.download_button(

        "Download Market Snapshot",

        data=snapshot.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="market_snapshot.csv",

        mime="text/csv"

    )

    st.caption(
        "Source: Yahoo Finance via yfinance. "
        "Data may be delayed or incomplete, "
        "including the current daily observation. "
        "This is not a real-time trading feed."
    )


if __name__ == "__main__":

    snapshot = refresh_market_data()

    print("\n--- Market Data Refresh ---")

    print(
        "Total Instruments:",
        snapshot["Asset"].nunique()
    )

    print(
        "Price Observations:",
        len(snapshot)
    )

    print(
        "Latest Available Date:",
        snapshot["Date"].max()
    )

    print("\nMarket Data Validation Passed!")

    print("Market snapshot saved successfully!")