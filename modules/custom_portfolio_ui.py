import streamlit as st
import plotly.express as px

from modules.custom_portfolio import (
    get_available_assets,
    optimize_custom_portfolio,
    STRATEGIES
)


def render_custom_portfolio_page():

    st.title("Custom Portfolio Builder")

    st.caption(
        "Build and compare experimental portfolios "
        "using selected stocks and ETFs."
    )

    available_assets = get_available_assets()

    st.metric(
        "Available Investable Assets",
        len(available_assets)
    )

    with st.form("custom_portfolio_form"):

        selected_assets = st.multiselect(
            "Select Stocks and ETFs",
            options=available_assets,
            default=[
                asset
                for asset in [
                    "NIFTYBEES.NS",
                    "GOLDBEES.NS",
                    "GILT5YBEES.NS"
                ]
                if asset in available_assets
            ]
        )

        c1, c2 = st.columns(2)

        investment = c1.number_input(
            "Hypothetical Investment Amount (₹)",
            min_value=1000.0,
            value=100000.0,
            step=1000.0
        )

        strategy = c2.selectbox(
            "Portfolio Strategy",
            STRATEGIES
        )

        c3, c4 = st.columns(2)

        lookback = c3.selectbox(
            "Historical Return Observations",
            [126, 252, 504],
            index=1
        )

        max_weight = c4.slider(
            "Maximum Asset Weight (%)",
            min_value=10,
            max_value=100,
            value=70,
            step=5
        )

        submitted = st.form_submit_button(
            "Optimise Portfolio",
            type="primary"
        )


    if submitted:

        st.session_state.pop(
            "custom_plan", None
        )

        try:

            with st.spinner(
                "Optimising selected assets..."
            ):

                allocation, summary = (
                    optimize_custom_portfolio(
                        selected_assets,
                        investment_amount=investment,
                        strategy=strategy,
                        lookback=lookback,
                        max_weight=max_weight / 100
                    )
                )

                st.session_state["custom_plan"] = (
                    allocation,
                    summary
                )

        except Exception as error:

            st.error(str(error))


    if "custom_plan" in st.session_state:

        allocation, summary = (
            st.session_state["custom_plan"]
        )

        st.subheader(
            summary["Strategy"] + " Portfolio"
        )

        st.caption(
            f"Estimation date: "
            f"{summary['Estimation Date']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Estimated Annual Return",
            f"{summary['Expected Annual Return (%)']:.2f}%"
        )

        c2.metric(
            "Estimated Annual Volatility",
            f"{summary['Estimated Annual Volatility (%)']:.2f}%"
        )

        c3.metric(
            "Estimated Sharpe Ratio",
            f"{summary['Estimated Sharpe Ratio']:.3f}"
        )

        st.subheader("Portfolio Allocation")

        chart1, chart2 = st.columns(2)

        with chart1:

            fig = px.pie(
                allocation,
                names="Asset",
                values="Weight (%)",
                hole=0.60,
                title="Optimised Asset Weights"
            )

            fig.update_traces(
                textinfo="percent"
            )

            st.plotly_chart(fig)

        with chart2:

            fig = px.bar(
                allocation,
                x="Asset",
                y="Allocated Amount (INR)",
                color="Asset",
                title="Capital Allocation"
            )

            st.plotly_chart(fig)


        st.dataframe(
            allocation.round(3),
            hide_index=True
        )

        st.subheader("Risk Contribution")

        fig = px.bar(
            allocation,
            x="Asset",
            y="Risk Contribution (%)",
            color="Asset",
            title="Individual Asset Risk Contributions"
        )

        st.plotly_chart(fig)


        st.download_button(
            label="Download Portfolio Allocation",
            data=allocation.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="custom_portfolio_results.csv",
            mime="text/csv"
        )

        st.caption(
            "Return and risk estimates are based on "
            "historical observations. Actual future "
            "performance may differ. This is an "
            "academic simulation, not a validated "
            "investment suitability assessment."
        )