import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from modules.custom_portfolio_ui import render_custom_portfolio_page
from modules.goal_simulator import render_goal_simulator
from modules.market_refresh import render_market_refresh

from pathlib import Path

from modules.investor_profile import (
    generate_portfolio_plan
)

st.set_page_config(
    page_title="Smart Portfolio Optimizer & Trend Visualizer",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

[data-testid="stSidebar"] {
    background-color: #111D30;
    border-right: 1px solid #26364D;
}

[data-testid="stMetric"] {
    background-color: #152238;
    border: 1px solid #2A3A52;
    padding: 20px;
    border-radius: 12px;
    min-height: 110px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

[data-testid="stMetricValue"] {
    color: #F1F5F9;
    font-weight: 700;
}

[data-testid="stForm"] {
    background-color: #111D30;
    border: 1px solid #2A3A52;
    border-radius: 14px;
    padding: 20px;
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 8px;
    font-weight: 600;
}

h1 {
    font-weight: 750;
    letter-spacing: -0.7px;
}

h2, h3 {
    font-weight: 650;
}

</style>
""", unsafe_allow_html=True)

DATA_DIR = Path(__file__).resolve().parent / "data"


@st.cache_data
def load_data(filename):

    df = pd.read_csv(
        DATA_DIR / filename
    )

    df.attrs["source_file"] = filename

    return df


def time_data(filename):

    df = load_data(filename).copy()

    if "Date" not in df.columns:

        df = df.rename(
            columns={df.columns[0]: "Date"}
        )

    df["Date"] = pd.to_datetime(df["Date"])

    return df.sort_values("Date")

def show_table(df, filename=None):

    import hashlib

    decimals = {
        column: 3
        for column in df.select_dtypes(
            include="number"
        ).columns
    }

    st.dataframe(
        df.round(decimals),
        hide_index=True
    )

    if filename is None:

        filename = df.attrs.get(
            "source_file",
            "portfolio_results.csv"
        )

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    unique_key = hashlib.sha256(
        csv_data
    ).hexdigest()[:12]

    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}_{unique_key}"
    )


def wealth_chart(filename, title):

    df = time_data(filename)

    columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    fig = px.line(
        df,
        x="Date",
        y=columns,
        title=title,
        labels={
            "value": "Portfolio Value (INR)",
            "variable": "Strategy"
        }
    )

    fig.update_layout(
        height=440,
        margin=dict(l=20, r=20, t=50, b=90),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0
        ),
        hovermode="x unified"
    )

    fig.update_traces(line=dict(width=2))

    st.plotly_chart(fig)


# Sidebar

st.sidebar.title("Smart Portfolio")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Market Trends",
        "Latest Market Snapshot",
        "Portfolio Planner",
        "Custom Portfolio Builder",
         "Goal Simulator",
        "Backtesting",
        "Rebalancing & SIP",
        "Machine Learning & SHAP",
        "Risk & Stress Analysis"
    ]
)

if st.sidebar.button("Reload Data"):

    st.cache_data.clear()

    st.session_state.pop("plan", None)

    st.session_state.pop("custom_plan", None)

st.sidebar.divider()

st.sidebar.caption(
    "Academic Portfolio Research Simulator"
)

st.sidebar.caption(
    "Historical results do not guarantee "
    "future performance."
)

st.sidebar.divider()

st.sidebar.caption(
    "B.Sc. Data Science | Final Year Project"
)

st.sidebar.caption(
    "Swami Rama Himalayan University"
)


# Overview

if page == "Overview":

    st.title("Smart Portfolio Optimizer & Trend Visualizer")

    st.caption(
        "Portfolio allocation, market analytics "
        "and explainable machine learning"
    )

    results = load_data(
        "joint_walkforward_results.csv"
    )

    best = results.loc[
        results["Final Wealth"].idxmax()
    ]

    overview_wealth = time_data("joint_walkforward_wealth.csv")
    st.caption(
        f"Historical backtest: "
        f"{overview_wealth['Date'].min():%d %b %Y} to "
        f"{overview_wealth['Date'].max():%d %b %Y}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Initial Capital",
        "₹1,00,000"
    )

    col2.metric(
        "Highest Historical Wealth",
        f"₹{best['Final Wealth']:,.0f}"
    )

    col3.metric(
        "Highest Historical Return",
        f"{results['Total Return (%)'].max():.2f}%"
    )

    col4.metric(
        "Assets Optimised",
        "3"
    )

    st.info(
        f"Highest wealth on the examined dataset: "
        f"{best['Strategy']}. "
        "This is a historical comparison, "
        "not an investment recommendation."
    )

    wealth_chart(
        "joint_walkforward_wealth.csv",
        "Portfolio Performance"
    )

    st.subheader("Strategy Comparison")

    show_table(results)


# Market Trend Visualizer

elif page == "Market Trends":

    st.title("Market Trend Visualizer")

    category = st.selectbox(
        "Market Dataset",
        ["ETFs", "Stocks", "NIFTY 50"]
    )

    files = {
        "ETFs": "portfolio_aligned.csv",
        "Stocks": "stocks_aligned.csv",
        "NIFTY 50": "benchmark_aligned.csv"
    }

    df = time_data(files[category])

    available_assets = df.select_dtypes(
        include="number"
    ).columns.tolist()

    asset = st.selectbox(
        "Select Asset",
        available_assets
    )

    trend = df[["Date", asset]].copy()

    trend["SMA 20"] = (
        trend[asset].rolling(20).mean()
    )

    trend["SMA 60"] = (
        trend[asset].rolling(60).mean()
    )

    col1, col2 = st.columns(2)

    if category == "NIFTY 50":

        col1.metric(
            "Last Recorded Index Level",
            f"{trend[asset].iloc[-1]:,.2f} pts"
        )

    else:

        col1.metric(
            "Last Recorded Price",
            f"₹{trend[asset].iloc[-1]:,.2f}"
        )

    col2.metric(
        "Historical Price Change",
        f"{(trend[asset].iloc[-1] / trend[asset].iloc[0] - 1) * 100:.2f}%"
    )

    fig = px.line(
        trend,
        x="Date",
        y=[asset, "SMA 20", "SMA 60"],
        title=f"{asset} Historical Trend",
        template="plotly_white"
    )

    st.plotly_chart(fig)

    daily_returns = (
        df[asset].pct_change(
            fill_method=None
        ).dropna() * 100
    )

    fig = px.histogram(
        daily_returns,
        nbins=50,
        title="Daily Return Distribution"
    )

    st.plotly_chart(fig)

    if len(available_assets) > 1:

        st.subheader("Asset Return Correlation")

        correlation = (
            df[available_assets]
            .pct_change(fill_method=None)
            .corr()
        )

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1
        )

        st.plotly_chart(fig)


# Interactive Portfolio Planner
elif page == "Latest Market Snapshot":

    render_market_refresh()

elif page == "Portfolio Planner":

    st.title("Portfolio and SIP Simulator")

    st.caption(
        "Enter hypothetical holdings and "
        "compare allocation methods."
    )

    with st.form("portfolio_form"):

        profile = st.selectbox(
            "Experimental Risk Profile",
            [
                "Conservative",
                "Balanced",
                "Aggressive"
            ]
        )

        col1, col2, col3 = st.columns(3)

        equity = col1.number_input(
            "Equity Holdings (₹)",
            min_value=0.0,
            value=45000.0,
            step=1000.0
        )

        gold = col2.number_input(
            "Gold Holdings (₹)",
            min_value=0.0,
            value=35000.0,
            step=1000.0
        )

        bonds = col3.number_input(
            "Bond Holdings (₹)",
            min_value=0.0,
            value=20000.0,
            step=1000.0
        )

        sip = st.number_input(
            "Monthly SIP (₹)",
            min_value=0.0,
            value=2000.0,
            step=500.0
        )

        submitted = st.form_submit_button(
            "Simulate Portfolio",
            type="primary"
        )

    if submitted:

        if equity + gold + bonds + sip <= 0:

            st.session_state.pop("plan", None)

            st.error(
                "Enter positive capital or SIP."
            )

        else:

            try:

                with st.spinner(
                    "Calculating portfolio..."
                ):

                    allocation, summary = (
                        generate_portfolio_plan(
                            [equity, gold, bonds],
                            sip,
                            profile
                        )
                    )

                    st.session_state["plan"] = (
                        allocation,
                        summary
                    )

            except Exception as error:

                st.session_state.pop(
                    "plan", None
                )

                st.error(str(error))


    if "plan" in st.session_state:

        allocation, summary = (
            st.session_state["plan"]
        )

        st.subheader(
            f"{summary['Profile']} Profile Simulation"
        )

        st.caption(
            f"Estimation date: "
            f"{summary['Estimation Date']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Capital",
            f"₹{summary['Total Capital']:,.2f}"
        )

        c2.metric(
            "Smart SIP Drift",
            f"{summary['Smart SIP Drift (%)']:.2f}%"
        )

        c3.metric(
            "Total Joint Fees",
            f"₹{summary['Total Joint Fees']:,.2f}"
        )

        show_table(
            allocation,
            filename="portfolio_simulation_allocation.csv"
        )

        st.subheader("Asset Allocation")

        pie1, pie2 = st.columns(2)

        asset_colors = {
            "NIFTYBEES.NS": "#38BDF8",
            "GOLDBEES.NS": "#FBBF24",
            "GILT5YBEES.NS": "#34D399"
        }

        with pie1:

            fig = px.pie(
                allocation,
                names="Asset",
                values="Target Weight (%)",
                color="Asset",
                color_discrete_map=asset_colors,
                hole=0.65,
                title="Target Asset Allocation"
            )

            fig.update_traces(textinfo="percent")
            st.plotly_chart(fig)

        with pie2:

            fig = px.pie(
                allocation,
                names="Asset",
                values="Joint Weight (%)",
                color="Asset",
                color_discrete_map=asset_colors,
                hole=0.65,
                title="Joint Optimised Allocation"
            )

            fig.update_traces(textinfo="percent")
            st.plotly_chart(fig)

        fig = px.bar(
            allocation,
            x="Asset",
            y=[
                "Target Weight (%)",
                "Smart SIP Weight (%)",
                "Joint Weight (%)"
            ],
            barmode="group",
            title="Portfolio Allocation Comparison"
        )

        st.plotly_chart(fig)

        fig = px.bar(
            allocation,
            x="Asset",
            y=[
                "Normal SIP",
                "Smart SIP"
            ],
            barmode="group",
            title="Monthly SIP Allocation"
        )

        st.plotly_chart(fig)

        st.subheader("Simulation Summary")

        summary_df = pd.DataFrame({
            "Metric": list(summary.keys()),

            "Value": [
                f"{v:,.2f}"
                if isinstance(
                    v, (int, float, np.number)
                )
                else str(v)
                for v in summary.values()
            ]
        })

        show_table(
            summary_df,
            filename="portfolio_simulation_summary.csv"
        )

        st.caption(
            "Risk profiles are experimental presets. "
            "Different profiles can produce identical "
            "allocations when constraints are binding."
        )


# Historical Backtesting
elif page == "Custom Portfolio Builder":

    render_custom_portfolio_page()
elif page == "Goal Simulator":

    render_goal_simulator()
elif page == "Backtesting":

    st.title("Portfolio Backtesting")

    experiment = st.selectbox(
        "Select Experiment",
        [
            "Traditional Portfolio",
            "Robust Covariance",
            "Walk-Forward",
            "Adaptive ML Portfolio",
            "Joint Optimisation"
        ]
    )

    result_files = {

        "Traditional Portfolio":
            "strategy_comparison.csv",

        "Robust Covariance":
            "robust_backtest_results.csv",

        "Walk-Forward":
            "walkforward_results.csv",

        "Adaptive ML Portfolio":
            "adaptive_backtest_results.csv",

        "Joint Optimisation":
            "joint_walkforward_results.csv"

    }

    wealth_files = {

        "Robust Covariance":
            "robust_backtest_wealth.csv",

        "Walk-Forward":
            "walkforward_net_wealth.csv",

        "Adaptive ML Portfolio":
            "adaptive_backtest_wealth.csv",

        "Joint Optimisation":
            "joint_walkforward_wealth.csv"

    }

    results = load_data(
        result_files[experiment]
    )

    if experiment in wealth_files:

        wealth_chart(
            wealth_files[experiment],
            experiment + " Performance"
        )

    show_table(results)

    if "Sharpe Ratio" in results.columns:

        fig = px.bar(
            results,
            x="Strategy",
            y="Sharpe Ratio",
            color=(
                "Rebalancing"
                if "Rebalancing" in results.columns
                else "Strategy"
            ),
            barmode="group",
            title="Risk-Adjusted Performance"
        )

        st.plotly_chart(fig)


# Rebalancing and SIP

elif page == "Rebalancing & SIP":

    st.title("Rebalancing and SIP Analytics")

    tab1, tab2, tab3 = st.tabs([
        "Rebalancing",
        "Historical SIP",
        "Sensitivity Analysis"
    ])

    with tab1:

        wealth_chart(
            "rebalancing_wealth.csv",
            "Rebalancing Performance"
        )

        show_table(
            load_data("rebalancing_results.csv")
        )

    with tab2:

        wealth_chart(
            "sip_wealth.csv",
            "Historical SIP Performance"
        )

        show_table(
            load_data("sip_comparison.csv")
        )

    with tab3:

        analysis = st.selectbox(
            "Sensitivity Type",
            [
                "SIP Amount",
                "Transaction Cost",
                "Drift Limit",
                "Cost Penalty"
            ]
        )

        sensitivity_files = {

            "SIP Amount": "sip_sensitivity.csv",

            "Transaction Cost":
                "cost_sensitivity.csv",

            "Drift Limit":
                "drift_sensitivity.csv",

            "Cost Penalty":
                "penalty_sensitivity.csv"

        }

        show_table(
            load_data(
                sensitivity_files[analysis]
            )
        )


# Machine Learning and Explainability

elif page == "Machine Learning & SHAP":

    st.title("Machine Learning and Explainable AI")

    tab1, tab2, tab3 = st.tabs([
        "Market Regimes",
        "Volatility Prediction",
        "SHAP Analysis"
    ])

    with tab1:

        st.subheader("K-Means Market Regime Detection")

        regimes = load_data(
            "market_regimes.csv"
        )

        distribution = (
            regimes["Regime"].value_counts()
            .rename_axis("Regime")
            .reset_index(name="Observations")
        )

        fig = px.bar(
            distribution,
            x="Regime",
            y="Observations",
            color="Regime",
            title="Market Regime Distribution"
        )

        st.plotly_chart(fig)

        show_table(
            load_data(
                "regime_cluster_summary.csv"
            )
        )

    with tab2:

        st.subheader(
            "Random Forest Volatility Forecasting"
        )

        evaluation = load_data(
            "volatility_model_evaluation.csv"
        )

        show_table(evaluation)

        predictions = time_data(
            "volatility_predictions.csv"
        )

        asset = st.selectbox(
            "Forecast Asset",
            predictions["Asset"].unique()
        )

        selected = predictions.loc[
            predictions["Asset"] == asset
        ]

        fig = px.line(
            selected,
            x="Date",
            y=[
                "Actual Volatility (%)",
                "Predicted Volatility (%)",
                "Baseline Volatility (%)"
            ],
            title=asset + " Volatility Forecast"
        )

        st.plotly_chart(fig)

        st.caption(
            "Predictions have limited observed accuracy. "
            "Compare against the historical baseline."
        )

    with tab3:

        importance = load_data(
            "shap_feature_importance.csv"
        )

        shap_asset = st.selectbox(
            "Explain Asset",
            importance["Asset"].unique()
        )

        selected = importance.loc[
            importance["Asset"] == shap_asset
        ].sort_values(
            "Mean Absolute SHAP"
        )

        fig = px.bar(
            selected,
            x="Mean Absolute SHAP",
            y="Feature",
            orientation="h",
            title="Global SHAP Feature Importance",
            color_discrete_sequence=["#db2777"]
        )

        st.plotly_chart(fig)

        shap_values = time_data(
            "shap_values.csv"
        )

        example = shap_values.loc[
            shap_values["Asset"] == shap_asset
        ].iloc[-1]

        c1, c2 = st.columns(2)

        c1.metric(
            "Base Volatility",
            f"{example['Base Volatility (%)']:.2f}%"
        )

        c2.metric(
            "Explained Prediction",
            f"{example['Predicted Volatility (%)']:.2f}%"
        )

        contributions = pd.DataFrame({

            "Feature": [
                column.removeprefix("SHAP ")
                for column in shap_values.columns
                if column.startswith("SHAP ")
            ],

            "Contribution": [
                example[column]
                for column in shap_values.columns
                if column.startswith("SHAP ")
            ]

        })

        contributions["Direction"] = np.where(
            contributions["Contribution"] >= 0,
            "Positive",
            "Negative"
        )

        fig = px.bar(
            contributions,
            x="Contribution",
            y="Feature",
            orientation="h",
            color="Direction",
            title="Local Prediction Explanation",
            color_discrete_map={
                "Positive": "#db2777",
                "Negative": "#2563eb"
            }
        )

        st.plotly_chart(fig)

        st.caption(
            f"Latest evaluated prediction: "
            f"{example['Date'].date()}. "
            "SHAP explains model output, not causality."
        )


# Risk and Stress Testing

elif page == "Risk & Stress Analysis":

    st.title("Risk and Stress Analytics")

    tab1, tab2, tab3 = st.tabs([
        "Risk Metrics",
        "Historical Stress",
        "Hypothetical Stress"
    ])

    with tab1:

        risks = load_data(
            "advanced_risk_results.csv"
        )

        show_table(risks)

        fig = px.bar(
            risks,
            x="Strategy",
            y=[
                "VaR 95 (%)",
                "CVaR 95 (%)"
            ],
            barmode="group",
            title="Historical Downside Risk"
        )

        st.plotly_chart(fig)

    with tab2:

        historical = load_data(
            "historical_stress_results.csv"
        )

        scenario = st.selectbox(
            "Historical Stress Period",
            historical["Scenario"].unique()
        )

        selected = historical.loc[
            historical["Scenario"] == scenario
        ]

        show_table(selected)

        fig = px.bar(
            selected,
            x="Strategy",
            y="Stress Return (%)",
            color="Strategy",
            title=scenario
        )

        st.plotly_chart(fig)

    with tab3:

        stress = load_data(
            "hypothetical_stress_results.csv"
        )

        heatmap = stress.pivot(
            index="Strategy",
            columns="Scenario",
            values="Stress Return (%)"
        )

        fig = px.imshow(
            heatmap,
            text_auto=".2f",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="Hypothetical Stress Testing"
        )

        st.plotly_chart(fig)

        st.caption(
            "Simulated shocks applied to target "
            "allocations, not actual holdings."
        )

        show_table(stress)