import numpy as np
import pandas as pd


def simulate_goal(
    initial_amount,
    monthly_sip,
    years,
    annual_return,
    target_amount
):

    if initial_amount < 0 or monthly_sip < 0:

        raise ValueError(
            "Investment amounts cannot be negative."
        )

    if years < 1 or years > 40:

        raise ValueError(
            "Duration must be between 1 and 40 years."
        )

    if target_amount <= 0:

        raise ValueError(
            "Target amount must be positive."
        )

    if not -100 < annual_return <= 50:

        raise ValueError(
            "Invalid annual return assumption."
        )

    months = int(years * 12)

    monthly_rate = (
        (1 + annual_return / 100) ** (1 / 12)
        - 1
    )

    wealth = float(initial_amount)

    invested = float(initial_amount)

    records = [{
        "Month": 0,
        "Years": 0,
        "Projected Wealth": wealth,
        "Total Invested": invested
    }]

    for month in range(1, months + 1):

        wealth = (
            wealth * (1 + monthly_rate)
            + monthly_sip
        )

        invested += monthly_sip

        records.append({

            "Month": month,

            "Years": month / 12,

            "Projected Wealth": wealth,

            "Total Invested": invested

        })

    growth = (
        (1 + monthly_rate) ** months
    )

    if abs(monthly_rate) < 1e-12:

        annuity_factor = months

    else:

        annuity_factor = (
            (growth - 1) / monthly_rate
        )

    required_sip = max(

        0,

        (
            target_amount
            - initial_amount * growth
        ) / annuity_factor

    )

    projection = pd.DataFrame(records)

    summary = {

        "Assumed Annual Return (%)":
            annual_return,

        "Total Investment":
            invested,

        "Projected Final Wealth":
            wealth,

        "Projected Gain or Loss":
            wealth - invested,

        "Target Amount":
            target_amount,

        "Goal Progress (%)":
            wealth / target_amount * 100,

        "Goal Difference":
            wealth - target_amount,

        "Monthly Contribution for Target":
            required_sip

    }

    return projection, summary


def render_goal_simulator():

    import streamlit as st
    import plotly.express as px

    st.title("Investment Goal Simulator")

    st.caption(
        "Explore hypothetical SIP growth under "
        "different return assumptions."
    )

    with st.form("goal_simulator_form"):

        c1, c2 = st.columns(2)

        initial = c1.number_input(
            "Initial Investment (₹)",
            min_value=0.0,
            value=100000.0,
            step=10000.0
        )

        sip = c2.number_input(
            "Monthly SIP (₹)",
            min_value=0.0,
            value=2000.0,
            step=500.0
        )

        c3, c4 = st.columns(2)

        target = c3.number_input(
            "Target Amount (₹)",
            min_value=1000.0,
            value=1000000.0,
            step=50000.0
        )

        years = c4.slider(
            "Investment Duration (Years)",
            min_value=1,
            max_value=40,
            value=10
        )

        st.subheader("Hypothetical Return Scenarios")

        a, b, c = st.columns(3)

        lower = a.number_input(
            "Lower Return (%)",
            min_value=-30.0,
            max_value=50.0,
            value=4.0
        )

        central = b.number_input(
            "Central Return (%)",
            min_value=-30.0,
            max_value=50.0,
            value=8.0
        )

        higher = c.number_input(
            "Higher Return (%)",
            min_value=-30.0,
            max_value=50.0,
            value=12.0
        )

        submitted = st.form_submit_button(
            "Simulate Goal",
            type="primary"
        )


    if submitted:

        st.session_state.pop(
            "goal_results",
            None
        )

        if not lower <= central <= higher:

            st.error(
                "Return assumptions must be "
                "in ascending order."
            )

        else:

            projections = []

            summaries = []

            scenarios = {

                "Lower": lower,

                "Central": central,

                "Higher": higher

            }

            for scenario, rate in scenarios.items():

                projection, summary = simulate_goal(
                    initial,
                    sip,
                    years,
                    rate,
                    target
                )

                projection["Scenario"] = scenario

                summary["Scenario"] = scenario

                projections.append(projection)

                summaries.append(summary)

            st.session_state["goal_results"] = (

                pd.concat(
                    projections,
                    ignore_index=True
                ),

                pd.DataFrame(summaries)

            )


    if "goal_results" in st.session_state:

        projection, summary = (
            st.session_state["goal_results"]
        )

        central_result = summary.loc[
            summary["Scenario"] == "Central"
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Contributions",
            f"₹{central_result['Total Investment']:,.0f}"
        )

        c2.metric(
            "Central Projected Wealth",
            f"₹{central_result['Projected Final Wealth']:,.0f}"
        )

        c3.metric(
            "Projected Goal Progress",
            f"{central_result['Goal Progress (%)']:.2f}%"
        )

        fig = px.line(
            projection,
            x="Years",
            y="Projected Wealth",
            color="Scenario",
            title="Hypothetical Portfolio Growth",
            color_discrete_map={
                "Lower": "#FBBF24",
                "Central": "#38BDF8",
                "Higher": "#34D399"
            }
        )

        central_projection = projection.loc[
            projection["Scenario"] == "Central"
        ]

        fig.add_scatter(
            x=central_projection["Years"],
            y=central_projection["Total Invested"],
            name="Total Contributions",
            mode="lines",
            line=dict(
                color="#94A3B8",
                dash="dash"
            )
        )

        fig.add_hline(
            y=central_result["Target Amount"],
            line_dash="dot",
            annotation_text="Target Amount"
        )

        st.plotly_chart(fig)

        st.subheader("Scenario Comparison")

        st.dataframe(
            summary.round(2),
            hide_index=True
        )

        st.download_button(
            label="Download Goal Simulation",
            data=projection.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="goal_simulation.csv",
            mime="text/csv"
        )

        st.caption(
            "Assumed constant returns are hypothetical, "
            "not forecasts. Calculations assume monthly "
            "compounding and end-of-month contributions. "
            "Taxes, fees, inflation and market volatility "
            "are not included."
        )


if __name__ == "__main__":

    projection, summary = simulate_goal(
        100000,
        2000,
        10,
        0,
        1000000
    )

    assert np.isclose(
        summary["Projected Final Wealth"],
        340000
    )

    assert np.isclose(
        summary["Monthly Contribution for Target"],
        7500
    )

    print("Zero Return Validation Passed!")


    _, summary = simulate_goal(
        100000,
        0,
        1,
        12,
        200000
    )

    assert np.isclose(
        summary["Projected Final Wealth"],
        112000
    )

    print("Compound Growth Validation Passed!")


    for rate in [4, 8, 12]:

        _, summary = simulate_goal(
            100000,
            2000,
            10,
            rate,
            1000000
        )

        print(f"\n--- {rate}% Return Scenario ---")

        for key, value in summary.items():

            print(f"{key}: {value:,.2f}")


    print("\nGoal Simulator Validation Passed!")