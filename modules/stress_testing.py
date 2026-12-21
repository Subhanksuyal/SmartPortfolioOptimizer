import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INITIAL_INVESTMENT = 100000

assets = [
    "NIFTYBEES.NS",
    "GOLDBEES.NS",
    "GILT5YBEES.NS"
]

weights = pd.read_csv(
    DATA_DIR / "adaptive_portfolio_weights.csv",
    parse_dates=["Execution Date", "Decision Date"]
)

wealth = pd.read_csv(
    DATA_DIR / "adaptive_backtest_wealth.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

benchmark_prices = benchmark["^NSEI"].reindex(
    wealth.index
)

assert benchmark_prices.notna().all()

benchmark_name = "NIFTY 50 (Price Index)"

wealth[benchmark_name] = (
    benchmark_prices
    / benchmark_prices.iloc[0]
    * INITIAL_INVESTMENT
)


# Historical Stress Testing

historical_scenarios = []

for window in [20, 60]:

    rolling_return = (
        wealth[benchmark_name]
        / wealth[benchmark_name].shift(window)
        - 1
    )

    end_date = rolling_return.idxmin()

    end_position = wealth.index.get_loc(end_date)

    start_date = wealth.index[
        end_position - window
    ]

    historical_scenarios.append({
        "Scenario":
            f"Worst Benchmark {window} Observations",

        "Start Date": start_date,

        "End Date": end_date
    })


benchmark_drawdown = (
    wealth[benchmark_name]
    / wealth[benchmark_name].cummax()
    - 1
)

trough_date = benchmark_drawdown.idxmin()

peak_date = wealth.loc[
    :trough_date,
    benchmark_name
].idxmax()

historical_scenarios.append({

    "Scenario": "Benchmark Maximum Drawdown",

    "Start Date": peak_date,

    "End Date": trough_date

})


historical_results = []

for scenario in historical_scenarios:

    start = scenario["Start Date"]

    end = scenario["End Date"]

    period_wealth = wealth.loc[start:end]

    for strategy in wealth.columns:

        portfolio_return = (
            period_wealth[strategy].iloc[-1]
            / period_wealth[strategy].iloc[0]
            - 1
        )

        drawdown = (
            period_wealth[strategy]
            / period_wealth[strategy].cummax()
            - 1
        )

        historical_results.append({

            "Scenario": scenario["Scenario"],

            "Start Date": start,

            "End Date": end,

            "Strategy": strategy,

            "Stress Return (%)":
                portfolio_return * 100,

            "Maximum Drawdown (%)":
                -drawdown.min() * 100

        })


historical_df = pd.DataFrame(
    historical_results
)

print("\n--- Historical Stress Testing ---")

print(
    historical_df.round({
        "Stress Return (%)": 3,
        "Maximum Drawdown (%)": 3
    }).to_string(index=False)
)


# Hypothetical Stress Testing

scenarios = {

    "Equity Crash": [
        -0.20, 0.05, 0.02
    ],

    "Gold Crash": [
        0.00, -0.20, 0.00
    ],

    "Bond Market Shock": [
        -0.05, 0.02, -0.08
    ],

    "Broad Market Selloff": [
        -0.20, -0.15, -0.05
    ],

    "Severe Equity Crisis": [
        -0.35, 0.10, 0.03
    ],

    "Market Recovery": [
        0.20, -0.05, 0.01
    ]

}


latest_date = weights[
    "Execution Date"
].max()

latest_weights = weights.loc[
    weights["Execution Date"] == latest_date
].copy()

hypothetical_results = []

for _, row in latest_weights.iterrows():

    strategy = row["Strategy"]

    w = row[assets].to_numpy(dtype=float)

    assert np.all(w >= 0)

    assert np.isclose(w.sum(), 1)

    for scenario, shocks in scenarios.items():

        shocks = np.asarray(
            shocks,
            dtype=float
        )

        contributions = w * shocks

        stress_return = contributions.sum()

        stressed_wealth = (
            INITIAL_INVESTMENT
            * (1 + stress_return)
        )

        pnl = (
            stressed_wealth
            - INITIAL_INVESTMENT
        )

        assert stress_return >= shocks.min() - 1e-10

        assert stress_return <= shocks.max() + 1e-10

        hypothetical_results.append({

            "Allocation Date": latest_date,

            "Scenario": scenario,

            "Strategy": strategy,

            "Stress Return (%)":
                stress_return * 100,

            "Stressed Wealth":
                stressed_wealth,

            "Profit or Loss":
                pnl,

            "Equity Contribution":
                contributions[0] * 100,

            "Gold Contribution":
                contributions[1] * 100,

            "Bond Contribution":
                contributions[2] * 100

        })


hypothetical_df = pd.DataFrame(
    hypothetical_results
)

print("\n--- Hypothetical Stress Testing ---")

print("Allocation Date:", latest_date)

print(
    hypothetical_df[
        [
            "Scenario",
            "Strategy",
            "Stress Return (%)",
            "Stressed Wealth",
            "Profit or Loss"
        ]
    ].round(2).to_string(index=False)
)


worst_cases = hypothetical_df.loc[
    hypothetical_df.groupby(
        "Strategy"
    )["Stress Return (%)"].idxmin()
]

print("\n--- Worst Hypothetical Scenario ---")

print(
    worst_cases[
        [
            "Strategy",
            "Scenario",
            "Stress Return (%)",
            "Stressed Wealth"
        ]
    ].round(2).to_string(index=False)
)


assert len(hypothetical_df) == (
    len(latest_weights) * len(scenarios)
)

assert len(historical_df) == (
    len(historical_scenarios)
    * len(wealth.columns)
)

historical_df.to_csv(
    DATA_DIR / "historical_stress_results.csv",
    index=False
)

hypothetical_df.to_csv(
    DATA_DIR / "hypothetical_stress_results.csv",
    index=False
)

print("\nStress Testing Validation Passed!")

print("Stress testing results saved successfully!")


fig = px.bar(
    hypothetical_df,
    x="Scenario",
    y="Stress Return (%)",
    color="Strategy",
    barmode="group",
    title="Hypothetical Portfolio Stress Testing"
)

fig.show()


selected = historical_df.loc[
    historical_df["Strategy"].str.contains(
        "Cost-Aware",
        regex=False
    )
    | (
        historical_df["Strategy"]
        == benchmark_name
    )
]

fig = px.bar(
    selected,
    x="Scenario",
    y="Stress Return (%)",
    color="Strategy",
    barmode="group",
    title="Historical Market Stress Performance"
)

fig.show()


heatmap_data = hypothetical_df.pivot(
    index="Strategy",
    columns="Scenario",
    values="Stress Return (%)"
)

fig = px.imshow(
    heatmap_data,
    text_auto=".2f",
    color_continuous_scale="RdYlGn",
    color_continuous_midpoint=0,
    title="Portfolio Stress Testing Heatmap"
)

fig.show()