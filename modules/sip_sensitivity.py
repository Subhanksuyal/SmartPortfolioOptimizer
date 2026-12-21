import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from config import TRANSACTION_COST_RATE
from modules.smart_sip import smart_sip_allocate


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

weights = pd.read_csv(
    DATA_DIR / "portfolio_weights.csv",
    index_col="Asset"
)

test_prices = prices.loc[
    prices.index >= pd.Timestamp("2024-01-01")
]

target_weights = weights.loc[
    test_prices.columns, "Equal Weight"
].to_numpy()

INITIAL_INVESTMENT = 100000

sip_dates = test_prices.groupby(
    test_prices.index.to_period("M")
).head(1).index

SIP_AMOUNTS = [500, 1000, 2000, 5000, 10000]


def simulate_sip(strategy, sip_amount):

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0].to_numpy()
    )

    drift_values = []

    total_fees = 0.0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        holdings = units * current_prices

        if date in sip_dates:

            investable_sip = (
                sip_amount /
                (1 + TRANSACTION_COST_RATE)
            )

            if strategy == "Normal SIP":

                allocation = (
                    target_weights * investable_sip
                )

            elif strategy == "Smart SIP":

                allocation = smart_sip_allocate(
                    holdings,
                    target_weights,
                    investable_sip
                )

            else:
                raise ValueError("Invalid strategy")

            fee = (
                allocation.sum() *
                TRANSACTION_COST_RATE
            )

            assert np.all(allocation >= 0)

            assert np.isclose(
                allocation.sum() + fee,
                sip_amount
            )

            holdings += allocation

            units = holdings / current_prices

            total_fees += fee

        portfolio_value = holdings.sum()

        actual_weights = (
            holdings / portfolio_value
        )

        drift = (
            np.abs(
                actual_weights - target_weights
            ).sum() / 2
        )

        drift_values.append(drift)

    total_investment = (
        INITIAL_INVESTMENT +
        sip_amount * len(sip_dates)
    )

    return {
        "Strategy": strategy,
        "Monthly SIP": sip_amount,
        "Total Investment": total_investment,
        "Final Wealth": portfolio_value,
        "Net Profit": portfolio_value - total_investment,
        "Average Drift (%)": np.mean(drift_values) * 100,
        "Transaction Fees": total_fees
    }


# Run sensitivity experiments

results = []

for sip_amount in SIP_AMOUNTS:

    for strategy in ["Normal SIP", "Smart SIP"]:

        result = simulate_sip(
            strategy,
            sip_amount
        )

        results.append(result)

sensitivity_df = pd.DataFrame(results)

print("\n--- SIP Sensitivity Analysis ---")

print(
    sensitivity_df.round(2).to_string(index=False)
)


# Compare allocation drift

drift_comparison = sensitivity_df.pivot(
    index="Monthly SIP",
    columns="Strategy",
    values="Average Drift (%)"
)

drift_comparison["Drift Reduction (%)"] = (
    (
        drift_comparison["Normal SIP"] -
        drift_comparison["Smart SIP"]
    ) / drift_comparison["Normal SIP"]
) * 100

print("\n--- Drift Reduction Analysis ---")

print(drift_comparison.round(2))


# Validate results against previous baseline

baseline = pd.read_csv(
    DATA_DIR / "sip_comparison.csv"
).set_index("Strategy")

current_baseline = sensitivity_df.loc[
    sensitivity_df["Monthly SIP"] == 2000
].set_index("Strategy")

for strategy in ["Normal SIP", "Smart SIP"]:

    for metric in [
        "Final Wealth",
        "Average Drift (%)",
        "Transaction Fees"
    ]:

        assert np.isclose(
            current_baseline.loc[strategy, metric],
            baseline.loc[strategy, metric],
            rtol=0,
            atol=0.01
        )

print("\nBaseline Validation Passed!")


# Visualisation

fig = px.line(
    sensitivity_df,
    x="Monthly SIP",
    y="Average Drift (%)",
    color="Strategy",
    markers=True,
    title="SIP Amount Sensitivity Analysis"
)

fig.update_layout(
    xaxis_title="Monthly SIP Amount (INR)",
    yaxis_title="Average Allocation Drift (%)"
)

fig.show()


# Save results

sensitivity_df.to_csv(
    DATA_DIR / "sip_sensitivity.csv",
    index=False
)

print("\nSensitivity results saved successfully!")