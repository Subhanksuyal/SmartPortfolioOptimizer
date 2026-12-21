import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

from config import (
    DRIFT_LIMIT,
    COST_PENALTY,
    TRANSACTION_COST_RATE
)

from modules.transaction_costs import (
    rebalance_after_cost,
    optimize_rebalancing_intensity
)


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

rebalance_dates = set(
    test_prices.groupby(
        test_prices.index.to_period("M")
    ).head(1).index[1:]
)

COST_RATES = sorted(set([
    0.0,
    0.0005,
    0.001,
    0.0025,
    0.005,
    TRANSACTION_COST_RATE
]))

STRATEGIES = [
    "Buy-and-Hold",
    "Full Monthly Rebalancing",
    "Threshold Rebalancing",
    "Cost-Aware Rebalancing"
]


# Rebalancing simulation

def simulate_rebalancing(
    strategy,
    cost_rate,
    drift_limit=DRIFT_LIMIT,
    penalty=COST_PENALTY
):

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0].to_numpy()
    )

    drift_values = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        holdings = units * current_prices

        portfolio_value = holdings.sum()

        current_weights = (
            holdings / portfolio_value
        )

        drift = (
            np.abs(
                current_weights - target_weights
            ).sum() / 2
        )

        if date in rebalance_dates:

            final = holdings.copy()

            buy = 0.0
            sell = 0.0
            fee = 0.0

            if strategy == "Full Monthly Rebalancing":

                final, buy, sell, fee = (
                    rebalance_after_cost(
                        holdings,
                        target_weights,
                        cost_rate
                    )
                )

            elif strategy == "Threshold Rebalancing":

                if drift > drift_limit:

                    adjusted_target = (
                        target_weights
                        + (current_weights - target_weights)
                        * (drift_limit / drift)
                    )

                    final, buy, sell, fee = (
                        rebalance_after_cost(
                            holdings,
                            adjusted_target,
                            cost_rate
                        )
                    )

            elif strategy == "Cost-Aware Rebalancing":

                final, buy, sell, fee, alpha = (
                    optimize_rebalancing_intensity(
                        holdings,
                        target_weights,
                        cost_rate,
                        penalty
                    )
                )

            elif strategy != "Buy-and-Hold":

                raise ValueError("Invalid strategy")

            assert np.isclose(
                final.sum() + fee,
                portfolio_value,
                rtol=0,
                atol=1e-6
            )

            if buy + sell > 1e-6:

                trade_events += 1

            total_fees += fee

            total_traded += buy + sell

            holdings = final

            units = holdings / current_prices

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

    return {

        "Strategy": strategy,

        "Cost Rate (%)": cost_rate * 100,

        "Final Wealth": portfolio_value,

        "Total Return (%)": (
            portfolio_value / INITIAL_INVESTMENT - 1
        ) * 100,

        "Average Drift (%)": (
            np.mean(drift_values) * 100
        ),

        "Transaction Fees": total_fees,

        "Total Traded Value": total_traded,

        "Trade Events": trade_events
    }


# Run transaction cost experiments

results = []

for cost_rate in COST_RATES:

    for strategy in STRATEGIES:

        result = simulate_rebalancing(
            strategy,
            cost_rate
        )

        results.append(result)

sensitivity_df = pd.DataFrame(results)

print("\n--- Transaction Cost Sensitivity Analysis ---")

print(
    sensitivity_df.round(2).to_string(index=False)
)


# Baseline validation

baseline = pd.read_csv(
    DATA_DIR / "rebalancing_results.csv"
).set_index("Strategy")

current_baseline = sensitivity_df.loc[
    np.isclose(
        sensitivity_df["Cost Rate (%)"],
        TRANSACTION_COST_RATE * 100
    )
].set_index("Strategy")

for strategy in STRATEGIES:

    for metric in [
        "Final Wealth",
        "Average Drift (%)",
        "Transaction Fees",
        "Trade Events"
    ]:

        assert np.isclose(
            current_baseline.loc[strategy, metric],
            baseline.loc[strategy, metric],
            rtol=0,
            atol=0.01
        )

print("\nBaseline Validation Passed!")


# Zero-cost validation

zero_cost = sensitivity_df.loc[
    sensitivity_df["Cost Rate (%)"] == 0
].set_index("Strategy")

assert np.allclose(
    zero_cost["Transaction Fees"],
    0
)

assert np.isclose(
    zero_cost.loc[
        "Full Monthly Rebalancing",
        "Final Wealth"
    ],
    zero_cost.loc[
        "Cost-Aware Rebalancing",
        "Final Wealth"
    ],
    atol=0.01,
    rtol=0
)

print("Zero-Cost Validation Passed!")


# Final wealth sensitivity graph

fig = px.line(
    sensitivity_df,
    x="Cost Rate (%)",
    y="Final Wealth",
    color="Strategy",
    markers=True,
    title="Transaction Cost Impact on Final Wealth"
)

fig.show()


# Allocation drift sensitivity graph

drift_fig = px.line(
    sensitivity_df,
    x="Cost Rate (%)",
    y="Average Drift (%)",
    color="Strategy",
    markers=True,
    title="Transaction Cost Impact on Allocation Drift"
)

drift_fig.show()


# Transaction fee sensitivity graph

fee_fig = px.line(
    sensitivity_df,
    x="Cost Rate (%)",
    y="Transaction Fees",
    color="Strategy",
    markers=True,
    title="Transaction Fee Sensitivity Analysis"
)

fee_fig.show()


# Save results

sensitivity_df.to_csv(
    DATA_DIR / "cost_sensitivity.csv",
    index=False
)

print("\nCost sensitivity results saved successfully!")

# Drift Limit Sensitivity Analysis

DRIFT_LIMITS = sorted(set([
    0.0,
    0.01,
    0.02,
    0.03,
    0.05,
    0.10,
    DRIFT_LIMIT
]))

drift_results = []

for limit in DRIFT_LIMITS:

    result = simulate_rebalancing(
        strategy="Threshold Rebalancing",
        cost_rate=TRANSACTION_COST_RATE,
        drift_limit=limit
    )

    result["Drift Limit (%)"] = limit * 100

    drift_results.append(result)

drift_sensitivity_df = pd.DataFrame(
    drift_results
)

print("\n--- Drift Limit Sensitivity Analysis ---")

print(
    drift_sensitivity_df[
        [
            "Drift Limit (%)",
            "Final Wealth",
            "Average Drift (%)",
            "Transaction Fees",
            "Trade Events"
        ]
    ].round(2).to_string(index=False)
)


# Drift limit visualisation

fig = px.line(
    drift_sensitivity_df,
    x="Drift Limit (%)",
    y="Average Drift (%)",
    markers=True,
    title="Drift Limit Sensitivity Analysis"
)

fig.show()


# Cost Penalty Sensitivity Analysis

PENALTY_VALUES = sorted(set([
    0,
    1,
    5,
    10,
    20,
    50,
    COST_PENALTY
]))

penalty_results = []

for penalty in PENALTY_VALUES:

    result = simulate_rebalancing(
        strategy="Cost-Aware Rebalancing",
        cost_rate=TRANSACTION_COST_RATE,
        penalty=penalty
    )

    result["Cost Penalty"] = penalty

    penalty_results.append(result)

penalty_sensitivity_df = pd.DataFrame(
    penalty_results
)

print("\n--- Cost Penalty Sensitivity Analysis ---")

print(
    penalty_sensitivity_df[
        [
            "Cost Penalty",
            "Final Wealth",
            "Average Drift (%)",
            "Transaction Fees",
            "Trade Events"
        ]
    ].round(2).to_string(index=False)
)


# Cost penalty and drift graph

fig = px.line(
    penalty_sensitivity_df,
    x="Cost Penalty",
    y="Average Drift (%)",
    markers=True,
    title="Cost Penalty Impact on Allocation Drift"
)

fig.show()


# Cost penalty and transaction fee graph

fig = px.line(
    penalty_sensitivity_df,
    x="Cost Penalty",
    y="Transaction Fees",
    markers=True,
    title="Cost Penalty Impact on Transaction Fees"
)

fig.show()


# Baseline and boundary validation

drift_baseline = drift_sensitivity_df.loc[
    np.isclose(
        drift_sensitivity_df["Drift Limit (%)"],
        DRIFT_LIMIT * 100
    )
].iloc[0]

penalty_baseline = penalty_sensitivity_df.loc[
    np.isclose(
        penalty_sensitivity_df["Cost Penalty"],
        COST_PENALTY
    )
].iloc[0]

zero_drift = drift_sensitivity_df.loc[
    drift_sensitivity_df["Drift Limit (%)"] == 0
].iloc[0]

zero_penalty = penalty_sensitivity_df.loc[
    penalty_sensitivity_df["Cost Penalty"] == 0
].iloc[0]

for metric in [
    "Final Wealth",
    "Average Drift (%)",
    "Transaction Fees"
]:

    assert np.isclose(
        drift_baseline[metric],
        baseline.loc[
            "Threshold Rebalancing", metric
        ],
        rtol=0,
        atol=0.01
    )

    assert np.isclose(
        penalty_baseline[metric],
        baseline.loc[
            "Cost-Aware Rebalancing", metric
        ],
        rtol=0,
        atol=0.01
    )

    assert np.isclose(
        zero_drift[metric],
        baseline.loc[
            "Full Monthly Rebalancing", metric
        ],
        rtol=0,
        atol=0.01
    )

    assert np.isclose(
        zero_penalty[metric],
        baseline.loc[
            "Full Monthly Rebalancing", metric
        ],
        rtol=0,
        atol=0.01
    )


# Save sensitivity results

drift_sensitivity_df.to_csv(
    DATA_DIR / "drift_sensitivity.csv",
    index=False
)

penalty_sensitivity_df.to_csv(
    DATA_DIR / "penalty_sensitivity.csv",
    index=False
)

print("\nDrift Sensitivity Validation Passed!")

print("Penalty Sensitivity Validation Passed!")

print("All sensitivity results saved successfully!")