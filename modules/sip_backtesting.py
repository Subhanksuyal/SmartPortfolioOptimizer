import pandas as pd
import numpy as np
from pathlib import Path

from config import MONTHLY_SIP, TRANSACTION_COST_RATE
from modules.smart_sip import smart_sip_allocate
from modules.transaction_costs import calculate_transaction_cost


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

TOTAL_INVESTMENT = (
    INITIAL_INVESTMENT + MONTHLY_SIP * len(sip_dates)
)

assert np.isclose(target_weights.sum(), 1)
assert np.all(target_weights >= 0)


# Normal SIP and Smart SIP Simulation

def simulate_sip(strategy):

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0].to_numpy()
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        current_holdings = units * current_prices

        if date in sip_dates:

            investable_sip = (
                MONTHLY_SIP /
                (1 + TRANSACTION_COST_RATE)
            )

            if strategy == "Normal SIP":

                allocation = (
                    target_weights * investable_sip
                )

            elif strategy == "Smart SIP":

                allocation = smart_sip_allocate(
                    current_holdings,
                    target_weights,
                    investable_sip
                )

            else:
                raise ValueError("Invalid SIP strategy")

            fee = (
                allocation.sum() *
                TRANSACTION_COST_RATE
            )

            assert np.isclose(
                allocation.sum() + fee,
                MONTHLY_SIP
            )

            current_holdings += allocation

            units = current_holdings / current_prices

            total_fees += fee

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            np.abs(
                current_weights - target_weights
            ).sum() / 2
        )

        wealth_values.append(portfolio_value)
        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name=strategy
    )

    return wealth, np.mean(drift_values), total_fees


# Full Rebalancing with Fresh SIP Contribution

def full_rebalance_with_cash(
    current_holdings,
    target_weights,
    contribution
):

    gross_wealth = (
        current_holdings.sum() + contribution
    )

    low = 0.0
    high = gross_wealth

    for _ in range(60):

        mid = (low + high) / 2

        desired_holdings = mid * target_weights

        _, _, fee = calculate_transaction_cost(
            current_holdings,
            desired_holdings
        )

        if mid + fee > gross_wealth:
            high = mid
        else:
            low = mid

    final_holdings = (
        (low + high) / 2
    ) * target_weights

    buy, sell, fee = calculate_transaction_cost(
        current_holdings,
        final_holdings
    )

    assert np.isclose(
        final_holdings.sum() + fee,
        gross_wealth,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        buy - sell + fee,
        contribution,
        rtol=0,
        atol=1e-6
    )

    return final_holdings, buy, sell, fee


# Full SIP Rebalancing Simulation

def simulate_full_sip_rebalancing():

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0].to_numpy()
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0
    total_sells = 0.0
    total_buys = 0.0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        current_holdings = units * current_prices

        if date in sip_dates:

            final_holdings, buy, sell, fee = (
                full_rebalance_with_cash(
                    current_holdings,
                    target_weights,
                    MONTHLY_SIP
                )
            )

            current_holdings = final_holdings

            units = (
                current_holdings / current_prices
            )

            total_fees += fee
            total_sells += sell
            total_buys += buy

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            np.abs(
                current_weights - target_weights
            ).sum() / 2
        )

        wealth_values.append(portfolio_value)
        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name="Full Rebalancing with SIP"
    )

    assert len(wealth) == len(test_prices)

    return (
        wealth,
        np.mean(drift_values),
        total_fees,
        total_sells,
        total_buys
    )


# Run Normal SIP and Smart SIP

normal_wealth, normal_drift, normal_fees = simulate_sip(
    "Normal SIP"
)

smart_wealth, smart_drift, smart_fees = simulate_sip(
    "Smart SIP"
)


print("\n--- Historical SIP Simulation ---")

print("Number of SIP Contributions:", len(sip_dates))

print("Total Investment:", TOTAL_INVESTMENT)

print("Normal SIP Final Wealth:",
      round(normal_wealth.iloc[-1], 2))

print("Smart SIP Final Wealth:",
      round(smart_wealth.iloc[-1], 2))

print("Normal SIP Average Drift (%):",
      round(normal_drift * 100, 2))

print("Smart SIP Average Drift (%):",
      round(smart_drift * 100, 2))

print("Normal SIP Transaction Fees:",
      round(normal_fees, 2))

print("Smart SIP Transaction Fees:",
      round(smart_fees, 2))


# Run Full Rebalancing with SIP

(
    full_sip_wealth,
    full_sip_drift,
    full_sip_fees,
    full_sip_sells,
    full_sip_buys
) = simulate_full_sip_rebalancing()


print("\n--- Full Rebalancing with SIP ---")

print("Final Wealth:",
      round(full_sip_wealth.iloc[-1], 2))

print("Average Allocation Drift (%):",
      round(full_sip_drift * 100, 2))

print("Total Transaction Fees:",
      round(full_sip_fees, 2))

print("Total Existing Holdings Sold:",
      round(full_sip_sells, 2))

print("Total Bought Value:",
      round(full_sip_buys, 2))


# Validation

assert normal_wealth.index.equals(smart_wealth.index)
assert normal_wealth.index.equals(full_sip_wealth.index)

assert np.isfinite(normal_wealth).all()
assert np.isfinite(smart_wealth).all()
assert np.isfinite(full_sip_wealth).all()

assert np.isclose(
    full_sip_buys - full_sip_sells + full_sip_fees,
    MONTHLY_SIP * len(sip_dates)
)

print("\nSIP Backtesting Validation Passed!")

# XIRR Calculation

from scipy.optimize import brentq


def calculate_xirr(wealth):

    cash_flow_dates = pd.DatetimeIndex(
        [test_prices.index[0]] + list(sip_dates)
    )

    invested_amounts = np.array(
        [INITIAL_INVESTMENT] +
        [MONTHLY_SIP] * len(sip_dates),
        dtype=float
    )

    final_date = wealth.index[-1]

    final_wealth = wealth.iloc[-1]

    years = (
        (final_date - cash_flow_dates).days.to_numpy()
        / 365.0
    )

    def objective(rate):

        future_value = np.sum(
            invested_amounts * (1 + rate) ** years
        )

        return future_value - final_wealth

    lower = -0.999999
    upper = 1.0

    while objective(upper) < 0:
        upper *= 2

    xirr = brentq(
        objective,
        lower,
        upper
    )

    assert np.isclose(
        objective(xirr),
        0,
        atol=0.01
    )

    return xirr


normal_xirr = calculate_xirr(normal_wealth)

smart_xirr = calculate_xirr(smart_wealth)

full_sip_xirr = calculate_xirr(full_sip_wealth)


print("\n--- SIP XIRR Performance ---")

print("Normal SIP XIRR (%):",
      round(normal_xirr * 100, 2))

print("Smart SIP XIRR (%):",
      round(smart_xirr * 100, 2))

print("Full Rebalancing SIP XIRR (%):",
      round(full_sip_xirr * 100, 2))

print("\nXIRR Validation Passed!")


# Final SIP Performance Comparison

import plotly.express as px

sip_comparison = pd.DataFrame({

    "Strategy": [
        "Normal SIP",
        "Smart SIP",
        "Full Rebalancing with SIP"
    ],

    "Total Investment": [
        TOTAL_INVESTMENT,
        TOTAL_INVESTMENT,
        TOTAL_INVESTMENT
    ],

    "Final Wealth": [
        normal_wealth.iloc[-1],
        smart_wealth.iloc[-1],
        full_sip_wealth.iloc[-1]
    ],

    "Net Profit": [
        normal_wealth.iloc[-1] - TOTAL_INVESTMENT,
        smart_wealth.iloc[-1] - TOTAL_INVESTMENT,
        full_sip_wealth.iloc[-1] - TOTAL_INVESTMENT
    ],

    "XIRR (%)": [
        normal_xirr * 100,
        smart_xirr * 100,
        full_sip_xirr * 100
    ],

    "Average Drift (%)": [
        normal_drift * 100,
        smart_drift * 100,
        full_sip_drift * 100
    ],

    "Transaction Fees": [
        normal_fees,
        smart_fees,
        full_sip_fees
    ],

    "Existing Holdings Sold": [
        0.0,
        0.0,
        full_sip_sells
    ]
})

print("\n--- Final SIP Strategy Comparison ---")

print(
    sip_comparison.round(2).to_string(index=False)
)


# Combine Historical Wealth

sip_wealth_comparison = pd.concat(
    [
        normal_wealth,
        smart_wealth,
        full_sip_wealth
    ],
    axis=1
)


# Calculate Cumulative Invested Capital

contributions = pd.Series(
    0.0,
    index=test_prices.index
)

contributions.loc[sip_dates] = MONTHLY_SIP

invested_capital = (
    INITIAL_INVESTMENT + contributions.cumsum()
)

sip_wealth_comparison["Total Invested"] = (
    invested_capital
)


# SIP Wealth Comparison Graph

fig = px.line(
    sip_wealth_comparison,
    title="Historical SIP Strategy Performance",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy",
        "Date": "Date"
    }
)

fig.update_traces(
    line=dict(
        dash="dash",
        color="black",
        width=2
    ),
    selector=dict(name="Total Invested")
)

fig.show()


# Allocation Drift Comparison Graph

drift_fig = px.bar(
    sip_comparison,
    x="Strategy",
    y="Average Drift (%)",
    color="Strategy",
    text_auto=".2f",
    title="SIP Allocation Drift Comparison"
)

drift_fig.update_layout(
    showlegend=False
)

drift_fig.show()


# Transaction Fees Comparison Graph

cost_fig = px.bar(
    sip_comparison,
    x="Strategy",
    y="Transaction Fees",
    color="Strategy",
    text_auto=".2f",
    title="SIP Transaction Cost Comparison"
)

cost_fig.update_layout(
    showlegend=False,
    yaxis_title="Transaction Fees (INR)"
)

cost_fig.show()


# Final Validation

assert sip_wealth_comparison.notna().all().all()

assert np.isclose(
    invested_capital.iloc[-1],
    TOTAL_INVESTMENT
)

assert np.all(
    sip_comparison["Transaction Fees"] >= 0
)


# Save SIP Results

sip_comparison.to_csv(
    DATA_DIR / "sip_comparison.csv",
    index=False
)

sip_wealth_comparison.to_csv(
    DATA_DIR / "sip_wealth.csv",
    index_label="Date"
)

print("\nFinal SIP Validation Passed!")

print("SIP results saved successfully!")