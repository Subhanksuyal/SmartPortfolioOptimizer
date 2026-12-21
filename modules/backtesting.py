import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px
from config import TRADING_DAYS, RISK_FREE_RATE
from modules.transaction_costs import rebalance_after_cost
from config import TRANSACTION_COST_RATE
from config import DRIFT_LIMIT
from modules.transaction_costs import optimize_rebalancing_intensity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 1. Load Datasets

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

weights = pd.read_csv(
    DATA_DIR / "portfolio_weights.csv",
    index_col="Asset"
)

weights = weights.loc[prices.columns]

# 2. Testing Data

split_date = pd.Timestamp("2024-01-01")

test_prices = prices.loc[prices.index >= split_date]

test_benchmark = benchmark.loc[test_prices.index]

INITIAL_INVESTMENT = 100000

assert np.allclose(weights.sum(axis=0), 1)
assert test_prices.index.equals(test_benchmark.index)

print("Initial Investment:", INITIAL_INVESTMENT)
print("Testing Prices Shape:", test_prices.shape)
print("Testing Start:", test_prices.index.min())
print("Testing End:", test_prices.index.max())

print("\nSaved Portfolio Weights:")
print((weights * 100).round(2))

# 3. Buy-and-Hold Backtesting

price_relatives = test_prices / test_prices.iloc[0]

wealth_comparison = (
    price_relatives.dot(weights) * INITIAL_INVESTMENT
)

assert np.allclose(
    wealth_comparison.iloc[0],
    INITIAL_INVESTMENT
)

print("\n--- Initial Portfolio Values ---")
print(wealth_comparison.iloc[0].round(2))

print("\n--- Final Portfolio Values ---")
print(wealth_comparison.iloc[-1].round(2))

total_returns = (
    wealth_comparison.iloc[-1] /
    INITIAL_INVESTMENT - 1
) * 100

print("\n--- Total Historical Returns (%) ---")
print(total_returns.round(2))

# 4. Performance Metrics

valid_dates = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).index

strategy_returns = wealth_comparison.pct_change(
    fill_method=None
)

strategy_returns = strategy_returns.loc[
    strategy_returns.index.intersection(valid_dates)
].dropna()

years = (
    wealth_comparison.index[-1] -
    wealth_comparison.index[0]
).days / 365.25


def calculate_performance(name, wealth):

    returns = wealth.pct_change(
        fill_method=None
    ).reindex(strategy_returns.index).dropna()

    total_return = wealth.iloc[-1] / wealth.iloc[0] - 1

    cagr = (
        wealth.iloc[-1] / wealth.iloc[0]
    ) ** (1 / years) - 1

    annual_return = returns.mean() * TRADING_DAYS

    volatility = returns.std() * TRADING_DAYS ** 0.5

    sharpe = (
        (annual_return - RISK_FREE_RATE) / volatility
        if volatility > 0 else np.nan
    )

    drawdown = wealth / wealth.cummax() - 1

    return {
        "Strategy": name,
        "Final Wealth": wealth.iloc[-1],
        "Total Return (%)": total_return * 100,
        "CAGR (%)": cagr * 100,
        "Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)": -drawdown.min() * 100
    }


results = []

for strategy in wealth_comparison.columns:

    results.append(
        calculate_performance(
            strategy,
            wealth_comparison[strategy]
        )
    )

backtest_results = pd.DataFrame(results)

print("\n--- Backtesting Performance ---")
print(backtest_results.round(2).to_string(index=False))

# 5. Benchmark Comparison

benchmark_wealth = (
    test_benchmark["^NSEI"] /
    test_benchmark["^NSEI"].iloc[0]
) * INITIAL_INVESTMENT

benchmark_wealth.name = "NIFTY 50 (Price Index)"

benchmark_results = pd.DataFrame([
    calculate_performance(
        "NIFTY 50 (Price Index)",
        benchmark_wealth
    )
])

comparison_table = pd.concat(
    [backtest_results, benchmark_results],
    ignore_index=True
)

print("\n--- Strategy vs Benchmark Performance ---")
print(comparison_table.round(2).to_string(index=False))

wealth_with_benchmark = pd.concat(
    [wealth_comparison, benchmark_wealth],
    axis=1
)

benchmark_fig = px.line(
    wealth_with_benchmark,
    title="Portfolio Strategies vs NIFTY 50 Benchmark",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy"
    }
)

benchmark_fig.update_traces(
    line=dict(dash="dash", width=3, color="black"),
    selector=dict(name="NIFTY 50 (Price Index)")
)

# 6. Allocation Drift

target_weights = weights["Equal Weight"]

holdings_value = (
    price_relatives.mul(target_weights, axis=1)
    * INITIAL_INVESTMENT
)

actual_weights = holdings_value.div(
    holdings_value.sum(axis=1),
    axis=0
)

allocation_drift = actual_weights - target_weights

total_drift = allocation_drift.abs().sum(axis=1) / 2

print("\n--- Target Allocation (%) ---")
print((target_weights * 100).round(2))

print("\n--- Final Actual Allocation (%) ---")
print((actual_weights.iloc[-1] * 100).round(2))

print("Average Allocation Drift (%):",
      round(total_drift.mean() * 100, 2))

print("Maximum Allocation Drift (%):",
      round(total_drift.max() * 100, 2))

print("Final Allocation Drift (%):",
      round(total_drift.iloc[-1] * 100, 2))

drift_fig = px.line(
    total_drift * 100,
    title="Equal Weight Portfolio Allocation Drift",
    labels={
        "value": "Allocation Drift (%)",
        "Date": "Date"
    }
)

drift_fig.update_layout(showlegend=False)

# 7. Monthly Rebalancing

rebalance_dates = test_prices.groupby(
    test_prices.index.to_period("M")
).head(1).index[1:]

units = (
    INITIAL_INVESTMENT * target_weights /
    test_prices.iloc[0]
)

rebalanced_values = []
rebalanced_drift = []

total_turnover = 0.0

for date, current_prices in test_prices.iterrows():

    current_holdings = units * current_prices

    portfolio_value = current_holdings.sum()

    if date in rebalance_dates:

        desired_holdings = (
            portfolio_value * target_weights
        )

        turnover = (
            desired_holdings - current_holdings
        ).abs().sum() / 2

        total_turnover += turnover

        units = desired_holdings / current_prices

        current_holdings = desired_holdings

    current_weights = current_holdings / portfolio_value

    drift = (
        current_weights - target_weights
    ).abs().sum() / 2

    rebalanced_values.append(portfolio_value)
    rebalanced_drift.append(drift)

# 8. Rebalancing Validation

print("\nStored Wealth Values:", len(rebalanced_values))
print("Stored Drift Values:", len(rebalanced_drift))

assert len(rebalanced_values) == len(test_prices)
assert len(rebalanced_drift) == len(test_prices)

rebalanced_wealth = pd.Series(
    rebalanced_values,
    index=test_prices.index,
    name="Monthly Rebalancing"
)

print("\n--- Rebalancing Results ---")

print("Rebalancing Events:",
      len(rebalance_dates))

print("Buy-and-Hold Wealth:",
      round(wealth_comparison["Equal Weight"].iloc[-1], 2))

print("Monthly Rebalancing Wealth:",
      round(rebalanced_wealth.iloc[-1], 2))

print("Buy-and-Hold Average Drift (%):",
      round(total_drift.mean() * 100, 2))

print("Monthly Rebalancing Average Drift (%):",
      round(np.mean(rebalanced_drift) * 100, 2))

print("Total One-Way Turnover (INR):",
      round(total_turnover, 2))

# 9. Rebalancing Visualization

rebalancing_comparison = pd.concat(
    [
        wealth_comparison["Equal Weight"].rename("Buy-and-Hold"),
        rebalanced_wealth
    ],
    axis=1
)

rebalancing_fig = px.line(
    rebalancing_comparison,
    title="Buy-and-Hold vs Monthly Rebalancing",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy"
    }
)

# 10. Display Graphs

benchmark_fig.show()
drift_fig.show()
rebalancing_fig.show()

def simulate_cost_rebalancing(cost_rate):

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0]
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0
    total_traded = 0.0

    for date, current_prices in test_prices.iterrows():

        current_holdings = units * current_prices

        if date in rebalance_dates:

            final, buy, sell, fee = rebalance_after_cost(
                current_holdings.to_numpy(),
                target_weights.to_numpy(),
                cost_rate
            )

            current_holdings = pd.Series(
                final,
                index=test_prices.columns
            )

            units = current_holdings / current_prices

            total_fees += fee
            total_traded += buy + sell

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            current_weights - target_weights
        ).abs().sum() / 2

        wealth_values.append(portfolio_value)
        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index
    )

    return (
        wealth,
        np.mean(drift_values),
        total_fees,
        total_traded
    )

gross_check, _, _, _ = simulate_cost_rebalancing(0)

assert np.allclose(
    gross_check,
    rebalanced_wealth
)

print("\nZero-Cost Validation Passed")

net_wealth, net_drift, total_fees, total_traded = (
    simulate_cost_rebalancing(
        TRANSACTION_COST_RATE
    )
)

net_wealth.name = "Monthly Rebalancing (Net)"

gross_final = rebalanced_wealth.iloc[-1]

net_final = net_wealth.iloc[-1]

assert len(net_wealth) == len(test_prices)

assert np.all(
    net_wealth.to_numpy()
    <= rebalanced_wealth.to_numpy() + 1e-6
)

print("\n--- Transaction Cost Impact ---")

print("Gross Final Wealth:",
      round(gross_final, 2))

print("Net Final Wealth:",
      round(net_final, 2))

print("Total Transaction Fees:",
      round(total_fees, 2))

print("Total Buy + Sell Value:",
      round(total_traded, 2))

print("Final Wealth Reduction:",
      round(gross_final - net_final, 2))

print("Net Average Drift (%):",
      round(net_drift * 100, 2))

print("Cost Model Validation Passed")

def simulate_threshold_rebalancing():

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0]
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    for date, current_prices in test_prices.iterrows():

        current_holdings = units * current_prices

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            current_weights - target_weights
        ).abs().sum() / 2

        if date in rebalance_dates and drift > DRIFT_LIMIT:

            adjusted_target = (
                target_weights
                + (current_weights - target_weights)
                * (DRIFT_LIMIT / drift)
            )

            final, buy, sell, fee = rebalance_after_cost(
                current_holdings.to_numpy(),
                adjusted_target.to_numpy(),
                TRANSACTION_COST_RATE
            )

            current_holdings = pd.Series(
                final,
                index=test_prices.columns
            )

            units = current_holdings / current_prices

            total_fees += fee
            total_traded += buy + sell
            trade_events += 1

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            current_weights - target_weights
        ).abs().sum() / 2

        wealth_values.append(portfolio_value)
        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name="Threshold Rebalancing"
    )

    return (
        wealth,
        np.mean(drift_values),
        total_fees,
        total_traded,
        trade_events
    )
(
    threshold_wealth,
    threshold_drift,
    threshold_fees,
    threshold_traded,
    threshold_events
) = simulate_threshold_rebalancing()

print("\n--- Threshold Rebalancing Results ---")

print("Final Wealth:",
      round(threshold_wealth.iloc[-1], 2))

print("Average Allocation Drift (%):",
      round(threshold_drift * 100, 2))

print("Total Transaction Fees:",
      round(threshold_fees, 2))

print("Total Traded Value:",
      round(threshold_traded, 2))

print("Trade Events:",
      threshold_events)

print("Avoided Rebalancing Events:",
      len(rebalance_dates) - threshold_events)
def simulate_cost_aware_rebalancing():

    units = (
        INITIAL_INVESTMENT * target_weights /
        test_prices.iloc[0]
    )

    wealth_values = []
    drift_values = []
    intensities = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    for date, current_prices in test_prices.iterrows():

        current_holdings = units * current_prices

        if date in rebalance_dates:

            final, buy, sell, fee, alpha = (
                optimize_rebalancing_intensity(
                    current_holdings.to_numpy(),
                    target_weights.to_numpy()
                )
            )

            current_holdings = pd.Series(
                final,
                index=test_prices.columns
            )

            units = current_holdings / current_prices

            total_fees += fee
            total_traded += buy + sell

            intensities.append(alpha)

            if buy + sell > 1e-6:
                trade_events += 1

        portfolio_value = current_holdings.sum()

        current_weights = (
            current_holdings / portfolio_value
        )

        drift = (
            current_weights - target_weights
        ).abs().sum() / 2

        wealth_values.append(portfolio_value)
        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name="Cost-Aware Rebalancing"
    )

    assert len(wealth) == len(test_prices)
    assert len(intensities) == len(rebalance_dates)

    return (
        wealth,
        np.mean(drift_values),
        total_fees,
        total_traded,
        trade_events,
        intensities
    )
(
    cost_aware_wealth,
    cost_aware_drift,
    cost_aware_fees,
    cost_aware_traded,
    cost_aware_events,
    cost_aware_intensities
) = simulate_cost_aware_rebalancing()

print("\n--- Cost-Aware Backtesting Results ---")

print("Final Wealth:",
      round(cost_aware_wealth.iloc[-1], 2))

print("Average Allocation Drift (%):",
      round(cost_aware_drift * 100, 2))

print("Total Transaction Fees:",
      round(cost_aware_fees, 2))

print("Total Traded Value:",
      round(cost_aware_traded, 2))

print("Trade Events:",
      cost_aware_events)

print("Avoided Trade Events:",
      len(rebalance_dates) - cost_aware_events)

print("Average Rebalancing Intensity (%):",
      round(np.mean(cost_aware_intensities) * 100, 2))

rebalancing_results = pd.DataFrame({
    "Strategy": [
        "Buy-and-Hold",
        "Full Monthly Rebalancing",
        "Threshold Rebalancing",
        "Cost-Aware Rebalancing"
    ],

    "Final Wealth": [
        wealth_comparison["Equal Weight"].iloc[-1],
        net_wealth.iloc[-1],
        threshold_wealth.iloc[-1],
        cost_aware_wealth.iloc[-1]
    ],

    "Average Drift (%)": [
        total_drift.mean() * 100,
        net_drift * 100,
        threshold_drift * 100,
        cost_aware_drift * 100
    ],

    "Transaction Fees": [
        0,
        total_fees,
        threshold_fees,
        cost_aware_fees
    ],

    "Trade Events": [
        0,
        len(rebalance_dates),
        threshold_events,
        cost_aware_events
    ]
})

print("\n--- Final Rebalancing Comparison ---")

print(rebalancing_results.round(2).to_string(index=False))

rebalancing_wealth_comparison = pd.concat(
    [
        wealth_comparison["Equal Weight"].rename("Buy-and-Hold"),
        net_wealth.rename("Full Monthly Rebalancing"),
        threshold_wealth,
        cost_aware_wealth
    ],
    axis=1
)

fig_rebalancing = px.line(
    rebalancing_wealth_comparison,
    title="Comparative Rebalancing Performance",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy"
    }
)

fig_rebalancing.show()

rebalancing_results.to_csv(
    DATA_DIR / "rebalancing_results.csv",
    index=False
)

rebalancing_wealth_comparison.to_csv(
    DATA_DIR / "rebalancing_wealth.csv"
)

print("\nRebalancing results saved successfully!")