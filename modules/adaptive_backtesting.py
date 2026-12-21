import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

from config import (
    TRADING_DAYS,
    RISK_FREE_RATE,
    TRANSACTION_COST_RATE,
    COST_PENALTY
)

from modules.transaction_costs import (
    rebalance_after_cost,
    optimize_rebalancing_intensity
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INITIAL_INVESTMENT = 100000

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

weights = pd.read_csv(
    DATA_DIR / "adaptive_portfolio_weights.csv",
    parse_dates=[
        "Execution Date",
        "Decision Date"
    ]
)

valid_dates = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).index

test_prices = prices.loc[
    prices.index >= pd.Timestamp("2024-01-01")
]

assets = test_prices.columns.tolist()

strategies = weights["Strategy"].unique()

years = (
    test_prices.index[-1] -
    test_prices.index[0]
).days / 365.25


def simulate_strategy(strategy, method):

    strategy_weights = weights.loc[
        weights["Strategy"] == strategy
    ].set_index("Execution Date").sort_index()

    target = strategy_weights.loc[
        test_prices.index[0],
        assets
    ].to_numpy(dtype=float)

    units = (
        INITIAL_INVESTMENT * target
        / test_prices.iloc[0].to_numpy()
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        holdings = units * current_prices

        if (
            date in strategy_weights.index
            and date != test_prices.index[0]
        ):

            target = strategy_weights.loc[
                date,
                assets
            ].to_numpy(dtype=float)

            gross_wealth = holdings.sum()

            if method == "Full":

                final, buy, sell, fee = (
                    rebalance_after_cost(
                        holdings,
                        target,
                        TRANSACTION_COST_RATE
                    )
                )

            elif method == "Cost-Aware":

                final, buy, sell, fee, alpha = (
                    optimize_rebalancing_intensity(
                        holdings,
                        target,
                        TRANSACTION_COST_RATE,
                        COST_PENALTY
                    )
                )

            else:

                raise ValueError(
                    "Invalid rebalancing method"
                )

            assert np.isclose(
                final.sum() + fee,
                gross_wealth,
                rtol=0,
                atol=1e-6
            )

            holdings = final

            units = holdings / current_prices

            total_fees += fee

            total_traded += buy + sell

            if buy + sell > 1e-6:

                trade_events += 1

        portfolio_value = holdings.sum()

        actual_weights = (
            holdings / portfolio_value
        )

        drift = (
            np.abs(
                actual_weights - target
            ).sum() / 2
        )

        wealth_values.append(portfolio_value)

        drift_values.append(drift)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name=f"{strategy} | {method}"
    )

    assert len(wealth) == len(test_prices)

    assert np.isclose(
        wealth.iloc[0],
        INITIAL_INVESTMENT
    )

    assert np.all(wealth > 0)

    daily_returns = wealth.pct_change(
        fill_method=None
    )

    daily_returns = daily_returns.loc[
        daily_returns.index.intersection(
            valid_dates
        )
    ].dropna()

    annual_return = (
        daily_returns.mean() * TRADING_DAYS
    )

    volatility = (
        daily_returns.std()
        * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        (annual_return - RISK_FREE_RATE)
        / volatility
        if volatility > 0
        else np.nan
    )

    total_return = (
        wealth.iloc[-1]
        / INITIAL_INVESTMENT - 1
    )

    cagr = (
        wealth.iloc[-1]
        / INITIAL_INVESTMENT
    ) ** (1 / years) - 1

    drawdown = (
        wealth / wealth.cummax() - 1
    )

    result = {
        "Strategy": strategy,
        "Rebalancing": method,
        "Final Wealth": wealth.iloc[-1],
        "Total Return (%)": total_return * 100,
        "CAGR (%)": cagr * 100,
        "Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)":
            -drawdown.min() * 100,
        "Average Drift (%)":
            np.mean(drift_values) * 100,
        "Transaction Fees": total_fees,
        "Total Traded Value": total_traded,
        "Trade Events": trade_events
    }

    return wealth, result


wealth_series = []

results = []

for strategy in strategies:

    for method in ["Full", "Cost-Aware"]:

        wealth, result = simulate_strategy(
            strategy,
            method
        )

        wealth_series.append(wealth)

        results.append(result)


results_df = pd.DataFrame(results)

wealth_df = pd.concat(
    wealth_series,
    axis=1
)

print("\n--- Adaptive Portfolio Backtesting ---")

print(
    results_df.round(3).to_string(index=False)
)


previous = pd.read_csv(
    DATA_DIR /
    "walkforward_rebalancing_comparison.csv"
)

for method in ["Full", "Cost-Aware"]:

    old_value = previous.loc[
        (previous["Strategy"] == "Equal Weight")
        & (previous["Rebalancing"] == method),
        "Final Wealth"
    ].iloc[0]

    new_value = results_df.loc[
        (results_df["Strategy"] == "Equal Weight")
        & (results_df["Rebalancing"] == method),
        "Final Wealth"
    ].iloc[0]

    assert np.isclose(
        old_value,
        new_value,
        rtol=0,
        atol=0.02
    ), f"Baseline mismatch: {method}"


print("\nEqual Weight Baseline Validation Passed!")


fee_comparison = results_df.pivot(
    index="Strategy",
    columns="Rebalancing",
    values="Transaction Fees"
)

fee_comparison["Fee Reduction (%)"] = (
    (
        fee_comparison["Full"]
        - fee_comparison["Cost-Aware"]
    )
    / fee_comparison["Full"].replace(0, np.nan)
) * 100

print("\n--- Transaction Fee Reduction ---")

print(fee_comparison.round(2))


results_df.to_csv(
    DATA_DIR / "adaptive_backtest_results.csv",
    index=False
)

wealth_df.to_csv(
    DATA_DIR / "adaptive_backtest_wealth.csv"
)

print("\nAdaptive Backtesting Validation Passed!")

print("Adaptive backtesting results saved successfully!")


fig = px.line(
    wealth_df,
    title="Adaptive Portfolio Backtesting",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy"
    }
)

fig.show()


fig = px.bar(
    results_df,
    x="Strategy",
    y="Sharpe Ratio",
    color="Rebalancing",
    barmode="group",
    title="Adaptive Portfolio Risk-Adjusted Performance"
)

fig.show()


fig = px.bar(
    results_df,
    x="Strategy",
    y="Transaction Fees",
    color="Rebalancing",
    barmode="group",
    title="Adaptive Portfolio Transaction Costs"
)

fig.show()