import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

from config import (
    ETFS,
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

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
)

weights = pd.read_csv(
    DATA_DIR / "walkforward_weights.csv",
    parse_dates=["Execution Date"]
)

test_prices = prices.loc[
    prices.index >= weights["Execution Date"].min(),
    list(ETFS)
]

INITIAL_INVESTMENT = 100000

strategies = weights["Strategy"].unique()


# Combined simulation

def simulate(strategy, mode):

    schedule = weights.loc[
        weights["Strategy"] == strategy
    ].set_index("Execution Date")

    schedule = schedule[list(ETFS)]

    target = schedule.loc[
        test_prices.index[0]
    ].to_numpy()

    units = (
        INITIAL_INVESTMENT * target /
        test_prices.iloc[0].to_numpy()
    )

    wealth_values = []
    drift_values = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        holdings = units * current_prices

        pre_trade_wealth = holdings.sum()

        if date in schedule.index:

            target = schedule.loc[date].to_numpy()

            if date != test_prices.index[0]:

                if mode == "Full":

                    final, buy, sell, fee = (
                        rebalance_after_cost(
                            holdings,
                            target,
                            TRANSACTION_COST_RATE
                        )
                    )

                elif mode == "Cost-Aware":

                    final, buy, sell, fee, alpha = (
                        optimize_rebalancing_intensity(
                            holdings,
                            target,
                            TRANSACTION_COST_RATE,
                            COST_PENALTY
                        )
                    )

                else:

                    raise ValueError("Invalid mode")

                assert np.isclose(
                    final.sum() + fee,
                    pre_trade_wealth,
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
        name=f"{strategy} - {mode}"
    )

    return (
        wealth,
        total_fees,
        total_traded,
        trade_events,
        np.mean(drift_values)
    )


# Evaluate performance

results = []

wealth_df = pd.DataFrame(
    index=test_prices.index
)

years = (
    test_prices.index[-1] -
    test_prices.index[0]
).days / 365.25

for strategy in strategies:

    for mode in ["Full", "Cost-Aware"]:

        (
            wealth,
            fees,
            traded,
            events,
            average_drift
        ) = simulate(
            strategy,
            mode
        )

        wealth_df[wealth.name] = wealth

        daily_returns = wealth.pct_change(
            fill_method=None
        )

        daily_returns = daily_returns.loc[
            daily_returns.index.intersection(
                returns.index
            )
        ].dropna()

        annual_return = (
            daily_returns.mean() *
            TRADING_DAYS
        )

        volatility = (
            daily_returns.std() *
            np.sqrt(TRADING_DAYS)
        )

        sharpe = (
            (annual_return - RISK_FREE_RATE)
            / volatility
        ) if volatility > 1e-12 else np.nan

        cagr = (
            wealth.iloc[-1] /
            INITIAL_INVESTMENT
        ) ** (1 / years) - 1

        drawdown = (
            wealth / wealth.cummax()
            - 1
        )

        results.append({

            "Strategy": strategy,

            "Rebalancing": mode,

            "Final Wealth": wealth.iloc[-1],

            "CAGR (%)": cagr * 100,

            "Volatility (%)": volatility * 100,

            "Sharpe Ratio": sharpe,

            "Max Drawdown (%)":
                -drawdown.min() * 100,

            "Average Drift (%)":
                average_drift * 100,

            "Transaction Fees": fees,

            "Total Traded Value": traded,

            "Trade Events": events

        })


comparison = pd.DataFrame(results)

print("\n--- Walk-Forward Rebalancing Comparison ---")

print(
    comparison.round(3).to_string(index=False)
)


# Validate against previous walk-forward results

baseline = pd.read_csv(
    DATA_DIR / "walkforward_results.csv"
).set_index("Strategy")

full_results = comparison.loc[
    comparison["Rebalancing"] == "Full"
].set_index("Strategy")

for strategy in strategies:

    assert np.isclose(
        full_results.loc[
            strategy, "Final Wealth"
        ],
        baseline.loc[
            strategy, "Net Final Wealth"
        ],
        rtol=0,
        atol=0.01
    )

    assert np.isclose(
        full_results.loc[
            strategy, "Transaction Fees"
        ],
        baseline.loc[
            strategy, "Transaction Fees"
        ],
        rtol=0,
        atol=0.01
    )

print("\nWalk-Forward Baseline Validation Passed!")


# Transaction cost reduction

fee_comparison = comparison.pivot(
    index="Strategy",
    columns="Rebalancing",
    values="Transaction Fees"
)

fee_comparison["Fee Reduction (%)"] = (
    (
        fee_comparison["Full"] -
        fee_comparison["Cost-Aware"]
    ) / fee_comparison["Full"].replace(0, np.nan)
) * 100

print("\n--- Transaction Fee Reduction ---")

print(
    fee_comparison.round(2)
)


# Visualisations

fig = px.bar(
    comparison,
    x="Strategy",
    y="Transaction Fees",
    color="Rebalancing",
    barmode="group",
    title="Walk-Forward Transaction Cost Comparison"
)

fig.show()

fig = px.bar(
    comparison,
    x="Strategy",
    y="Sharpe Ratio",
    color="Rebalancing",
    barmode="group",
    title="Walk-Forward Risk-Adjusted Performance"
)

fig.show()


# Save results

comparison.to_csv(
    DATA_DIR / "walkforward_rebalancing_comparison.csv",
    index=False
)

wealth_df.to_csv(
    DATA_DIR / "walkforward_rebalancing_wealth.csv",
    index_label="Date"
)

print("\nCombined Walk-Forward Results Saved Successfully!")