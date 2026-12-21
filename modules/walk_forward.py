import pandas as pd
import numpy as np

from pathlib import Path
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from config import (
    ETFS,
    TRADING_DAYS,
    RISK_FREE_RATE
)


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

returns = returns[list(ETFS)]

prices = prices[list(ETFS)]

LOOKBACK = 252

split_date = pd.Timestamp("2024-01-01")

test_prices = prices.loc[
    prices.index >= split_date
]

execution_dates = test_prices.groupby(
    test_prices.index.to_period("M")
).head(1).index

n_assets = len(ETFS)

equal_weights = np.ones(n_assets) / n_assets

bounds = [(0, 1)] * n_assets

constraints = {
    "type": "eq",
    "fun": lambda w: w.sum() - 1
}


# Rolling portfolio optimisation

def optimize_weights(mu, covariance, strategy):

    def objective(w):

        variance = w @ covariance @ w

        if strategy == "Minimum Variance":

            return variance

        elif strategy == "Maximum Sharpe":

            volatility = np.sqrt(variance)

            if volatility <= 1e-12:
                return 1e10

            return -(
                (w @ mu - RISK_FREE_RATE) /
                volatility
            )

        else:
            raise ValueError("Invalid strategy")

    starting_points = [
        equal_weights
    ]

    if strategy == "Maximum Sharpe":

        starting_points.extend(
            np.eye(n_assets)
        )

    valid_results = []

    for start in starting_points:

        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "ftol": 1e-12,
                "maxiter": 1000
            }
        )

        if result.success:

            valid_results.append(result)

    if not valid_results:

        raise RuntimeError(
            "Portfolio optimisation failed"
        )

    best_result = min(
        valid_results,
        key=lambda result: result.fun
    )

    weights = best_result.x

    assert np.isclose(weights.sum(), 1)

    assert np.all(weights >= -1e-8)

    return weights


# Generate monthly allocations

records = []

for execution_date in execution_dates:

    position = prices.index.get_loc(
        execution_date
    )

    decision_date = prices.index[
        position - 1
    ]

    training_window = returns.loc[
        returns.index <= decision_date
    ].tail(LOOKBACK)

    assert len(training_window) == LOOKBACK

    assert training_window.index.max() <= decision_date

    assert decision_date < execution_date

    assert np.isfinite(
        training_window.to_numpy()
    ).all()

    mu = (
        training_window.mean().to_numpy()
        * TRADING_DAYS
    )

    sample_cov = (
        training_window.cov().to_numpy()
        * TRADING_DAYS
    )

    lw_model = LedoitWolf()

    lw_model.fit(
        training_window.to_numpy()
    )

    lw_cov = (
        lw_model.covariance_
        * TRADING_DAYS
    )


    # Generate portfolio strategies

    monthly_weights = {

        "Equal Weight": equal_weights,

        "Sample Minimum Variance":
            optimize_weights(
                mu,
                sample_cov,
                "Minimum Variance"
            ),

        "Sample Maximum Sharpe":
            optimize_weights(
                mu,
                sample_cov,
                "Maximum Sharpe"
            ),

        "Ledoit-Wolf Minimum Variance":
            optimize_weights(
                mu,
                lw_cov,
                "Minimum Variance"
            ),

        "Ledoit-Wolf Maximum Sharpe":
            optimize_weights(
                mu,
                lw_cov,
                "Maximum Sharpe"
            )
    }

    for strategy, weights in monthly_weights.items():

        record = {

            "Execution Date": execution_date,

            "Decision Date": decision_date,

            "Training Start": training_window.index.min(),

            "Training End": training_window.index.max(),

            "Training Observations": len(training_window),

            "Strategy": strategy

        }

        for asset, weight in zip(ETFS, weights):

            record[asset] = weight

        records.append(record)


# Monthly weight schedule

walkforward_weights = pd.DataFrame(records)

print("\n--- Walk-Forward Weight Generation ---")

print("Lookback Observations:", LOOKBACK)

print("Monthly Allocation Dates:", len(execution_dates))

print("Total Portfolio Allocations:",
      len(walkforward_weights))

print("\nFirst Allocation:")

print(
    walkforward_weights.head(5).to_string(index=False)
)

print("\nLast Allocation:")

print(
    walkforward_weights.tail(5).to_string(index=False)
)


# Validate no future returns were used

assert (
    walkforward_weights["Training End"] <=
    walkforward_weights["Decision Date"]
).all()

assert (
    walkforward_weights["Decision Date"] <
    walkforward_weights["Execution Date"]
).all()

assert np.allclose(
    walkforward_weights[list(ETFS)].sum(axis=1),
    1
)

assert len(walkforward_weights) == (
    len(execution_dates) * 5
)

assert np.all(
    walkforward_weights[list(ETFS)].to_numpy()
    >= -1e-8
)


# Save allocation schedule

walkforward_weights.to_csv(
    DATA_DIR / "walkforward_weights.csv",
    index=False
)

print("\nWeight Validation Passed!")

print("Look-Ahead Bias Timing Validation Passed!")

print("Walk-forward weights saved successfully!")

# Walk-Forward Historical Backtesting

import plotly.express as px

from config import TRANSACTION_COST_RATE
from modules.transaction_costs import rebalance_after_cost


INITIAL_INVESTMENT = 100000

strategy_names = (
    walkforward_weights["Strategy"].unique()
)


def simulate_walkforward(strategy, cost_rate):

    schedule = walkforward_weights.loc[
        walkforward_weights["Strategy"] == strategy
    ].set_index("Execution Date")

    schedule = schedule[list(ETFS)]

    first_prices = test_prices.iloc[0].to_numpy()

    first_weights = schedule.loc[
        test_prices.index[0]
    ].to_numpy()

    units = (
        INITIAL_INVESTMENT * first_weights /
        first_prices
    )

    wealth_values = []

    total_fees = 0.0
    total_traded = 0.0
    trade_events = 0

    trade_log = []

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        holdings = units * current_prices

        pre_trade_wealth = holdings.sum()

        if (
            date in schedule.index
            and date != test_prices.index[0]
        ):

            target_weights = schedule.loc[
                date
            ].to_numpy()

            final, buy, sell, fee = (
                rebalance_after_cost(
                    holdings,
                    target_weights,
                    cost_rate
                )
            )

            assert np.isclose(
                final.sum() + fee,
                pre_trade_wealth,
                rtol=0,
                atol=1e-6
            )

            holdings = final

            units = holdings / current_prices

            total_fees += fee

            traded_value = buy + sell

            total_traded += traded_value

            if traded_value > 1e-6:

                trade_events += 1

            trade_log.append({

                "Date": date,

                "Strategy": strategy,

                "Pre-Trade Wealth": pre_trade_wealth,

                "Post-Trade Wealth": holdings.sum(),

                "Buy Value": buy,

                "Sell Value": sell,

                "Transaction Fees": fee,

                "Total Traded Value": traded_value

            })

        portfolio_value = holdings.sum()

        wealth_values.append(portfolio_value)

    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name=strategy
    )

    assert np.isclose(
        wealth.iloc[0],
        INITIAL_INVESTMENT
    )

    assert np.isfinite(
        wealth.to_numpy()
    ).all()

    return (
        wealth,
        total_fees,
        total_traded,
        trade_events,
        trade_log
    )


# Run gross and net simulations

net_wealth_df = pd.DataFrame(
    index=test_prices.index
)

gross_wealth_df = pd.DataFrame(
    index=test_prices.index
)

all_trade_logs = []

results = []

years = (
    test_prices.index[-1] -
    test_prices.index[0]
).days / 365.25


for strategy in strategy_names:

    (
        gross_wealth,
        gross_fees,
        _,
        _,
        _
    ) = simulate_walkforward(
        strategy,
        0.0
    )

    (
        net_wealth,
        total_fees,
        total_traded,
        trade_events,
        trade_log
    ) = simulate_walkforward(
        strategy,
        TRANSACTION_COST_RATE
    )

    assert np.isclose(gross_fees, 0)

    assert np.all(
        net_wealth.to_numpy()
        <= gross_wealth.to_numpy() + 1e-6
    )

    gross_wealth_df[strategy] = gross_wealth

    net_wealth_df[strategy] = net_wealth

    all_trade_logs.extend(trade_log)

    daily_returns = net_wealth.pct_change(
        fill_method=None
    )

    daily_returns = daily_returns.loc[
        daily_returns.index.intersection(
            returns.index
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
    ) if volatility > 1e-12 else np.nan

    cagr = (
        net_wealth.iloc[-1] /
        INITIAL_INVESTMENT
    ) ** (1 / years) - 1

    drawdown = (
        net_wealth /
        net_wealth.cummax() - 1
    )

    results.append({

        "Strategy": strategy,

        "Gross Final Wealth":
            gross_wealth.iloc[-1],

        "Net Final Wealth":
            net_wealth.iloc[-1],

        "Total Return (%)":
            (
                net_wealth.iloc[-1] /
                INITIAL_INVESTMENT - 1
            ) * 100,

        "CAGR (%)": cagr * 100,

        "Volatility (%)": volatility * 100,

        "Sharpe Ratio": sharpe,

        "Max Drawdown (%)":
            -drawdown.min() * 100,

        "Transaction Fees": total_fees,

        "Total Traded Value": total_traded,

        "Trade Events": trade_events

    })


# Final performance comparison

walkforward_results = pd.DataFrame(results)

print("\n--- Walk-Forward Backtesting Results ---")

print(
    walkforward_results.round(3).to_string(index=False)
)


# Validate Equal Weight monthly baseline

previous_results = pd.read_csv(
    DATA_DIR / "rebalancing_results.csv"
).set_index("Strategy")

equal_result = walkforward_results.loc[
    walkforward_results["Strategy"] == "Equal Weight"
].iloc[0]

assert np.isclose(
    equal_result["Net Final Wealth"],
    previous_results.loc[
        "Full Monthly Rebalancing",
        "Final Wealth"
    ],
    rtol=0,
    atol=0.01
)

assert np.isclose(
    equal_result["Transaction Fees"],
    previous_results.loc[
        "Full Monthly Rebalancing",
        "Transaction Fees"
    ],
    rtol=0,
    atol=0.01
)

print("\nEqual Weight Baseline Validation Passed!")


# Save trade ledger

trade_log_df = pd.DataFrame(
    all_trade_logs
)

assert np.allclose(
    trade_log_df["Pre-Trade Wealth"],
    trade_log_df["Post-Trade Wealth"] +
    trade_log_df["Transaction Fees"],
    rtol=0,
    atol=1e-6
)


# Visualisation

fig = px.line(
    net_wealth_df,
    title="Walk-Forward Net Portfolio Performance",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy",
        "Date": "Date"
    }
)

fig.show()


# Save results

walkforward_results.to_csv(
    DATA_DIR / "walkforward_results.csv",
    index=False
)

net_wealth_df.to_csv(
    DATA_DIR / "walkforward_net_wealth.csv",
    index_label="Date"
)

gross_wealth_df.to_csv(
    DATA_DIR / "walkforward_gross_wealth.csv",
    index_label="Date"
)

trade_log_df.to_csv(
    DATA_DIR / "walkforward_trade_log.csv",
    index=False
)

print("\nWalk-Forward Cost Validation Passed!")

print("Walk-forward backtesting results saved successfully!")