import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from config import (
    TRADING_DAYS,
    RISK_FREE_RATE,
    TRANSACTION_COST_RATE
)

from modules.joint_optimizer import (
    optimize_joint_portfolio,
    RISK_AVERSION,
    MIN_WEIGHT,
    MAX_WEIGHT
)

from modules.transaction_costs import (
    rebalance_after_cost
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INITIAL_INVESTMENT = 100000

LOOKBACK = 252

HORIZON = 20

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

signals = pd.read_csv(
    DATA_DIR / "adaptive_portfolio_signals.csv",
    parse_dates=[
        "Execution Date",
        "Decision Date"
    ]
)

test_prices = prices.loc[
    prices.index >= pd.Timestamp("2024-01-01")
]

assets = test_prices.columns.tolist()

allocation_dates = test_prices.groupby(
    test_prices.index.to_period("M")
).head(1).index

estimates = {}


# Generate monthly risk and return estimates

for execution_date in allocation_dates:

    monthly_signals = signals.loc[
        signals["Execution Date"] == execution_date
    ].set_index("Asset").loc[assets]

    assert monthly_signals[
        "Decision Date"
    ].nunique() == 1

    decision_date = monthly_signals[
        "Decision Date"
    ].iloc[0]

    train = returns.loc[
        returns.index <= decision_date,
        assets
    ].dropna().tail(LOOKBACK)

    assert len(train) == LOOKBACK

    assert train.index[-1] == decision_date

    assert decision_date < execution_date

    mu = (
        train.mean().to_numpy()
        * HORIZON
    )

    lw = LedoitWolf().fit(train)

    daily_cov = lw.covariance_

    historical_cov = (
        daily_cov * HORIZON
    )

    daily_std = np.sqrt(
        np.diag(daily_cov)
    )

    correlation = (
        daily_cov
        / np.outer(daily_std, daily_std)
    )

    predicted_annual_vol = (
        monthly_signals[
            "Predicted Volatility (%)"
        ].to_numpy(dtype=float) / 100
    )

    assert np.all(predicted_annual_vol > 0)

    predicted_period_vol = (
        predicted_annual_vol
        * np.sqrt(HORIZON / TRADING_DAYS)
    )

    ml_cov = (
        correlation
        * np.outer(
            predicted_period_vol,
            predicted_period_vol
        )
    )

    assert np.linalg.eigvalsh(
        historical_cov
    ).min() >= -1e-10

    assert np.linalg.eigvalsh(
        ml_cov
    ).min() >= -1e-10

    estimates[execution_date] = {

        "Decision Date": decision_date,

        "Training Start": train.index[0],

        "Training End": train.index[-1],

        "Expected Returns": mu,

        "Historical": historical_cov,

        "ML": ml_cov

    }


print("Monthly Risk Estimates:", len(estimates))

print("Risk Estimation Validation Passed!")

print("Look-Ahead Timing Validation Passed!")


# Traditional mean-variance optimisation

def traditional_mvo(mu, covariance):

    n = len(mu)

    result = minimize(

        lambda w:
            RISK_AVERSION / 2
            * w @ covariance @ w
            - mu @ w,

        np.ones(n) / n,

        jac=lambda w:
            RISK_AVERSION * covariance @ w
            - mu,

        method="SLSQP",

        bounds=[
            (MIN_WEIGHT, MAX_WEIGHT)
        ] * n,

        constraints=[{
            "type": "eq",

            "fun": lambda w: w.sum() - 1,

            "jac": lambda w: np.ones(n)
        }],

        options={
            "ftol": 1e-12,
            "maxiter": 500
        }
    )

    if not result.success:

        raise RuntimeError(result.message)

    return result.x


# Walk-forward simulation

def simulate(strategy, risk_type, joint):

    units = None

    wealth_values = []

    trade_log = []

    total_fees = 0.0

    total_traded = 0.0

    trade_events = 0

    for date, row in test_prices.iterrows():

        current_prices = row.to_numpy()

        if units is None:

            holdings = np.full(
                len(assets),
                INITIAL_INVESTMENT / len(assets)
            )

        else:

            holdings = units * current_prices


        if date in estimates:

            estimate = estimates[date]

            mu = estimate["Expected Returns"]

            covariance = estimate[risk_type]

            gross_wealth = holdings.sum()

            current_weights = (
                holdings / gross_wealth
            )

            if strategy == "Equal Weight":

                target = np.ones(
                    len(assets)
                ) / len(assets)

            else:

                target = traditional_mvo(
                    mu,
                    covariance
                )


            if units is None:

                final = (
                    INITIAL_INVESTMENT * target
                )

                buy = 0.0
                sell = 0.0
                fee = 0.0


            elif joint:

                final, buy, sell, fee, objective = (
                    optimize_joint_portfolio(
                        holdings,
                        mu,
                        covariance
                    )
                )

                reference, _, _, reference_fee = (
                    rebalance_after_cost(
                        holdings,
                        target
                    )
                )

                x = reference / gross_wealth

                reference_objective = (
                    RISK_AVERSION / 2
                    * x @ covariance @ x
                    - mu @ x
                    + reference_fee / gross_wealth
                )

                assert (
                    objective
                    <= reference_objective + 1e-8
                ), f"Objective mismatch: {date}"


            else:

                final, buy, sell, fee = (
                    rebalance_after_cost(
                        holdings,
                        target
                    )
                )


            assert np.isclose(
                final.sum() + fee,
                gross_wealth,
                rtol=0,
                atol=1e-6
            )

            holdings = final

            units = holdings / current_prices

            actual_weights = (
                holdings / holdings.sum()
            )

            assert np.isclose(
                actual_weights.sum(),
                1
            )

            assert np.all(
                actual_weights >= MIN_WEIGHT - 1e-7
            )

            assert np.all(
                actual_weights <= MAX_WEIGHT + 1e-7
            )

            total_fees += fee

            total_traded += buy + sell

            if buy + sell > 1e-6:

                trade_events += 1


            log = {

                "Strategy": strategy,

                "Execution Date": date,

                "Decision Date":
                    estimate["Decision Date"],

                "Training Start":
                    estimate["Training Start"],

                "Training End":
                    estimate["Training End"],

                "Pre-Trade Wealth": gross_wealth,

                "Post-Trade Wealth": holdings.sum(),

                "Buy Value": buy,

                "Sell Value": sell,

                "Transaction Fee": fee

            }

            log.update(
                dict(zip(assets, actual_weights))
            )

            trade_log.append(log)


        wealth_values.append(
            holdings.sum()
        )


    wealth = pd.Series(
        wealth_values,
        index=test_prices.index,
        name=strategy
    )

    assert np.isclose(
        wealth.iloc[0],
        INITIAL_INVESTMENT
    )

    assert np.all(wealth > 0)

    r = wealth.pct_change(fill_method=None)

    r = r.loc[
        r.index.intersection(returns.index)
    ].dropna()

    years = (
        wealth.index[-1]
        - wealth.index[0]
    ).days / 365.25

    volatility = (
        r.std() * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        r.mean() * TRADING_DAYS
        - RISK_FREE_RATE
    ) / volatility

    drawdown = (
        wealth / wealth.cummax() - 1
    )

    result = {

        "Strategy": strategy,

        "Final Wealth": wealth.iloc[-1],

        "Total Return (%)": (
            wealth.iloc[-1]
            / INITIAL_INVESTMENT - 1
        ) * 100,

        "CAGR (%)": (
            (
                wealth.iloc[-1]
                / INITIAL_INVESTMENT
            ) ** (1 / years) - 1
        ) * 100,

        "Volatility (%)": volatility * 100,

        "Sharpe Ratio": sharpe,

        "Max Drawdown (%)":
            -drawdown.min() * 100,

        "Transaction Fees": total_fees,

        "Total Traded Value": total_traded,

        "Trade Events": trade_events

    }

    return wealth, result, trade_log


configurations = [

    ("Equal Weight", "Historical", False),

    ("Historical MVO", "Historical", False),

    ("Historical Joint", "Historical", True),

    ("ML MVO", "ML", False),

    ("ML Joint", "ML", True)

]

wealth_list = []

results = []

trade_logs = []

for strategy, risk_type, joint in configurations:

    print("\nSimulating:", strategy)

    wealth, result, logs = simulate(
        strategy,
        risk_type,
        joint
    )

    wealth_list.append(wealth)

    results.append(result)

    trade_logs.extend(logs)

    print(strategy, "Completed!")


results_df = pd.DataFrame(results)

wealth_df = pd.concat(
    wealth_list,
    axis=1
)

trade_df = pd.DataFrame(trade_logs)


print("\n--- Joint Walk-Forward Performance ---")

print(
    results_df.round(3).to_string(index=False)
)


equal_wealth = results_df.loc[
    results_df["Strategy"] == "Equal Weight",
    "Final Wealth"
].iloc[0]

assert np.isclose(
    equal_wealth,
    144731.245,
    rtol=0,
    atol=0.02
)

print("\nEqual Weight Baseline Validation Passed!")

assert len(trade_df) == (
    len(allocation_dates)
    * len(configurations)
)

assert (
    trade_df["Decision Date"]
    < trade_df["Execution Date"]
).all()


print("Joint Objective Validation Passed!")

print("Portfolio Accounting Validation Passed!")


results_df.to_csv(
    DATA_DIR / "joint_walkforward_results.csv",
    index=False
)

wealth_df.to_csv(
    DATA_DIR / "joint_walkforward_wealth.csv"
)

trade_df.to_csv(
    DATA_DIR / "joint_walkforward_trade_log.csv",
    index=False
)


print("\nJoint walk-forward results saved successfully!")


fig = px.line(
    wealth_df,
    title="Joint Portfolio Optimisation Backtesting",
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
    color="Strategy",
    title="Joint Optimisation Sharpe Ratio Comparison",
    text_auto=".3f"
)

fig.show()


fig = px.bar(
    results_df,
    x="Strategy",
    y="Transaction Fees",
    color="Strategy",
    title="Joint Optimisation Transaction Costs",
    text_auto=".2f"
)

fig.show()