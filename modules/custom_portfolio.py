import numpy as np
import pandas as pd

from pathlib import Path
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from config import TRADING_DAYS, RISK_FREE_RATE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STRATEGIES = [
    "Equal Weight",
    "Minimum Variance",
    "Maximum Sharpe",
    "Risk Parity"
]


def get_available_assets():

    returns = pd.read_csv(
        DATA_DIR / "all_daily_returns.csv",
        nrows=0,
        index_col="Date"
    )

    return [
        asset
        for asset in returns.columns
        if asset != "^NSEI"
    ]


def optimize_custom_portfolio(
    selected_assets,
    investment_amount=100000,
    strategy="Maximum Sharpe",
    lookback=252,
    max_weight=0.70
):

    available_assets = get_available_assets()

    selected_assets = list(selected_assets)

    n = len(selected_assets)

    if n < 2:

        raise ValueError(
            "Select at least two assets."
        )

    if len(set(selected_assets)) != n:

        raise ValueError(
            "Duplicate assets are not allowed."
        )

    if not all(
        asset in available_assets
        for asset in selected_assets
    ):

        raise ValueError(
            "Invalid asset selection."
        )

    if (
        not np.isfinite(investment_amount)
        or investment_amount <= 0
    ):

        raise ValueError(
            "Investment must be positive."
        )

    if not 1 / n <= max_weight <= 1:

        raise ValueError(
            "Maximum weight is infeasible "
            "for the selected number of assets."
        )

    if strategy not in STRATEGIES:

        raise ValueError(
            "Invalid strategy."
        )

    if lookback < 60:

        raise ValueError(
            "Use at least 60 return observations."
        )


    returns = pd.read_csv(
        DATA_DIR / "all_daily_returns.csv",
        index_col="Date",
        parse_dates=True
    ).sort_index()

    train = returns[
        selected_assets
    ].dropna().tail(lookback)

    if len(train) < lookback:

        raise ValueError(
            "Insufficient historical observations."
        )


    expected_returns = (
        train.mean().to_numpy()
        * TRADING_DAYS
    )

    covariance = (
        LedoitWolf().fit(train).covariance_
        * TRADING_DAYS
    )

    equal_weights = np.ones(n) / n


    def portfolio_variance(w):

        return w @ covariance @ w


    def portfolio_return(w):

        return w @ expected_returns


    def portfolio_sharpe(w):

        volatility = np.sqrt(
            portfolio_variance(w)
        )

        if volatility <= 1e-12:

            return -1e6

        return (
            portfolio_return(w)
            - RISK_FREE_RATE
        ) / volatility


    def risk_contribution(w):

        variance = portfolio_variance(w)

        if variance <= 1e-12:

            raise ValueError(
                "Portfolio variance is too small."
            )

        return (
            w * (covariance @ w)
        ) / variance


    def risk_parity_loss(w):

        contribution = risk_contribution(w)

        return np.sum(
            (contribution - 1 / n) ** 2
        )


    if (
        strategy == "Equal Weight"
        or np.isclose(max_weight * n, 1)
    ):

        weights = equal_weights.copy()

    else:

        objectives = {

            "Minimum Variance":
                portfolio_variance,

            "Maximum Sharpe":
                lambda w: -portfolio_sharpe(w),

            "Risk Parity":
                risk_parity_loss

        }

        objective = objectives[strategy]

        constraints = [{
            "type": "eq",
            "fun": lambda w: w.sum() - 1
        }]

        bounds = [
            (0, max_weight)
        ] * n

        starting_points = [
            equal_weights.copy()
        ]

        # Different feasible starting allocations

        for i in range(n):

            start = np.zeros(n)

            remaining = 1.0

            for j in range(n):

                index = (i + j) % n

                allocation = min(
                    max_weight,
                    remaining
                )

                start[index] = allocation

                remaining -= allocation

                if remaining <= 1e-12:

                    break

            starting_points.append(start)


        candidates = []

        for start in starting_points:

            result = minimize(
                objective,
                start,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={
                    "maxiter": 500,
                    "ftol": 1e-12
                }
            )

            if result.success:

                candidate = result.x

                if (
                    np.isclose(candidate.sum(), 1)
                    and np.all(candidate >= -1e-8)
                    and np.all(
                        candidate <= max_weight + 1e-8
                    )
                ):

                    candidates.append(candidate)


        if not candidates:

            raise RuntimeError(
                "Portfolio optimisation failed."
            )

        candidates.append(equal_weights)

        weights = min(
            candidates,
            key=objective
        )


    assert np.isclose(weights.sum(), 1)

    assert np.all(weights >= -1e-8)

    assert np.all(
        weights <= max_weight + 1e-8
    )

    allocated_amount = (
        weights * investment_amount
    )

    contributions = risk_contribution(weights)

    allocation = pd.DataFrame({

        "Asset": selected_assets,

        "Weight (%)": weights * 100,

        "Allocated Amount (INR)":
            allocated_amount,

        "Risk Contribution (%)":
            contributions * 100

    })

    summary = {

        "Strategy": strategy,

        "Assets": n,

        "Estimation Date": train.index[-1],

        "Training Observations": len(train),

        "Investment": investment_amount,

        "Expected Annual Return (%)":
            portfolio_return(weights) * 100,

        "Estimated Annual Volatility (%)":
            np.sqrt(
                portfolio_variance(weights)
            ) * 100,

        "Estimated Sharpe Ratio":
            portfolio_sharpe(weights),

        "Risk Budget Error":
            risk_parity_loss(weights)

    }

    assert np.isclose(
        allocated_amount.sum(),
        investment_amount
    )

    assert np.isclose(
        contributions.sum(),
        1
    )

    return allocation, summary


if __name__ == "__main__":

    selected_assets = [

        "RELIANCE.NS",

        "TCS.NS",

        "NIFTYBEES.NS",

        "GOLDBEES.NS",

        "GILT5YBEES.NS"

    ]

    print("\n--- Available Assets ---")

    print(get_available_assets())

    results = []

    for strategy in STRATEGIES:

        allocation, summary = (
            optimize_custom_portfolio(
                selected_assets,
                investment_amount=100000,
                strategy=strategy,
                max_weight=0.40
            )
        )

        print(f"\n--- {strategy} ---")

        print(
            allocation.round(3)
            .to_string(index=False)
        )

        results.append(summary)

        print("Allocation Validation Passed!")


    print("\n--- Custom Portfolio Comparison ---")

    results_df = pd.DataFrame(results)

    print(
        results_df.to_string(index=False)
    )


    # Test all available investable assets

    all_assets = get_available_assets()

    allocation, summary = (
        optimize_custom_portfolio(
            all_assets,
            investment_amount=100000,
            strategy="Minimum Variance",
            max_weight=0.40
        )
    )

    print("\n--- All Assets Validation ---")

    print("Total Assets:", len(all_assets))

    print(
        "Total Allocated:",
        round(
            allocation[
                "Allocated Amount (INR)"
            ].sum(),
            2
        )
    )

    print("\nDynamic Portfolio Optimisation Passed!")