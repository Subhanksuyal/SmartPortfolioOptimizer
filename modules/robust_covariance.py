import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.covariance import LedoitWolf

from config import ETFS, TRADING_DAYS


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

portfolio_returns = returns[list(ETFS)]

split_date = pd.Timestamp("2024-01-01")

train_returns = portfolio_returns.loc[
    portfolio_returns.index < split_date
]

test_returns = portfolio_returns.loc[
    portfolio_returns.index >= split_date
]

assert np.isfinite(
    train_returns.to_numpy()
).all()

assert len(train_returns) > 1


print("Training Shape:", train_returns.shape)

print("Testing Shape:", test_returns.shape)


# Classical sample covariance

sample_covariance = (
    train_returns.cov() * TRADING_DAYS
)

print("\n--- Sample Annual Covariance ---")

print(sample_covariance.round(6))


# Ledoit-Wolf covariance estimation

lw_model = LedoitWolf()

lw_model.fit(
    train_returns.to_numpy()
)

lw_covariance = pd.DataFrame(
    lw_model.covariance_ * TRADING_DAYS,
    index=train_returns.columns,
    columns=train_returns.columns
)

print("\n--- Ledoit-Wolf Annual Covariance ---")

print(lw_covariance.round(6))


print("\nShrinkage Intensity:",
      round(lw_model.shrinkage_, 6))

print("Shrinkage Percentage:",
      round(lw_model.shrinkage_ * 100, 2))


# Matrix condition number

sample_condition = np.linalg.cond(
    sample_covariance.to_numpy()
)

lw_condition = np.linalg.cond(
    lw_covariance.to_numpy()
)

print("\n--- Covariance Conditioning ---")

print("Sample Condition Number:",
      round(sample_condition, 4))

print("Ledoit-Wolf Condition Number:",
      round(lw_condition, 4))


# Eigenvalues

sample_eigenvalues = np.linalg.eigvalsh(
    sample_covariance.to_numpy()
)

lw_eigenvalues = np.linalg.eigvalsh(
    lw_covariance.to_numpy()
)

print("\nSample Eigenvalues:")

print(sample_eigenvalues.round(6))

print("\nLedoit-Wolf Eigenvalues:")

print(lw_eigenvalues.round(6))


# Covariance validation

for covariance in [
    sample_covariance,
    lw_covariance
]:

    matrix = covariance.to_numpy()

    assert np.isfinite(matrix).all()

    assert np.allclose(
        matrix,
        matrix.T
    )

    assert np.all(
        np.linalg.eigvalsh(matrix) >= -1e-10
    )

assert 0 <= lw_model.shrinkage_ <= 1


# Validate shrinkage formula

empirical_covariance = np.cov(
    train_returns.to_numpy(),
    rowvar=False,
    ddof=0
)

average_variance = (
    np.trace(empirical_covariance) /
    len(train_returns.columns)
)

delta = lw_model.shrinkage_

reconstructed_covariance = (
    (1 - delta) * empirical_covariance
    + delta * average_variance *
    np.eye(len(train_returns.columns))
)

assert np.allclose(
    reconstructed_covariance,
    lw_model.covariance_
)


# Save covariance results

sample_covariance.to_csv(
    DATA_DIR / "sample_covariance.csv"
)

lw_covariance.to_csv(
    DATA_DIR / "ledoit_wolf_covariance.csv"
)

print("\nCovariance Validation Passed!")

print("Covariance matrices saved successfully!")

# Classical vs Robust Portfolio Optimisation

from scipy.optimize import minimize
from config import RISK_FREE_RATE

expected_returns = (
    train_returns.mean() * TRADING_DAYS
)

mu = expected_returns.to_numpy()

n_assets = len(expected_returns)

initial_weights = np.ones(n_assets) / n_assets

bounds = [(0, 1)] * n_assets

constraints = {
    "type": "eq",
    "fun": lambda w: w.sum() - 1
}


def optimize_portfolio(covariance, strategy):

    cov = covariance.to_numpy()

    def objective(w):

        variance = w @ cov @ w

        if strategy == "Minimum Variance":

            return variance

        elif strategy == "Maximum Sharpe":

            volatility = np.sqrt(variance)

            if volatility <= 1e-12:
                return 1e10

            annual_return = w @ mu

            sharpe = (
                annual_return - RISK_FREE_RATE
            ) / volatility

            return -sharpe

        else:
            raise ValueError("Invalid strategy")

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "ftol": 1e-12,
            "maxiter": 1000
        }
    )

    if not result.success:

        raise RuntimeError(result.message)

    weights = result.x

    assert np.isclose(weights.sum(), 1)

    assert np.all(weights >= -1e-8)

    assert np.all(weights <= 1 + 1e-8)

    return weights


covariance_models = {
    "Sample": sample_covariance,
    "Ledoit-Wolf": lw_covariance
}

strategies = [
    "Minimum Variance",
    "Maximum Sharpe"
]

robust_weights = {}

results = []

for model_name, covariance in covariance_models.items():

    for strategy in strategies:

        weights = optimize_portfolio(
            covariance,
            strategy
        )

        name = f"{model_name} {strategy}"

        annual_return = weights @ mu

        annual_volatility = np.sqrt(
            weights @ covariance.to_numpy() @ weights
        )

        sharpe = (
            annual_return - RISK_FREE_RATE
        ) / annual_volatility

        robust_weights[name] = weights

        results.append({
            "Strategy": name,
            "Expected Return (%)": annual_return * 100,
            "Estimated Volatility (%)": annual_volatility * 100,
            "Estimated Sharpe Ratio": sharpe
        })


# Portfolio allocation comparison

robust_weights_df = pd.DataFrame(
    robust_weights,
    index=train_returns.columns
)

robust_weights_df.index.name = "Asset"

print("\n--- Covariance Portfolio Allocation (%) ---")

print(
    (robust_weights_df * 100).round(2)
)


# Training performance comparison

robust_comparison = pd.DataFrame(results)

print("\n--- Estimated Risk-Return Comparison ---")

print(
    robust_comparison.round(3).to_string(index=False)
)


# Validate original sample portfolio weights

original_weights = pd.read_csv(
    DATA_DIR / "portfolio_weights.csv",
    index_col="Asset"
)

for strategy in strategies:

    previous = original_weights.loc[
        train_returns.columns, strategy
    ].to_numpy()

    current = robust_weights_df[
        f"Sample {strategy}"
    ].to_numpy()

    assert np.allclose(
        previous,
        current,
        rtol=0,
        atol=1e-4
    )


# Allocation sensitivity

print("\n--- Allocation Changes ---")

for strategy in strategies:

    classical = robust_weights_df[
        f"Sample {strategy}"
    ]

    robust = robust_weights_df[
        f"Ledoit-Wolf {strategy}"
    ]

    allocation_change = (
        np.abs(classical - robust).sum() / 2
    ) * 100

    print(
        strategy,
        "Weight Change (%):",
        round(allocation_change, 3)
    )


# Save results

robust_weights_df.to_csv(
    DATA_DIR / "robust_portfolio_weights.csv"
)

robust_comparison.to_csv(
    DATA_DIR / "robust_strategy_comparison.csv",
    index=False
)

print("\nRobust Optimisation Validation Passed!")

print("Robust optimisation results saved successfully!")

# Robust Portfolio Out-of-Sample Backtesting

import plotly.express as px

prices = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

test_prices = prices.loc[
    prices.index >= split_date,
    list(ETFS)
]

INITIAL_INVESTMENT = 100000

evaluation_weights = robust_weights_df.copy()

evaluation_weights["Equal Weight"] = (
    1 / len(evaluation_weights)
)

evaluation_weights = evaluation_weights.loc[
    test_prices.columns
]

assert np.allclose(
    evaluation_weights.sum(axis=0),
    1
)


# Calculate historical portfolio wealth

price_relatives = (
    test_prices / test_prices.iloc[0]
)

robust_wealth = (
    price_relatives.dot(evaluation_weights)
    * INITIAL_INVESTMENT
)

assert np.allclose(
    robust_wealth.iloc[0],
    INITIAL_INVESTMENT
)


# Realised daily returns

realised_returns = robust_wealth.pct_change(
    fill_method=None
)

realised_returns = realised_returns.loc[
    realised_returns.index.intersection(
        test_returns.index
    )
].dropna()

print("\nEvaluation Return Observations:",
      len(realised_returns))


# Testing period duration

years = (
    robust_wealth.index[-1] -
    robust_wealth.index[0]
).days / 365.25


# Calculate out-of-sample performance

backtest_results = []

for strategy in robust_wealth.columns:

    wealth = robust_wealth[strategy]

    daily_returns = realised_returns[strategy]

    total_return = (
        wealth.iloc[-1] /
        wealth.iloc[0] - 1
    )

    cagr = (
        wealth.iloc[-1] /
        wealth.iloc[0]
    ) ** (1 / years) - 1

    annual_return = (
        daily_returns.mean() * TRADING_DAYS
    )

    volatility = (
        daily_returns.std() *
        np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        (annual_return - RISK_FREE_RATE) /
        volatility
    ) if volatility > 1e-12 else np.nan

    drawdown = (
        wealth / wealth.cummax() - 1
    )

    max_drawdown = -drawdown.min()

    backtest_results.append({

        "Strategy": strategy,

        "Final Wealth": wealth.iloc[-1],

        "Total Return (%)": total_return * 100,

        "CAGR (%)": cagr * 100,

        "Volatility (%)": volatility * 100,

        "Sharpe Ratio": sharpe,

        "Max Drawdown (%)": max_drawdown * 100

    })

robust_backtest_df = pd.DataFrame(
    backtest_results
)

print("\n--- Out-of-Sample Covariance Comparison ---")

print(
    robust_backtest_df.round(3).to_string(index=False)
)


# Performance comparison visualisation

fig = px.line(
    robust_wealth,
    title="Sample vs Ledoit-Wolf Portfolio Backtesting",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy",
        "Date": "Date"
    }
)

fig.update_traces(
    line=dict(
        dash="dash",
        color="black"
    ),
    selector=dict(name="Equal Weight")
)

fig.show()


# Realised Sharpe ratio comparison

sharpe_fig = px.bar(
    robust_backtest_df,
    x="Strategy",
    y="Sharpe Ratio",
    color="Strategy",
    text_auto=".3f",
    title="Out-of-Sample Sharpe Ratio Comparison"
)

sharpe_fig.update_layout(
    showlegend=False
)

sharpe_fig.show()


# Validation

assert np.isfinite(
    robust_wealth.to_numpy()
).all()

assert np.allclose(
    robust_wealth.iloc[0],
    INITIAL_INVESTMENT
)

assert train_returns.index.max() < (
    test_prices.index.min()
)


# Save results

robust_backtest_df.to_csv(
    DATA_DIR / "robust_backtest_results.csv",
    index=False
)

robust_wealth.to_csv(
    DATA_DIR / "robust_backtest_wealth.csv",
    index_label="Date"
)

print("\nRobust Backtesting Validation Passed!")

print("Robust backtesting results saved successfully!")