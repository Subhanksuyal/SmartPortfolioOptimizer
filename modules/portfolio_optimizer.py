import pandas as pd
import numpy as np
from pathlib import Path
from config import ETFS, TRADING_DAYS
from scipy.optimize import minimize
from config import RISK_FREE_RATE
import plotly.express as px

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

portfolio_returns = returns[ETFS]

split_date = pd.Timestamp("2024-01-01")

train_returns = portfolio_returns.loc[
    portfolio_returns.index < split_date
]

test_returns = portfolio_returns.loc[
    portfolio_returns.index >= split_date
]

print("Training shape:", train_returns.shape)
print("Testing shape:", test_returns.shape)

print("\nTraining Period:")
print(train_returns.index.min())
print(train_returns.index.max())

print("\nTesting Period:")
print(test_returns.index.min())
print(test_returns.index.max())

expected_returns = (
    train_returns.mean() * TRADING_DAYS
)

covariance_matrix = (
    train_returns.cov() * TRADING_DAYS
)

print("\nExpected Annual Returns (%):")
print((expected_returns * 100).round(2))

print("\nAnnual Covariance Matrix:")
print(covariance_matrix.round(6))

def calculate_portfolio_metrics(weights, mean_returns, cov_matrix):

    weights = np.asarray(weights)

    annual_return = weights @ mean_returns.to_numpy()

    annual_volatility = np.sqrt(
        weights @ cov_matrix.to_numpy() @ weights
    )

    return annual_return, annual_volatility


n_assets = len(expected_returns)

equal_weights = np.ones(n_assets) / n_assets

eq_return, eq_risk = calculate_portfolio_metrics(
    equal_weights,
    expected_returns,
    covariance_matrix
)

print("\n--- Equal Weight Portfolio ---")

print(pd.Series(
    equal_weights * 100,
    index=expected_returns.index
).round(2))

print("Total Allocation:", equal_weights.sum() * 100)

print("Expected Return (%):", round(eq_return * 100, 2))

print("Annual Volatility (%):", round(eq_risk * 100, 2))


def portfolio_variance(weights, cov_matrix):

    return weights @ cov_matrix.to_numpy() @ weights


constraints = {
    "type": "eq",
    "fun": lambda weights: np.sum(weights) - 1
}

bounds = [(0, 1)] * n_assets


mv_result = minimize(
    portfolio_variance,
    equal_weights,
    args=(covariance_matrix,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 1000}
)

if not mv_result.success:
    raise RuntimeError(mv_result.message)

mv_weights = mv_result.x

mv_return, mv_risk = calculate_portfolio_metrics(
    mv_weights,
    expected_returns,
    covariance_matrix
)

print("\n--- Minimum Variance Portfolio ---")
print("Optimization Successful:", mv_result.success)

print(pd.Series(
    mv_weights * 100,
    index=expected_returns.index
).round(2))

print("Total Allocation:", round(mv_weights.sum() * 100, 2))

print("Expected Return (%):", round(mv_return * 100, 2))

print("Annual Volatility (%):", round(mv_risk * 100, 2))

def negative_sharpe(
    weights,
    mean_returns,
    cov_matrix,
    risk_free_rate
):

    annual_return, annual_risk = calculate_portfolio_metrics(
        weights,
        mean_returns,
        cov_matrix
    )

    if annual_risk <= 1e-12:
        return 1e10

    sharpe = (
        annual_return - risk_free_rate
    ) / annual_risk

    return -sharpe


ms_result = minimize(
    negative_sharpe,
    equal_weights,
    args=(
        expected_returns,
        covariance_matrix,
        RISK_FREE_RATE
    ),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 1000}
)

if not ms_result.success:
    raise RuntimeError(ms_result.message)

ms_weights = ms_result.x

ms_return, ms_risk = calculate_portfolio_metrics(
    ms_weights,
    expected_returns,
    covariance_matrix
)

ms_sharpe = (ms_return - RISK_FREE_RATE) / ms_risk

print("\n--- Maximum Sharpe Portfolio ---")
print("Optimization Successful:", ms_result.success)

print(pd.Series(
    ms_weights * 100,
    index=expected_returns.index
).round(2))

print("Total Allocation:", round(ms_weights.sum() * 100, 2))
print("Expected Return (%):", round(ms_return * 100, 2))
print("Annual Volatility (%):", round(ms_risk * 100, 2))
print("Sharpe Ratio:", round(ms_sharpe, 3))

def risk_contributions(weights, cov_matrix):

    cov = cov_matrix.to_numpy()

    variance = weights @ cov @ weights

    contributions = (
        weights * (cov @ weights)
    ) / variance

    return contributions


def risk_parity_objective(weights, cov_matrix):

    contributions = risk_contributions(
        weights,
        cov_matrix
    )

    target = 1 / len(weights)

    return np.sum((contributions - target) ** 2)


rp_result = minimize(
    risk_parity_objective,
    equal_weights,
    args=(covariance_matrix,),
    method="SLSQP",
    bounds=[(1e-8, 1)] * n_assets,
    constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 1000}
)

if not rp_result.success:
    raise RuntimeError(rp_result.message)

rp_weights = rp_result.x

rp_contributions = risk_contributions(
    rp_weights,
    covariance_matrix
)

rp_return, rp_risk = calculate_portfolio_metrics(
    rp_weights,
    expected_returns,
    covariance_matrix
)

rp_sharpe = (rp_return - RISK_FREE_RATE) / rp_risk

print("\n--- Risk Parity Portfolio ---")
print("Optimization Successful:", rp_result.success)

print(pd.Series(
    rp_weights * 100,
    index=expected_returns.index
).round(2))

print("\nRisk Contribution (%):")

print(pd.Series(
    rp_contributions * 100,
    index=expected_returns.index
).round(2))

print("Risk Balanced:",
      np.allclose(rp_contributions, 1/n_assets, atol=1e-4))

print("Total Allocation:", round(rp_weights.sum() * 100, 2))
print("Expected Return (%):", round(rp_return * 100, 2))
print("Annual Volatility (%):", round(rp_risk * 100, 2))
print("Sharpe Ratio:", round(rp_sharpe, 3))

rng = np.random.default_rng(42)

n_portfolios = 10000

random_weights = rng.dirichlet(
    np.ones(n_assets),
    size=n_portfolios
)

simulated_returns = (
    random_weights @ expected_returns.to_numpy()
)

simulated_variances = np.einsum(
    "ij,jk,ik->i",
    random_weights,
    covariance_matrix.to_numpy(),
    random_weights
)

simulated_risks = np.sqrt(simulated_variances)

simulated_sharpe = (
    simulated_returns - RISK_FREE_RATE
) / simulated_risks

simulation_df = pd.DataFrame({
    "Return (%)": simulated_returns * 100,
    "Volatility (%)": simulated_risks * 100,
    "Sharpe Ratio": simulated_sharpe
})

print("\nSimulated Portfolios:", len(simulation_df))
print(simulation_df.head())


# Monte Carlo Validation

print("\n--- Monte Carlo Validation ---")

print("Weights sum to 1:",
      np.allclose(random_weights.sum(axis=1), 1))

print("Non-negative weights:",
      np.all(random_weights >= 0))

print("All results finite:",
      np.isfinite(simulation_df.to_numpy()).all())

print("Minimum Variance correct:",
      simulated_risks.min() >= mv_risk - 1e-6)

print("Maximum Sharpe correct:",
      simulated_sharpe.max() <= ms_sharpe + 1e-6)

print("Return range valid:",
      simulated_returns.min() >= expected_returns.min() - 1e-6
      and simulated_returns.max() <= expected_returns.max() + 1e-6)


# Efficient Frontier

target_returns = np.linspace(
    mv_return,
    expected_returns.max(),
    60
)

frontier_risks = []
frontier_returns = []

max_return_weights = np.zeros(n_assets)

max_return_weights[
    np.argmax(expected_returns.to_numpy())
] = 1

mu = expected_returns.to_numpy()
cov = covariance_matrix.to_numpy()

for i, target in enumerate(target_returns):

    if i == 0:
        weights = mv_weights.copy()

    elif i == len(target_returns) - 1:
        weights = max_return_weights.copy()

    else:
        frontier_constraints = [
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w)
            },
            {
                "type": "eq",
                "fun": lambda w, t=target: w @ mu - t,
                "jac": lambda w: mu
            }
        ]

        fraction = (
            (target - mv_return) /
            (expected_returns.max() - mv_return)
        )

        start_weights = (
            (1 - fraction) * mv_weights
            + fraction * max_return_weights
        )

        result = minimize(
            portfolio_variance,
            start_weights,
            args=(covariance_matrix,),
            jac=lambda w, _: 2 * cov @ w,
            method="SLSQP",
            bounds=bounds,
            constraints=frontier_constraints,
            options={
                "ftol": 1e-10,
                "maxiter": 1000
            }
        )

        if not result.success:
            raise RuntimeError(
                f"Target {target * 100:.4f}%: "
                f"{result.message}"
            )

        weights = result.x

    ret, risk = calculate_portfolio_metrics(
        weights,
        expected_returns,
        covariance_matrix
    )

    assert np.isclose(ret, target, atol=1e-7)
    assert np.isclose(weights.sum(), 1)
    assert np.all(weights >= -1e-8)

    frontier_returns.append(ret * 100)
    frontier_risks.append(risk * 100)

print("\nEfficient Frontier Points:",
      len(frontier_returns))


# Combined Visualization

fig = px.scatter(
    simulation_df,
    x="Volatility (%)",
    y="Return (%)",
    color="Sharpe Ratio",
    color_continuous_scale="Viridis",
    render_mode="webgl",
    title="Markowitz Efficient Frontier"
)

fig.add_scattergl(
    x=frontier_risks,
    y=frontier_returns,
    mode="lines",
    name="Efficient Frontier",
    line=dict(color="red", width=3)
)

strategies = {
    "Equal Weight": (eq_risk, eq_return),
    "Minimum Variance": (mv_risk, mv_return),
    "Maximum Sharpe": (ms_risk, ms_return),
    "Risk Parity": (rp_risk, rp_return)
}

for name, (risk, ret) in strategies.items():

    fig.add_scattergl(
        x=[risk * 100],
        y=[ret * 100],
        mode="markers",
        name=name,
        marker=dict(
            size=16,
            symbol="star",
            line=dict(color="black", width=1)
        )
    )

allocation_df = pd.DataFrame({
    "Equal Weight": equal_weights,
    "Minimum Variance": mv_weights,
    "Maximum Sharpe": ms_weights,
    "Risk Parity": rp_weights
}, index=expected_returns.index)

allocation_df.index.name = "Asset"

print("\n--- Portfolio Allocation (%) ---")
print((allocation_df * 100).round(2))

comparison = []

for name, weights in allocation_df.items():

    ret, risk = calculate_portfolio_metrics(
        weights.to_numpy(),
        expected_returns,
        covariance_matrix
    )

    comparison.append({
        "Strategy": name,
        "Expected Return (%)": ret * 100,
        "Annual Volatility (%)": risk * 100,
        "Sharpe Ratio": (
            ret - RISK_FREE_RATE
        ) / risk
    })

comparison_df = pd.DataFrame(comparison)

print("\n--- Strategy Comparison ---")
print(comparison_df.round(3))

assert np.allclose(allocation_df.sum(axis=0), 1)
assert (allocation_df >= -1e-8).all().all()

assert np.isfinite(comparison_df.iloc[:, 1:]).all().all()

assert len(frontier_returns) == 60
assert np.all(np.diff(frontier_returns) >= -1e-6)
assert np.all(np.diff(frontier_risks) >= -1e-6)

print("\nOptimizer Validation Passed")

allocation_df.to_csv(
    DATA_DIR / "portfolio_weights.csv"
)

comparison_df.to_csv(
    DATA_DIR / "strategy_comparison.csv",
    index=False
)

frontier_df = pd.DataFrame({
    "Return (%)": frontier_returns,
    "Volatility (%)": frontier_risks
})

frontier_df.to_csv(
    DATA_DIR / "efficient_frontier.csv",
    index=False
)

print("Optimization results saved successfully!")


fig.update_layout(
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0
    ),
    margin=dict(t=150)
)

fig.show()