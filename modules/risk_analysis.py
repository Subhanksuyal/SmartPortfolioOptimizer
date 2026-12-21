import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from config import TRADING_DAYS, RISK_FREE_RATE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

wealth = pd.read_csv(
    DATA_DIR / "adaptive_backtest_wealth.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

valid_dates = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).index

benchmark_prices = benchmark["^NSEI"].reindex(
    wealth.index
)

assert benchmark_prices.notna().all()

benchmark_wealth = (
    benchmark_prices
    / benchmark_prices.iloc[0]
    * 100000
)

benchmark_name = "NIFTY 50 (Price Index)"

wealth[benchmark_name] = benchmark_wealth

daily_returns = wealth.pct_change(
    fill_method=None
)

daily_returns = daily_returns.loc[
    daily_returns.index.intersection(valid_dates)
].dropna()

benchmark_returns = daily_returns[benchmark_name]

results = []

for strategy in wealth.columns:

    r = daily_returns[strategy]

    portfolio_wealth = wealth[strategy]

    losses = -r

    var_95 = losses.quantile(0.95)

    var_99 = losses.quantile(0.99)

    cvar_95 = losses.loc[
        losses >= var_95
    ].mean()

    cvar_99 = losses.loc[
        losses >= var_99
    ].mean()

    excess_returns = (
        r - RISK_FREE_RATE / TRADING_DAYS
    )

    downside_returns = np.minimum(
        excess_returns,
        0
    )

    downside_deviation = (
        np.sqrt(np.mean(downside_returns ** 2))
        * np.sqrt(TRADING_DAYS)
    )

    annual_excess_return = (
        excess_returns.mean() * TRADING_DAYS
    )

    sortino = (
        annual_excess_return
        / downside_deviation
        if downside_deviation > 0
        else np.nan
    )

    beta = (
        r.cov(benchmark_returns)
        / benchmark_returns.var()
    )

    correlation = r.corr(benchmark_returns)

    active_returns = r - benchmark_returns

    tracking_error = (
        active_returns.std()
        * np.sqrt(TRADING_DAYS)
    )

    information_ratio = (
        active_returns.mean() * TRADING_DAYS
        / tracking_error
        if tracking_error > 1e-12
        else np.nan
    )

    drawdown = (
        portfolio_wealth
        / portfolio_wealth.cummax()
        - 1
    )

    max_drawdown = -drawdown.min()

    assert cvar_95 >= var_95 - 1e-12

    assert cvar_99 >= var_99 - 1e-12

    results.append({

        "Strategy": strategy,

        "VaR 95 (%)": var_95 * 100,

        "CVaR 95 (%)": cvar_95 * 100,

        "VaR 99 (%)": var_99 * 100,

        "CVaR 99 (%)": cvar_99 * 100,

        "Sortino Ratio": sortino,

        "Beta": beta,

        "Benchmark Correlation": correlation,

        "Tracking Error (%)":
            tracking_error * 100,

        "Information Ratio":
            information_ratio,

        "Max Drawdown (%)":
            max_drawdown * 100,

        "Worst Daily Return (%)":
            r.min() * 100

    })


risk_results = pd.DataFrame(results)

print("\n--- Advanced Risk Analysis ---")

print(
    risk_results.round(3).to_string(index=False)
)


benchmark_row = risk_results.loc[
    risk_results["Strategy"] == benchmark_name
].iloc[0]

assert np.isclose(
    benchmark_row["Beta"],
    1
)

assert np.isclose(
    benchmark_row["Tracking Error (%)"],
    0
)

assert np.isclose(
    benchmark_row["Benchmark Correlation"],
    1
)

assert np.isclose(
    benchmark_wealth.iloc[-1],
    118022.11,
    atol=0.02,
    rtol=0
)

print("\nRisk Metric Validation Passed!")

print("Benchmark Validation Passed!")


risk_results.to_csv(
    DATA_DIR / "advanced_risk_results.csv",
    index=False
)

drawdowns = (
    wealth / wealth.cummax() - 1
) * 100

drawdowns.to_csv(
    DATA_DIR / "adaptive_drawdowns.csv"
)

print("\nAdvanced risk results saved successfully!")


selected = [
    column for column in wealth.columns
    if "Cost-Aware" in column
]

selected.append(benchmark_name)

fig = px.line(
    drawdowns[selected],
    title="Portfolio Drawdown Comparison",
    labels={
        "value": "Drawdown (%)",
        "variable": "Strategy"
    }
)

fig.show()


fig = px.bar(
    risk_results,
    x="Strategy",
    y=["VaR 95 (%)", "CVaR 95 (%)"],
    barmode="group",
    title="Historical Value at Risk Comparison"
)

fig.show()


fig = px.bar(
    risk_results,
    x="Strategy",
    y="Sortino Ratio",
    title="Downside Risk-Adjusted Performance"
)

fig.show()


fig = px.line(
    wealth[selected],
    title="Adaptive Portfolio vs NIFTY 50 Benchmark",
    labels={
        "value": "Portfolio Value (INR)",
        "variable": "Strategy"
    }
)

fig.update_traces(
    line=dict(
        color="black",
        dash="dash",
        width=3
    ),
    selector=dict(name=benchmark_name)
)

fig.show()