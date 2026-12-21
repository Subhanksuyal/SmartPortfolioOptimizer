import pandas as pd
from pathlib import Path
import plotly.express as px
from config import TRADING_DAYS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

stocks = pd.read_csv(
    DATA_DIR / "stocks_clean.csv",
    index_col="Date",
    parse_dates=True
)

portfolio = pd.read_csv(
    DATA_DIR / "portfolio_clean.csv",
    index_col="Date",
    parse_dates=True
)

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_clean.csv",
    index_col="Date",
    parse_dates=True
)

print("\n--- Stock Statistics ---")
print(stocks.describe().T.round(2))

print("\n--- Portfolio Statistics ---")
print(portfolio.describe().T.round(2))

print("\n--- Benchmark Statistics ---")
print(benchmark.describe().T.round(2))

fig = px.line(
    stocks,
    title="Historical Stock Price Trends",
    labels={
        "value": "Adjusted Price (INR)",
        "variable": "Stock"
    }
)

fig.show()

fig = px.line(
    portfolio,
    title="Historical ETF Price Trends",
    labels={
        "value": "Adjusted Price (INR)",
        "variable": "ETF"
    }
)

fig.show()

fig = px.line(
    benchmark,
    title="NIFTY 50 Historical Trend",
    labels={
        "value": "Index Value",
        "variable": "Benchmark"
    }
)

fig.show()

stocks_aligned = pd.read_csv(
    DATA_DIR / "stocks_aligned.csv",
    index_col="Date",
    parse_dates=True
)

portfolio_aligned = pd.read_csv(
    DATA_DIR / "portfolio_aligned.csv",
    index_col="Date",
    parse_dates=True
)

benchmark_aligned = pd.read_csv(
    DATA_DIR / "benchmark_aligned.csv",
    index_col="Date",
    parse_dates=True
)

def normalize_prices(df):
    return (df / df.iloc[0]) * 100


stocks_normalized = normalize_prices(stocks_aligned)

portfolio_normalized = normalize_prices(portfolio_aligned)

benchmark_normalized = normalize_prices(benchmark_aligned)

stock_comparison = pd.concat(
    [stocks_normalized, benchmark_normalized],
    axis=1
)

fig = px.line(
    stock_comparison,
    title="Normalized Stock Performance vs NIFTY 50",
    labels={
        "value": "Normalized Value (Base 100)",
        "variable": "Asset"
    }
)

fig.show()

etf_comparison = pd.concat(
    [portfolio_normalized, benchmark_normalized],
    axis=1
)

fig = px.line(
    etf_comparison,
    title="Normalized ETF Performance vs NIFTY 50",
    labels={
        "value": "Normalized Value (Base 100)",
        "variable": "Asset"
    }
)

fig.show()

print("\n--- Stock Total Returns (%) ---")
print((stock_comparison.iloc[-1] - 100)
      .sort_values(ascending=False).round(2))

print("\n--- ETF Total Returns (%) ---")
print((etf_comparison.iloc[-1] - 100)
      .sort_values(ascending=False).round(2))

all_prices = pd.concat(
    [stocks, portfolio, benchmark],
    axis=1
).sort_index()

all_returns = all_prices.pct_change(
    fill_method=None
).dropna()

stock_returns = all_returns[stocks.columns]

portfolio_returns = all_returns[portfolio.columns]

benchmark_returns = all_returns[benchmark.columns]

print("\n--- Stock Daily Returns ---")
print(stock_returns.head())

print("\n--- ETF Daily Returns ---")
print(portfolio_returns.head())

print("\n--- Benchmark Daily Returns ---")
print(benchmark_returns.head())

print("\nReturns Shape:")
print("Stocks:", stock_returns.shape)
print("Portfolio:", portfolio_returns.shape)
print("Benchmark:", benchmark_returns.shape)


def calculate_annual_metrics(returns):

    annual_return = returns.mean() * TRADING_DAYS

    annual_volatility = (
        returns.std() * TRADING_DAYS ** 0.5
    )

    metrics = pd.DataFrame({
        "Expected Annual Return (%)": annual_return * 100,
        "Annual Volatility (%)": annual_volatility * 100
    })

    return metrics


stock_metrics = calculate_annual_metrics(stock_returns)

portfolio_metrics = calculate_annual_metrics(portfolio_returns)

benchmark_metrics = calculate_annual_metrics(benchmark_returns)


print("\n--- Stock Risk-Return Metrics ---")
print(stock_metrics.round(2))

print("\n--- ETF Risk-Return Metrics ---")
print(portfolio_metrics.round(2))

print("\n--- Benchmark Risk-Return Metrics ---")
print(benchmark_metrics.round(2))

risk_return_data = pd.concat([
    stock_metrics.assign(Category="Stock"),
    portfolio_metrics.assign(Category="ETF"),
    benchmark_metrics.assign(Category="Benchmark")
])

risk_return_data = (
    risk_return_data
    .rename_axis("Asset")
    .reset_index()
)

fig = px.scatter(
    risk_return_data,
    x="Annual Volatility (%)",
    y="Expected Annual Return (%)",
    color="Category",
    hover_name="Asset",
    text="Asset",
    title="Asset Risk-Return Analysis"
)

fig.update_traces(
    marker=dict(size=12),
    textposition="top center"
)

fig.show()


stock_correlation = stock_returns.corr()

portfolio_correlation = portfolio_returns.corr()

all_correlation = all_returns.corr()

print("\n--- Stock Correlation Matrix ---")
print(stock_correlation.round(3))

print("\n--- ETF Correlation Matrix ---")
print(portfolio_correlation.round(3))

fig = px.imshow(
    all_correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Asset Return Correlation Matrix"
)

fig.show()

stock_covariance = (
    stock_returns.cov() * TRADING_DAYS
)

portfolio_covariance = (
    portfolio_returns.cov() * TRADING_DAYS
)

asset_returns = pd.concat(
    [stock_returns, portfolio_returns],
    axis=1
)

asset_covariance = (
    asset_returns.cov() * TRADING_DAYS
)

print("\n--- Stock Annual Covariance ---")
print(stock_covariance.round(6))

print("\n--- ETF Annual Covariance ---")
print(portfolio_covariance.round(6))

print("\n--- Combined Covariance Shape ---")
print(asset_covariance.shape)

def calculate_drawdown(prices):

    running_peak = prices.cummax()

    drawdown = (prices / running_peak) - 1

    return drawdown


stock_drawdown = calculate_drawdown(stocks_aligned)

portfolio_drawdown = calculate_drawdown(portfolio_aligned)

benchmark_drawdown = calculate_drawdown(benchmark_aligned)


print("\n--- Stock Maximum Drawdown (%) ---")
print((-stock_drawdown.min() * 100).round(2))

print("\n--- ETF Maximum Drawdown (%) ---")
print((-portfolio_drawdown.min() * 100).round(2))

print("\n--- Benchmark Maximum Drawdown (%) ---")
print((-benchmark_drawdown.min() * 100).round(2))

drawdown_comparison = pd.concat(
    [portfolio_drawdown, benchmark_drawdown],
    axis=1
) * 100

fig = px.line(
    drawdown_comparison,
    title="ETF and Benchmark Drawdown Analysis",
    labels={
        "value": "Drawdown (%)",
        "variable": "Asset"
    }
)

fig.show()

all_returns.to_csv(
    DATA_DIR / "all_daily_returns.csv"
)

print("Daily returns saved successfully!")