import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

stocks = pd.read_csv(
    DATA_DIR / "stock_dataset.csv",
    index_col=0,
    parse_dates=True
)

portfolio = pd.read_csv(
    DATA_DIR / "portfolio_dataset.csv",
    index_col=0,
    parse_dates=True
)

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_dataset.csv",
    index_col=0,
    parse_dates=True
)

print("Stocks:", stocks.shape)
print("Portfolio:", portfolio.shape)
print("Benchmark:", benchmark.shape)

print(stocks.head())


def inspect_data(df, name):
    print(f"\n---{name}---")

    print("Missing value:")
    print(df.isnull().sum())

    print("Duplicate dates :",df.index.duplicated().sum())
    print("Inavlid prices:",(df <= 0).sum().sum())
    print("Data sorted:",df.index.is_monotonic_increasing)

    print("Missing values rows:")
    print(df[df.isnull().any(axis=1)])

inspect_data(stocks,"Stock dataset")
inspect_data(portfolio,"Portfolio dataset")
inspect_data(benchmark,"Benchmark dataset")

print("\nstock dates absent in benchmark")
print(stocks.index.difference(benchmark.index))

print("\nETF dates absent in benchmark")
print(portfolio.index.difference(benchmark.index))

print("\nBenchmark dates absent in ETF dataset")
print(benchmark.index.difference(portfolio.index))


stocks_clean = stocks.dropna().copy()
portfolio_clean = portfolio.dropna().copy()
benchmark_clean = benchmark.dropna().copy()

print("\n--- After Missing Value Treatment ---")

print("Stocks:", stocks_clean.shape)
print("Portfolio:", portfolio_clean.shape)
print("Benchmark:", benchmark_clean.shape)

print("\nRemaining missing values:")

print("Stocks:", stocks_clean.isnull().sum().sum())
print("Portfolio:", portfolio_clean.isnull().sum().sum())
print("Benchmark:", benchmark_clean.isnull().sum().sum())


common_dates = (
    stocks_clean.index
    .intersection(portfolio_clean.index)
    .intersection(benchmark_clean.index)
)

common_dates = common_dates.sort_values()

stocks_aligned = stocks_clean.loc[common_dates]
portfolio_aligned = portfolio_clean.loc[common_dates]
benchmark_aligned = benchmark_clean.loc[common_dates]

print("\n--- After Date Alignment ---")

print("Stocks:", stocks_aligned.shape)
print("Portfolio:", portfolio_aligned.shape)
print("Benchmark:", benchmark_aligned.shape)

print("\nStart date:", common_dates.min())
print("End date:", common_dates.max())

print("\nDates matched:",
      stocks_aligned.index.equals(portfolio_aligned.index)
      and stocks_aligned.index.equals(benchmark_aligned.index))


datasets = {
    "Stocks": stocks_aligned,
    "Portfolio": portfolio_aligned,
    "Benchmark": benchmark_aligned
}

for name, df in datasets.items():

    assert not df.empty
    assert df.isnull().sum().sum() == 0
    assert df.index.is_unique
    assert df.index.is_monotonic_increasing
    assert (df > 0).all().all()

    print(f"{name}: Validation Passed")

assert stocks_aligned.index.equals(portfolio_aligned.index)
assert stocks_aligned.index.equals(benchmark_aligned.index)



stocks_clean.to_csv(DATA_DIR / "stocks_clean.csv")

portfolio_clean.to_csv(DATA_DIR / "portfolio_clean.csv")

benchmark_clean.to_csv(DATA_DIR / "benchmark_clean.csv")

stocks_aligned.to_csv(DATA_DIR / "stocks_aligned.csv")

portfolio_aligned.to_csv(DATA_DIR / "portfolio_aligned.csv")

benchmark_aligned.to_csv(DATA_DIR / "benchmark_aligned.csv")

print("\nAll processed datasets saved successfully!")