import yfinance as yf
from pathlib import Path

from config import (STOCKS,
    ETFS,
    BENCHMARK,
    START_DATE,
    END_DATE)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATA_DIR.mkdir(exist_ok=True)


def download_data(tickers, filename):

    data = yf.download(
        tickers,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=True,
        threads=False
    )

    if data.empty:
        raise ValueError("Dataset download failed")

    prices = data["Close"].reindex(columns=tickers)

    failed = prices.columns[prices.isna().all()].tolist()

    if failed:
        raise ValueError(f"Download failed: {failed}")

    prices.to_csv(DATA_DIR / filename)

    print("\nDataset:", filename)
    print("Shape:", prices.shape)
    print("Start date:", prices.index.min())
    print("End date:", prices.index.max())
    print("Missing values:")
    print(prices.isnull().sum())


if __name__ == "__main__":

    download_data(STOCKS, "stock_dataset.csv")

    download_data(ETFS, "portfolio_dataset.csv")

    download_data([BENCHMARK], "benchmark_dataset.csv")


