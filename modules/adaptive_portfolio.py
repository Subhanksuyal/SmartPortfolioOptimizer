import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from config import TRADING_DAYS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SPLIT_DATE = pd.Timestamp("2024-01-01")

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

regimes = pd.read_csv(
    DATA_DIR / "market_regimes.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

saved_predictions = pd.read_csv(
    DATA_DIR / "volatility_predictions.csv",
    index_col="Date",
    parse_dates=True
)

bundle = joblib.load(
    DATA_DIR / "volatility_models.joblib"
)

models = bundle["models"]

feature_columns = bundle["features"]

assets = prices.columns.tolist()

test_prices = prices.loc[
    prices.index >= SPLIT_DATE
]

equal_weights = np.ones(len(assets)) / len(assets)

regime_multipliers = {
    "High Momentum": 1.25,
    "Medium Momentum": 1.0,
    "Low Momentum": 0.75
}

equity_index = assets.index("NIFTYBEES.NS")


def create_features(r):

    features = pd.DataFrame(index=r.index)

    features["Return Lag 1 (%)"] = (
        r.shift(1) * 100
    )

    for window in [5, 20, 60]:

        features[f"Momentum {window} (%)"] = (
            (1 + r).rolling(window).apply(
                np.prod,
                raw=True
            ) - 1
        ) * 100

        features[f"Volatility {window} (%)"] = (
            r.rolling(window).std()
            * np.sqrt(TRADING_DAYS)
            * 100
        )

    return features.dropna()


signals = {}

for asset in assets:

    r = returns[asset].dropna()

    X = create_features(r)

    X = X[feature_columns]

    predicted_volatility = models[asset].predict(X)

    signal = pd.DataFrame({
        "Historical Volatility (%)":
            X["Volatility 20 (%)"],

        "Predicted Volatility (%)":
            predicted_volatility
    }, index=X.index)

    previous = saved_predictions.loc[
        saved_predictions["Asset"] == asset
    ].sort_index()

    reproduced = signal.loc[
        previous.index,
        "Predicted Volatility (%)"
    ]

    assert np.allclose(
        reproduced,
        previous["Predicted Volatility (%)"],
        rtol=1e-8,
        atol=1e-6
    ), f"Forecast reproduction failed: {asset}"

    signals[asset] = signal

    print(
        asset,
        "Forecast Reproduction Passed!"
    )


def calculate_adaptive_weights(
    volatility,
    regime=None
):

    volatility = np.asarray(
        volatility,
        dtype=float
    )

    assert len(volatility) == len(assets)
    assert np.all(np.isfinite(volatility))

    volatility = np.maximum(volatility, 1.0)

    scores = 1 / volatility

    if regime is not None:

        scores[equity_index] *= (
            regime_multipliers[regime]
        )

    inverse_volatility_weights = (
        scores / scores.sum()
    )

    final_weights = (
        0.5 * equal_weights
        + 0.5 * inverse_volatility_weights
    )

    assert np.all(final_weights >= 0)

    assert np.isclose(
        final_weights.sum(),
        1
    )

    return final_weights


allocation_dates = test_prices.groupby(
    test_prices.index.to_period("M")
).head(1).index

available_dates = regimes.loc[
    regimes["Regime"].notna()
].index

for asset in assets:

    available_dates = available_dates.intersection(
        signals[asset].index
    )

available_dates = available_dates.sort_values()

weight_rows = []
signal_rows = []

for execution_date in allocation_dates:

    eligible_dates = available_dates[
        available_dates < execution_date
    ]

    if len(eligible_dates) == 0:

        raise ValueError(
            f"No prior signal for {execution_date}"
        )

    decision_date = eligible_dates[-1]

    regime = regimes.loc[
        decision_date,
        "Regime"
    ]

    historical_volatility = np.array([
        signals[asset].loc[
            decision_date,
            "Historical Volatility (%)"
        ]
        for asset in assets
    ])

    predicted_volatility = np.array([
        signals[asset].loc[
            decision_date,
            "Predicted Volatility (%)"
        ]
        for asset in assets
    ])

    strategy_weights = {

        "Equal Weight":
            equal_weights.copy(),

        "Historical Volatility":
            calculate_adaptive_weights(
                historical_volatility
            ),

        "ML Volatility":
            calculate_adaptive_weights(
                predicted_volatility
            ),

        "Regime + Historical":
            calculate_adaptive_weights(
                historical_volatility,
                regime
            ),

        "Regime + ML":
            calculate_adaptive_weights(
                predicted_volatility,
                regime
            )
    }

    for strategy, weights in strategy_weights.items():

        row = {
            "Execution Date": execution_date,
            "Decision Date": decision_date,
            "Regime": regime,
            "Strategy": strategy
        }

        row.update(
            dict(zip(assets, weights))
        )

        weight_rows.append(row)

    for i, asset in enumerate(assets):

        signal_rows.append({
            "Execution Date": execution_date,
            "Decision Date": decision_date,
            "Regime": regime,
            "Asset": asset,
            "Historical Volatility (%)":
                historical_volatility[i],
            "Predicted Volatility (%)":
                predicted_volatility[i]
        })


adaptive_weights = pd.DataFrame(weight_rows)

adaptive_signals = pd.DataFrame(signal_rows)

assert np.allclose(
    adaptive_weights[assets].sum(axis=1),
    1
)

assert (
    adaptive_weights[assets] >= 0
).all().all()

assert (
    adaptive_weights["Decision Date"]
    < adaptive_weights["Execution Date"]
).all()

assert len(adaptive_weights) == (
    len(allocation_dates) * 5
)

assert not adaptive_weights.duplicated(
    ["Execution Date", "Strategy"]
).any()

print("\n--- Adaptive Portfolio Generation ---")

print("Monthly Allocation Dates:",
      len(allocation_dates))

print("Total Portfolio Allocations:",
      len(adaptive_weights))

print("\n--- First Monthly Allocation ---")

print(
    adaptive_weights.head(5)
    .round(4)
    .to_string(index=False)
)

print("\n--- Last Monthly Allocation ---")

print(
    adaptive_weights.tail(5)
    .round(4)
    .to_string(index=False)
)

print("\n--- Average Portfolio Allocation (%) ---")

average_weights = (
    adaptive_weights
    .groupby("Strategy")[assets]
    .mean() * 100
)

print(average_weights.round(2))

print("\n--- Market Regime Distribution ---")

print(
    adaptive_weights
    .drop_duplicates("Execution Date")
    ["Regime"]
    .value_counts()
)

print("\nWeight Validation Passed!")

print("Look-Ahead Timing Validation Passed!")

adaptive_weights.to_csv(
    DATA_DIR / "adaptive_portfolio_weights.csv",
    index=False
)

adaptive_signals.to_csv(
    DATA_DIR / "adaptive_portfolio_signals.csv",
    index=False
)

print("\nAdaptive Portfolio Results Saved Successfully!")