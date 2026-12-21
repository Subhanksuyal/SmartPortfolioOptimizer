import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

from config import TRADING_DAYS


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

benchmark = pd.read_csv(
    DATA_DIR / "benchmark_aligned.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
)

market_prices = benchmark["^NSEI"]

daily_returns = market_prices.pct_change(
    fill_method=None
)

daily_returns = daily_returns.loc[
    daily_returns.index.intersection(
        returns.index
    )
].dropna()


# Feature engineering

features = pd.DataFrame(
    index=daily_returns.index
)

features["Momentum 20 (%)"] = (
    market_prices.pct_change(
        20,
        fill_method=None
    ).reindex(features.index) * 100
)

features["Momentum 60 (%)"] = (
    market_prices.pct_change(
        60,
        fill_method=None
    ).reindex(features.index) * 100
)

features["Volatility 20 (%)"] = (
    daily_returns.rolling(20).std()
    * np.sqrt(TRADING_DAYS)
    * 100
)

features = features.dropna()

assert np.isfinite(
    features.to_numpy()
).all()


# Chronological train-test split

split_date = pd.Timestamp("2024-01-01")

train_features = features.loc[
    features.index < split_date
]

test_features = features.loc[
    features.index >= split_date
]

print("Training Features:", train_features.shape)

print("Testing Features:", test_features.shape)

assert train_features.index.max() < (
    test_features.index.min()
)


# K-Means model pipeline

model = Pipeline([

    ("scaler", StandardScaler()),

    ("kmeans", KMeans(
        n_clusters=3,
        random_state=42,
        n_init=20
    ))
])


# Fit using training data only

model.fit(train_features)

train_labels = model.predict(
    train_features
)

test_labels = model.predict(
    test_features
)


# Cluster centres in original feature units

scaler = model.named_steps["scaler"]

kmeans = model.named_steps["kmeans"]

centres = scaler.inverse_transform(
    kmeans.cluster_centers_
)

cluster_summary = pd.DataFrame(
    centres,
    columns=features.columns
)

cluster_summary.index.name = "Cluster"

print("\n--- Cluster Centres ---")

print(cluster_summary.round(3))


# Determine regime names using momentum

ordered_clusters = (
    cluster_summary["Momentum 60 (%)"]
    .sort_values().index
)

regime_mapping = {

    ordered_clusters[0]: "Low Momentum",

    ordered_clusters[1]: "Medium Momentum",

    ordered_clusters[2]: "High Momentum"

}

cluster_summary["Regime"] = (
    cluster_summary.index.map(regime_mapping)
)

print("\n--- Market Regime Interpretation ---")

print(cluster_summary.round(3))


# Clustering validation

scaled_training = scaler.transform(
    train_features
)

silhouette = silhouette_score(
    scaled_training,
    train_labels
)

print("\nTraining Silhouette Score:",
      round(silhouette, 4))


# Store historical regime labels

regime_df = features.copy()

regime_df["Cluster"] = model.predict(
    features
)

regime_df["Regime"] = (
    regime_df["Cluster"].map(regime_mapping)
)

regime_df["NIFTY 50"] = (
    market_prices.reindex(regime_df.index)
)

regime_df["Period"] = np.where(

    regime_df.index < split_date,

    "Training",

    "Testing"
)

print("\n--- Training Regime Distribution ---")

print(
    regime_df.loc[
        regime_df["Period"] == "Training",
        "Regime"
    ].value_counts()
)

print("\n--- Testing Regime Distribution ---")

print(
    regime_df.loc[
        regime_df["Period"] == "Testing",
        "Regime"
    ].value_counts()
)


# Market regime visualisation

fig = px.scatter(
    regime_df.reset_index(),
    x="Date",
    y="NIFTY 50",
    color="Regime",
    title="K-Means Market Regime Detection",
    color_discrete_map={
        "Low Momentum": "red",
        "Medium Momentum": "orange",
        "High Momentum": "green"
    }
)

fig.show()


# Cluster feature visualisation

cluster_fig = px.scatter(
    regime_df,
    x="Momentum 60 (%)",
    y="Volatility 20 (%)",
    color="Regime",
    title="Market Regime Feature Clusters"
)

cluster_fig.show()


# Validation

assert regime_df["Regime"].notna().all()

assert np.array_equal(
    model.predict(train_features),
    train_labels
)

assert np.array_equal(
    model.predict(test_features),
    test_labels
)


# Save results

regime_df.to_csv(
    DATA_DIR / "market_regimes.csv",
    index_label="Date"
)

cluster_summary.to_csv(
    DATA_DIR / "regime_cluster_summary.csv"
)

joblib.dump(
    {
        "model": model,
        "regime_mapping": regime_mapping,
        "features": list(features.columns),
        "training_end": train_features.index.max()
    },
    DATA_DIR / "market_regime_model.joblib"
)

print("\nMarket Regime Validation Passed!")

print("K-Means Model Saved Successfully!")