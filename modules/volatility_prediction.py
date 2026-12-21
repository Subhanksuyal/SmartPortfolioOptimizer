import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import ETFS, TRADING_DAYS


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

returns = pd.read_csv(
    DATA_DIR / "all_daily_returns.csv",
    index_col="Date",
    parse_dates=True
).sort_index()

split_date = pd.Timestamp("2024-01-01")

FORECAST_HORIZON = 20

FEATURE_COLUMNS = [

    "Return Lag 1 (%)",
    "Momentum 5 (%)",
    "Momentum 20 (%)",
    "Momentum 60 (%)",
    "Volatility 5 (%)",
    "Volatility 20 (%)",
    "Volatility 60 (%)"

]


# Feature and target construction

def prepare_features(asset_returns):

    r = asset_returns.dropna()

    df = pd.DataFrame(index=r.index)

    df["Return Lag 1 (%)"] = (
        r.shift(1) * 100
    )

    for window in [5, 20, 60]:

        df[f"Momentum {window} (%)"] = (
            (1 + r).rolling(window).apply(
                np.prod,
                raw=True
            ) - 1
        ) * 100

        df[f"Volatility {window} (%)"] = (
            r.rolling(window).std()
            * np.sqrt(TRADING_DAYS)
            * 100
        )

    # Volatility of the next 20 valid returns

    df["Target Volatility (%)"] = (
        r.rolling(FORECAST_HORIZON)
        .std()
        .shift(-FORECAST_HORIZON)
        * np.sqrt(TRADING_DAYS)
        * 100
    )

    # Last date used in each future target

    df["Target End Date"] = (
        pd.Series(r.index, index=r.index)
        .shift(-FORECAST_HORIZON)
    )

    return df.dropna()


# Train one model per asset

models = {}

evaluation_results = []

prediction_records = []

for asset in ETFS:

    dataset = prepare_features(
        returns[asset]
    )

    # Purge training targets that extend
    # into the testing period

    train = dataset.loc[
        (dataset.index < split_date)
        &
        (dataset["Target End Date"] < split_date)
    ]

    test = dataset.loc[
        dataset.index >= split_date
    ]

    X_train = train[FEATURE_COLUMNS]

    y_train = train["Target Volatility (%)"]

    X_test = test[FEATURE_COLUMNS]

    y_test = test["Target Volatility (%)"]

    assert train["Target End Date"].max() < split_date

    assert X_train.index.max() < X_test.index.min()

    print(f"\n--- {asset} ---")

    print("Training Shape:", X_train.shape)

    print("Testing Shape:", X_test.shape)


    # Random Forest model

    model = RandomForestRegressor(

        n_estimators=300,

        max_depth=6,

        min_samples_leaf=10,

        random_state=42,

        n_jobs=-1

    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )


    # Historical volatility baseline

    baseline_predictions = (
        X_test["Volatility 20 (%)"].to_numpy()
    )


    # Evaluate both methods

    for method, predicted in [

        ("Historical Volatility",
         baseline_predictions),

        ("Random Forest",
         predictions)

    ]:

        mae = mean_absolute_error(
            y_test, predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test, predicted
            )
        )

        r2 = r2_score(
            y_test, predicted
        )

        evaluation_results.append({

            "Asset": asset,

            "Method": method,

            "MAE": mae,

            "RMSE": rmse,

            "R2 Score": r2

        })


    # Save trained model

    models[asset] = model


    # Preserve test features for SHAP

    prediction_df = X_test.copy()

    prediction_df["Asset"] = asset

    prediction_df["Target End Date"] = (
        test["Target End Date"]
    )

    prediction_df["Actual Volatility (%)"] = y_test

    prediction_df["Predicted Volatility (%)"] = (
        predictions
    )

    prediction_df["Baseline Volatility (%)"] = (
        baseline_predictions
    )

    prediction_records.append(
        prediction_df
    )


# Final ML performance

evaluation_df = pd.DataFrame(
    evaluation_results
)

print("\n--- Volatility Forecasting Performance ---")

print(
    evaluation_df.round(4).to_string(index=False)
)


predictions_df = pd.concat(
    prediction_records
)

predictions_df.index.name = "Date"


# Prediction graph for equity ETF

equity_predictions = predictions_df.loc[
    predictions_df["Asset"] == "NIFTYBEES.NS"
]

fig = px.line(

    equity_predictions[[
        "Actual Volatility (%)",
        "Predicted Volatility (%)",
        "Baseline Volatility (%)"
    ]],

    title="NIFTYBEES Volatility Forecasting",

    labels={
        "value": "Annualised Volatility (%)",
        "variable": "Method",
        "Date": "Forecast Date"
    }

)

fig.show()


# Validation

assert np.isfinite(
    predictions_df[
        "Predicted Volatility (%)"
    ].to_numpy()
).all()

assert (
    predictions_df["Predicted Volatility (%)"] >= 0
).all()


# Save model and results

joblib.dump(

    {
        "models": models,
        "features": FEATURE_COLUMNS,
        "forecast_horizon": FORECAST_HORIZON
    },

    DATA_DIR / "volatility_models.joblib"
)

evaluation_df.to_csv(
    DATA_DIR / "volatility_model_evaluation.csv",
    index=False
)

predictions_df.to_csv(
    DATA_DIR / "volatility_predictions.csv"
)

print("\nVolatility Prediction Validation Passed!")

print("Random Forest Models Saved Successfully!")