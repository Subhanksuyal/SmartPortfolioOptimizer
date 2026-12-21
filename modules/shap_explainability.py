import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

bundle = joblib.load(
    DATA_DIR / "volatility_models.joblib"
)

models = bundle["models"]
features = bundle["features"]

predictions = pd.read_csv(
    DATA_DIR / "volatility_predictions.csv",
    index_col="Date",
    parse_dates=True
)

importance_results = []
shap_results = []
explanations = {}

for asset, model in models.items():

    asset_data = predictions.loc[
        predictions["Asset"] == asset
    ].sort_index()

    X = asset_data[features]

    model_predictions = model.predict(X)

    assert np.allclose(
        model_predictions,
        asset_data["Predicted Volatility (%)"],
        rtol=1e-8,
        atol=1e-6
    )

    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent"
    )

    explanation = explainer(X)

    explanations[asset] = explanation

    shap_values = np.asarray(
        explanation.values
    )

    base_values = np.broadcast_to(
        np.asarray(
            explanation.base_values
        ).reshape(-1),
        (len(X),)
    )

    reconstructed_predictions = (
        base_values + shap_values.sum(axis=1)
    )

    assert np.allclose(
        reconstructed_predictions,
        model_predictions,
        rtol=1e-6,
        atol=1e-5
    )

    mean_absolute_shap = (
        np.abs(shap_values).mean(axis=0)
    )

    importance = pd.DataFrame({
        "Asset": asset,
        "Feature": features,
        "Mean Absolute SHAP": mean_absolute_shap
    }).sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    importance_results.append(importance)

    print(f"\n--- {asset} SHAP Feature Importance ---")

    print(
        importance.round(4).to_string(index=False)
    )

    print("Most Important Feature:",
          importance.iloc[0]["Feature"])

    print("SHAP Additivity Validation Passed!")

    asset_shap = pd.DataFrame(
        shap_values,
        index=X.index,
        columns=[
            f"SHAP {feature}"
            for feature in features
        ]
    )

    asset_shap["Asset"] = asset

    asset_shap["Base Volatility (%)"] = (
        base_values
    )

    asset_shap["Predicted Volatility (%)"] = (
        model_predictions
    )

    shap_results.append(asset_shap)

    shap.plots.bar(
        explanation,
        max_display=7,
        show=False
    )

    plt.title(
        f"{asset} SHAP Feature Importance"
    )

    plt.tight_layout()
    plt.show()


importance_df = pd.concat(
    importance_results,
    ignore_index=True
)

importance_df.to_csv(
    DATA_DIR / "shap_feature_importance.csv",
    index=False
)

shap_df = pd.concat(shap_results)

shap_df.to_csv(
    DATA_DIR / "shap_values.csv",
    index_label="Date"
)

asset = "NIFTYBEES.NS"

example = explanations[asset]

shap.plots.beeswarm(
    example,
    max_display=7,
    show=False
)

plt.title("NIFTYBEES SHAP Summary Plot")
plt.tight_layout()
plt.show()

shap.plots.waterfall(
    example[-1],
    max_display=7,
    show=False
)

plt.title("NIFTYBEES Local Prediction Explanation")
plt.tight_layout()
plt.show()

print("\n--- Local Prediction Explanation ---")

print("Asset:", asset)

print(
    "Base Volatility (%):",
    round(float(example[-1].base_values), 4)
)

print(
    "Total SHAP Contribution:",
    round(float(example[-1].values.sum()), 4)
)

print(
    "Explained Prediction (%):",
    round(
        float(
            example[-1].base_values
            + example[-1].values.sum()
        ),
        4
    )
)

print("\nSHAP Explainability Validation Passed!")

print("SHAP results saved successfully!")