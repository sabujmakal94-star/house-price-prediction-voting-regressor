"""House Price Prediction using Ensemble Voting Regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "residential_housing_data.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["house_age"] = 2026 - df["year_built"]
    df["total_sqft"] = df["living_area_sqft"] + df["basement_sqft"]

    X = df.drop(columns=["house_price"])
    y = df["house_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = ["zone"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    base_models = {
        "Ridge": Ridge(alpha=5.0),
        "RandomForest": RandomForestRegressor(n_estimators=220, max_depth=18, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=260, learning_rate=0.06, max_depth=4, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=320, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1),
    }

    uniform_voting = VotingRegressor(estimators=[(k, v) for k, v in base_models.items()])
    weighted_voting = VotingRegressor(
        estimators=[(k, v) for k, v in base_models.items()],
        weights=[0.5, 1.5, 2.5, 3.0],
    )

    all_models = {**base_models, "Voting_Uniform": uniform_voting, "Voting_Weighted": weighted_voting}
    comparison_rows = []
    test_preds: dict[str, np.ndarray] = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, est in all_models.items():
        pipe = Pipeline([("prep", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        test_preds[name] = pred
        m = evaluate_regression(y_test.to_numpy(), pred)
        cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean())
        comparison_rows.append({"model": name, **m, "cv_5fold_r2": round(cv_r2, 5)})

    comp_df = pd.DataFrame(comparison_rows).sort_values("rmse")
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    # Plot 1: Model RMSE & R² Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=comp_df, x="rmse", y="model", hue="model", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_title("Test RMSE Comparison (Lower is Better)")
    axes[0].set_xlabel("RMSE ($)")
    axes[0].set_ylabel("")

    sns.barplot(data=comp_df, x="r2", y="model", hue="model", legend=False, palette="crest", ax=axes[1])
    axes[1].set_title("Test R² Comparison (Higher is Better)")
    axes[1].set_xlim(max(0.85, comp_df["r2"].min() - 0.02), 1.0)
    axes[1].set_xlabel("R² Score")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "voting_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Prediction Correlation Matrix & Actual vs Predicted (Weighted Voting)
    pred_df = pd.DataFrame({k: test_preds[k] for k in base_models})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(pred_df.corr(), annot=True, fmt=".4f", cmap="YlGnBu", ax=axes[0])
    axes[0].set_title("Base Regressor Prediction Correlation")

    best_pred = test_preds["Voting_Weighted"]
    axes[1].scatter(y_test, best_pred, alpha=0.55, color="#1f77b4", edgecolor="white", linewidth=0.3)
    lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1.6)
    best_r2 = comp_df.loc[comp_df["model"] == "Voting_Weighted", "r2"].iloc[0]
    axes[1].set_title(f"Weighted Voting Regressor Fit (R² = {best_r2:.4f})")
    axes[1].set_xlabel("Actual House Price ($)")
    axes[1].set_ylabel("Predicted House Price ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "voting_diagnostics.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "weights_used": {"Ridge": 0.5, "RandomForest": 1.5, "GradientBoosting": 2.5, "XGBoost": 3.0},
        "models": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
