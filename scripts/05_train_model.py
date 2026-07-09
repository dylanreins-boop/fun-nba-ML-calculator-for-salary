"""Train salary-prediction models and derive contract surplus value.

Two things happen here:
1. Model comparison (Ridge vs RandomForest vs GradientBoosting) on a held-out
   test split, to pick the best predictor and report honest accuracy.
2. Out-of-fold cross_val_predict on the FULL dataset with the winning model,
   so every player's "expected salary" comes from a model that never saw
   that player during training -- this is what surplus value should be
   ranked on, not train-set-leaked predictions.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/processed"
MODELS = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/models"
OUTPUT = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/output"

ID_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "Tm", "bref_Pos"]
TARGET_COLS = ["Sal2526", "Guaranteed"]


def build_models():
    return {
        "ridge": Pipeline([
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=5.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=3,
            random_state=42, n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42,
        ),
    }


def main():
    df = pd.read_csv(f"{PROCESSED}/model_ready.csv")
    feature_cols = [c for c in df.columns if c not in ID_COLS + TARGET_COLS]
    X = df[feature_cols]
    y_log = np.log(df["Sal2526"])

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y_log, df.index, test_size=0.2, random_state=42,
    )

    print("=== Model comparison (5-fold CV on train split, R^2 of log-salary) ===")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models()
    cv_scores = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        cv_scores[name] = scores.mean()
        print(f"  {name}: R^2 = {scores.mean():.3f} (+/- {scores.std():.3f})")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\nBest model: {best_name}")

    best_model = build_models()[best_name]
    best_model.fit(X_train, y_train)
    pred_test_log = best_model.predict(X_test)

    r2 = r2_score(y_test, pred_test_log)
    mae_log = mean_absolute_error(y_test, pred_test_log)
    mae_dollars = mean_absolute_error(np.exp(y_test), np.exp(pred_test_log))
    print(f"\n=== Held-out test set performance ({best_name}) ===")
    print(f"  R^2 (log-salary): {r2:.3f}")
    print(f"  MAE (log-salary): {mae_log:.3f}")
    print(f"  MAE (dollars):    ${mae_dollars:,.0f}")

    # Out-of-fold predictions on the FULL dataset for unbiased surplus-value ranking
    full_model = build_models()[best_name]
    oof_pred_log = cross_val_predict(full_model, X, y_log, cv=cv)
    df["predicted_salary"] = np.exp(oof_pred_log)
    df["surplus_value"] = df["predicted_salary"] - df["Sal2526"]  # positive = underpaid
    df["surplus_pct"] = df["surplus_value"] / df["Sal2526"] * 100

    # refit best model on ALL data for the saved artifact / future scoring
    final_model = build_models()[best_name]
    final_model.fit(X, y_log)
    joblib.dump({"model": final_model, "feature_cols": feature_cols, "model_name": best_name},
                f"{MODELS}/salary_model.joblib")

    if best_name in ("random_forest", "gradient_boosting"):
        importances = pd.Series(final_model.feature_importances_, index=feature_cols)
        importances.sort_values(ascending=False).to_csv(f"{OUTPUT}/feature_importance.csv")
        print("\nTop 10 features:")
        print(importances.sort_values(ascending=False).head(10).to_string())

    results = df[ID_COLS + TARGET_COLS + ["predicted_salary", "surplus_value", "surplus_pct"]].copy()
    results = results.sort_values("surplus_value", ascending=False)
    results.to_csv(f"{OUTPUT}/contract_valuations.csv", index=False)

    with open(f"{OUTPUT}/model_metrics.txt", "w") as f:
        f.write(f"Best model: {best_name}\n")
        f.write(f"CV R^2 scores: {cv_scores}\n")
        f.write(f"Test R^2 (log-salary): {r2:.4f}\n")
        f.write(f"Test MAE (log-salary): {mae_log:.4f}\n")
        f.write(f"Test MAE (dollars): ${mae_dollars:,.0f}\n")
        f.write(f"N players (train+test): {len(df)}\n")

    print(f"\nSaved: {OUTPUT}/contract_valuations.csv, {OUTPUT}/feature_importance.csv, "
          f"{OUTPUT}/model_metrics.txt, {MODELS}/salary_model.joblib")


if __name__ == "__main__":
    main()
