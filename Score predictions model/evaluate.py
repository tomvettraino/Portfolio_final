"""
Step 4: score the saved model on the test season.

    python evaluate.py

Input:  data/df_model.pkl, models/score_model.joblib
Output: printed results, plus charts in reports/

Same evaluation code as the notebook (points scoring, Norwich/Ipswich
subset, feature importance, bootstrap). Charts are saved as PNG files
instead of plt.show(), so the script doesn't stop and wait for you to
close a window.
"""
import matplotlib
matplotlib.use("Agg")  # draw charts to files, not windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from config import test_season, REPORTS_DIR
from model_utils import load_model, load_features, score_predictions


def my_statistic(points_array):

    total_points = np.sum(points_array)
    return total_points


def main():
    df_model = load_features()
    bundle = load_model()
    model_home = bundle["model_home"]
    model_away = bundle["model_away"]
    feature_cols = bundle["feature_cols"]

    test_df = df_model[df_model["season"] == test_season].copy()
    REPORTS_DIR.mkdir(exist_ok=True)

    # ── Norwich & Ipswich matches only ────────────────────────────────────
    norwich_ipswich = test_df[
        (test_df["HomeTeam"].isin(["Norwich", "Ipswich"])) |
        (test_df["AwayTeam"].isin(["Norwich", "Ipswich"]))
    ].copy()

    print(norwich_ipswich.shape)
    print(norwich_ipswich[["Date", "HomeTeam", "AwayTeam"]].to_string())

    results_df = score_predictions(norwich_ipswich, df_model, model_home, model_away, feature_cols)
    print(results_df[["HomeTeam", "AwayTeam", "actual", "predicted", "points"]].to_string())

    # ── Whole test season ─────────────────────────────────────────────────
    print(f"\n── All {test_season} matches ──")
    results_df = score_predictions(test_df, df_model, model_home, model_away, feature_cols)

    # ── Feature importance ────────────────────────────────────────────────
    importances = pd.Series(
        model_home.feature_importances_, index=feature_cols
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color="tab:blue")
    ax.set_xlabel("Importance (gain)")
    ax.set_title("XGBoost feature importance")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png")
    plt.close()

    print(importances.sort_values(ascending=False))

    # ── Bootstrap of total points ─────────────────────────────────────────
    data = (results_df["points"].values.astype(float),)

    result = scipy.stats.bootstrap(data, my_statistic, n_resamples=1000,
                                     confidence_level=0.95, method='percentile')

    print(result.bootstrap_distribution.mean(), result.confidence_interval)
    print(result.bootstrap_distribution.max(), result.bootstrap_distribution.min())

    plt.hist(result.bootstrap_distribution, bins = 50, color="steelblue", edgecolor="black")
    plt.savefig(REPORTS_DIR / "bootstrap_points.png")
    plt.close()

    print(f"\nCharts saved in {REPORTS_DIR}")


if __name__ == "__main__":
    main()
