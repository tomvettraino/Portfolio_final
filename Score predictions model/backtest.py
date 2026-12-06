"""
Walk-forward cross-validation (the notebook's last cell).

    python backtest.py

Input: data/df_model.pkl
Trains fresh models inside each fold, so it does NOT use the saved model.
Same code as the notebook; the model settings now come from config.py.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from config import feature_cols
from model_utils import make_model, load_features, score_predictions, calculate_points


def main():
    df_model = load_features()

    # Step 1: unique sorted match dates
    unique_dates = np.sort(df_model["Date"].unique())

    # Step 2: 5 chronological splits
    tscv = TimeSeriesSplit(n_splits=5)

    # Store results
    fold_model_points = []
    fold_baseline_points = []

    fold_model_mae_home = []
    fold_model_mae_away = []

    # ---------------------------------------------------------
    # Backtesting
    # ---------------------------------------------------------

    for fold_num, (train_date_idx, test_date_idx) in enumerate(
        tscv.split(unique_dates), start=1
    ):

        # 1. Get dates for this fold
        train_dates = unique_dates[train_date_idx]
        test_dates = unique_dates[test_date_idx]

        train_mask = df_model["Date"].isin(train_dates)
        test_mask = df_model["Date"].isin(test_dates)

        fold_train = df_model[train_mask].copy()
        fold_test = df_model[test_mask].copy()

        # 2. Training and test variables
        X_train_fold = fold_train[feature_cols]
        y_train_home_fold = fold_train["FTHG"]
        y_train_away_fold = fold_train["FTAG"]

        X_test_fold = fold_test[feature_cols]
        y_test_home_fold = fold_test["FTHG"]
        y_test_away_fold = fold_test["FTAG"]

        # 3. Train fresh models
        model_home = make_model()
        model_away = make_model()

        model_home.fit(X_train_fold, y_train_home_fold)
        model_away.fit(X_train_fold, y_train_away_fold)

        # 4. Model MAE
        pred_home = model_home.predict(X_test_fold)
        pred_away = model_away.predict(X_test_fold)

        mae_h = mean_absolute_error(y_test_home_fold, pred_home)
        mae_a = mean_absolute_error(y_test_away_fold, pred_away)

        # 5. MODEL: score each test match
        model_results = score_predictions(
            fold_test,
            df_model,
            model_home,
            model_away,
            feature_cols
        )

        model_total_points = model_results["points"].sum()
        model_points_per_match = (
            model_total_points / len(model_results)
        )

        # 6. BASELINE: best constant scoreline (by points) on training data
        train_hg = fold_train["FTHG"].astype(int).values
        train_ag = fold_train["FTAG"].astype(int).values

        best_pts = -1
        for h in range(5):
            for a in range(5):
                pts = np.mean([
                    calculate_points(h, a, x, y)
                    for x, y in zip(train_hg, train_ag)
                ])
                if pts > best_pts:
                    best_pts = pts
                    baseline_home, baseline_away = h, a

        # 7. Score baseline predictions
        baseline_points = []

        for _, match in fold_test.iterrows():
            points = calculate_points(
                baseline_home,
                baseline_away,
                int(match["FTHG"]),
                int(match["FTAG"])
            )
            baseline_points.append(points)

        baseline_total_points = sum(baseline_points)
        baseline_points_per_match = baseline_total_points / len(fold_test)

        # 8. Store results
        fold_model_points.append(model_points_per_match)
        fold_baseline_points.append(baseline_points_per_match)

        fold_model_mae_home.append(mae_h)
        fold_model_mae_away.append(mae_a)

        # 9. Print fold results
        print(
            f"Fold {fold_num}: "
            f"{len(fold_train)} train, "
            f"{len(fold_test)} test | "
            f"Model = {model_points_per_match:.3f} | "
            f"Baseline = {baseline_points_per_match:.3f} | "
            f"Baseline score = {baseline_home}-{baseline_away} | "
            f"MAE home = {mae_h:.3f} | "
            f"MAE away = {mae_a:.3f}"
        )

    # ---------------------------------------------------------
    # 10. Overall results
    # ---------------------------------------------------------

    mean_model = np.mean(fold_model_points)
    mean_baseline = np.mean(fold_baseline_points)

    std_model = np.std(fold_model_points)
    std_baseline = np.std(fold_baseline_points)

    improvement = mean_model - mean_baseline

    percentage_improvement = (
        improvement / mean_baseline * 100
        if mean_baseline > 0
        else np.nan
    )

    print("\n==============================")
    print("BACKTEST SUMMARY")
    print("==============================")
    print(f"Model:     {mean_model:.3f} ± {std_model:.3f} points/match")
    print(f"Baseline:  {mean_baseline:.3f} ± {std_baseline:.3f} points/match")
    print(f"Difference: {improvement:+.3f} points/match")
    print(f"Improvement: {percentage_improvement:+.1f}%")
    print(f"\nMean MAE home: {np.mean(fold_model_mae_home):.3f}")
    print(f"Mean MAE away: {np.mean(fold_model_mae_away):.3f}")


if __name__ == "__main__":
    main()
