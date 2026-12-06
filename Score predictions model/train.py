"""
Step 3: train the home-goals and away-goals models and save them.

    python train.py

Input:  data/df_model.pkl            (from features.py)
Output: models/score_model.joblib    (both trained models + feature list)

Same split and model settings as the notebook. The only new bit is
save_model() at the end, which writes the trained models to disk so
evaluate.py and predict.py can load them without retraining.
"""
from sklearn.metrics import mean_absolute_error

from config import feature_cols, train_seasons, test_season
from model_utils import make_model, save_model, load_features


def main():
    df_model = load_features()

    # ── Split ─────────────────────────────────────────────────────────────
    train_df = df_model[df_model["season"].isin(train_seasons)].copy()
    test_df  = df_model[df_model["season"] == test_season].copy()

    X_train = train_df[feature_cols]
    y_train_home = train_df["FTHG"]
    y_train_away = train_df["FTAG"]

    X_test = test_df[feature_cols]
    y_test_home = test_df["FTHG"]
    y_test_away = test_df["FTAG"]

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(X_train.isnull().sum())

    # ── Train ─────────────────────────────────────────────────────────────
    model_home = make_model()
    model_home.fit(X_train, y_train_home)

    model_away = make_model()
    model_away.fit(X_train, y_train_away)

    # ── Quick check on the test season ────────────────────────────────────
    pred_home = model_home.predict(X_test)
    pred_away = model_away.predict(X_test)

    print("Home goals MAE:", round(mean_absolute_error(y_test_home, pred_home), 3))
    print("Away goals MAE:", round(mean_absolute_error(y_test_away, pred_away), 3))

    results = test_df[["HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    results["pred_home"] = pred_home.round(2)
    results["pred_away"] = pred_away.round(2)
    print(results.head(20))

    # ── Save so other scripts can use the trained models ──────────────────
    save_model(model_home, model_away, feature_cols, train_seasons)


if __name__ == "__main__":
    main()
