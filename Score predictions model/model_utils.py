"""
Helper functions shared by train / evaluate / backtest / predict.

These are the notebook's functions, unchanged. They live here so each
script can `import` them instead of having its own copy.
Also here: save_model / load_model, which pass the trained model between
scripts (see the README section "How the model gets from train.py to
predict.py").
"""
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import poisson

from config import MODELS_DIR, MODEL_PATH, FEATURES_PATH, xgb_params


# ── Model building + saving/loading ───────────────────────────────────────
def make_model():
    """A fresh, untrained XGBoost model with the notebook's settings."""
    return xgb.XGBRegressor(**xgb_params)


def save_model(model_home, model_away, feature_cols, train_seasons):
    """Write both trained models (plus the feature list they expect) to one file."""
    MODELS_DIR.mkdir(exist_ok=True)
    bundle = {
        "model_home": model_home,
        "model_away": model_away,
        "feature_cols": list(feature_cols),
        "train_seasons": list(train_seasons),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved models to {MODEL_PATH}")


def load_model():
    """Read the trained models back in. Run train.py first."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found: run `python train.py` first.")
    bundle = joblib.load(MODEL_PATH)
    print(f"Loaded models trained at {bundle['trained_at']} on {bundle['train_seasons']}")
    return bundle


def load_features():
    """Read the feature table written by features.py."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"{FEATURES_PATH} not found: run `python features.py` first.")
    return pd.read_pickle(FEATURES_PATH)


# ── Notebook functions (unchanged) ────────────────────────────────────────
def predict_scoreline(home_xg, away_xg, max_goals=6):
    """Generate probability grid for every scoreline"""
    home_probs = [poisson.pmf(i, home_xg) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, away_xg) for i in range(max_goals + 1)]

    # Outer product gives probability of every combination
    grid = np.outer(home_probs, away_probs)
    return grid


# changing h2h and other predictions to be correct
def get_h2h_stats(home_team, away_team, before_date, df_model):

    trying = df_model[
        (df_model["HomeTeam"] == home_team) & (df_model["AwayTeam"] == away_team) & (df_model["Date"] < before_date)
        | (df_model["AwayTeam"] == home_team) & (df_model["HomeTeam"] == away_team) & (df_model["Date"] < before_date)
    ].sort_values("Date").iloc[-2:]

    if len(trying) >= 2:
        h2h_scored = np.where(trying["HomeTeam"] == home_team, trying["FTHG"], trying["FTAG"])
        h2h_conceded = np.where(trying["HomeTeam"] == home_team, trying["FTAG"], trying["FTHG"])

        mean_scored = h2h_scored.mean()
        mean_conceded = h2h_conceded.mean()
        has_h2h_history = 1

    elif len(trying) == 1:
        single_row = trying.iloc[0]

        if single_row["HomeTeam"] == home_team:
            h2h_scored = single_row["FTHG"]
            h2h_conceded = single_row["FTAG"]
        else:
            h2h_scored = single_row["FTAG"]
            h2h_conceded = single_row["FTHG"]

        mean_scored = h2h_scored
        mean_conceded = h2h_conceded
        has_h2h_history = 0

    else:
        mean_scored = 0
        mean_conceded = 0
        has_h2h_history = 0

    return mean_scored, mean_conceded, has_h2h_history


def best_scoreline_from_grid(grid):
    i, j = np.indices(grid.shape)
    p_home = grid[i > j].sum()
    p_draw = grid[i == j].sum()
    p_away = grid[i < j].sum()
    outcome_prob = np.where(i > j, p_home, np.where(i == j, p_draw, p_away))
    expected_points = 2 * grid + outcome_prob
    h, a = np.unravel_index(expected_points.argmax(), expected_points.shape)
    return h, a


def calculate_points(pred_home, pred_away, actual_home, actual_away):

    if pred_home == actual_home and pred_away == actual_away:
        return 3

    elif (
        (pred_home > pred_away and actual_home > actual_away) or
        (pred_home == pred_away and actual_home == actual_away) or
        (pred_home < pred_away and actual_home < actual_away)
    ):
        return 1

    else:
        return 0


def score_predictions(test_df, df_model, model_home, model_away, feature_cols):

    results = []

    for _, match in test_df.iterrows():
        home_team = match["HomeTeam"]
        away_team = match["AwayTeam"]
        actual_home = match["FTHG"]
        actual_away = match["FTAG"]

        try:
            # Get rolling stats up to this match only
            home_stats = df_model[
                (df_model["HomeTeam"] == home_team) &
                (df_model["Date"] < match["Date"])
            ].iloc[-1]

            away_stats = df_model[
                (df_model["AwayTeam"] == away_team) &
                (df_model["Date"] < match["Date"])
            ].iloc[-1]

            mean_scored, mean_conceded, has_history = get_h2h_stats(home_team, away_team, match["Date"], df_model)

            row = {
                "home_goals_scored_avg":   home_stats["home_goals_scored_avg"],
                "home_goals_conceded_avg": home_stats["home_goals_conceded_avg"],
                "home_shots_avg":          home_stats["home_shots_avg"],
                "away_goals_scored_avg":   away_stats["away_goals_scored_avg"],
                "away_goals_conceded_avg": away_stats["away_goals_conceded_avg"],
                "away_shots_avg":          away_stats["away_shots_avg"],
                "home_league_points":      home_stats["home_league_points"],
                "home_league_gd":          home_stats["home_league_gd"],
                "away_league_points":      away_stats["away_league_points"],
                "away_league_gd":          away_stats["away_league_gd"],
                "h2h_mean_scored": mean_scored,
                "h2h_mean_conceded": mean_conceded,
                "h2h_has_history": has_history,
                "home_goals_scored_overperformance":   home_stats["home_goals_scored_overperformance"],
                "away_goals_scored_overperformance":   away_stats["away_goals_scored_overperformance"],
                "home_goals_conceded_overperformance": home_stats["home_goals_conceded_overperformance"],
                "away_goals_conceded_overperformance": away_stats["away_goals_conceded_overperformance"],
                #"home_teams_home_advantage_scored": home_stats["home_teams_home_advantage_scored"],
                #"away_teams_home_advantage_scored": away_stats["away_teams_home_advantage_scored"]
            }

            X = pd.DataFrame([row])
            home_xg = model_home.predict(X)[0]
            away_xg = model_away.predict(X)[0]

            grid = predict_scoreline(home_xg, away_xg)
            pred_home, pred_away = best_scoreline_from_grid(grid)

            # ── Score it ──────────────────────────────────────────────
            if pred_home == actual_home and pred_away == actual_away:
                points = 3
            elif (pred_home > pred_away and actual_home > actual_away) or \
                 (pred_home == pred_away and actual_home == actual_away) or \
                 (pred_home < pred_away and actual_home < actual_away):
                points = 1
            else:
                points = 0

        except (IndexError, KeyError):
            pred_home, pred_away, points = np.nan, np.nan, 0

        results.append({
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "actual": f"{int(actual_home)}-{int(actual_away)}",
            "predicted": f"{pred_home}-{pred_away}",
            "points": points
        })

    results_df = pd.DataFrame(results)

    total_matches = len(results_df.dropna())
    total_points = results_df["points"].sum()
    exact_scores = (results_df["points"] == 3).sum()
    correct_outcomes = (results_df["points"] == 1).sum()
    wrong = (results_df["points"] == 0).sum()

    print(f"Matches predicted: {total_matches}")
    print(f"Exact scores:      {exact_scores} ({exact_scores/total_matches*100:.1f}%)")
    print(f"Correct outcomes:  {correct_outcomes} ({correct_outcomes/total_matches*100:.1f}%)")
    print(f"Wrong:             {wrong} ({wrong/total_matches*100:.1f}%)")
    print(f"Total points:      {total_points}")
    print(f"Points per match:  {total_points/total_matches:.2f}")

    return results_df


def predict_match(home_team, away_team, season, div, df_model, model_home, model_away, feature_cols, max_goals=6):
    """
    Predict scoreline probabilities for a given match.
    Uses the most recent rolling stats for each team.
    """

    # ── Get most recent stats for home team ──────────────────────────────
    home_stats = df_model[
        (df_model["HomeTeam"] == home_team) |
        (df_model["AwayTeam"] == home_team)
    ].sort_values("Date").iloc[-1]

    away_stats = df_model[
        (df_model["HomeTeam"] == away_team) |
        (df_model["AwayTeam"] == away_team)
    ].sort_values("Date").iloc[-1]

    # ── Build feature row ─────────────────────────────────────────────────
    row = {
        "home_goals_scored_avg":   home_stats["home_goals_scored_avg"],
        "home_goals_conceded_avg": home_stats["home_goals_conceded_avg"],
        "home_shots_avg":          home_stats["home_shots_avg"],
        "away_goals_scored_avg":   away_stats["away_goals_scored_avg"],
        "away_goals_conceded_avg": away_stats["away_goals_conceded_avg"],
        "away_shots_avg":          away_stats["away_shots_avg"],
        "home_league_points":      home_stats["home_league_points"],
        "home_league_gd":          home_stats["home_league_gd"],
        "away_league_points":      away_stats["away_league_points"],
        "away_league_gd":          away_stats["away_league_gd"],
        "h2h_mean_scored":         home_stats["h2h_mean_scored"],
        "h2h_mean_conceded":       home_stats["h2h_mean_conceded"],
        "h2h_has_history":         home_stats["h2h_has_history"],
        "home_goals_scored_overperformance":   home_stats["home_goals_scored_overperformance"],
        "away_goals_scored_overperformance":   away_stats["away_goals_scored_overperformance"],
        "home_goals_conceded_overperformance": home_stats["home_goals_conceded_overperformance"],
        "away_goals_conceded_overperformance": away_stats["away_goals_conceded_overperformance"],
        #"home_teams_home_advantage_scored": home_stats["home_teams_home_advantage_scored"],
        #"away_teams_home_advantage_scored": away_stats["away_teams_home_advantage_scored"]
    }

    X = pd.DataFrame([row])

    # ── Predict xG ────────────────────────────────────────────────────────
    home_xg = model_home.predict(X)[0]
    away_xg = model_away.predict(X)[0]

    # ── Poisson scoreline grid ────────────────────────────────────────────
    grid = predict_scoreline(home_xg, away_xg, max_goals)

    # ── Get top 5 scorelines ──────────────────────────────────────────────
    scorelines = []
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            scorelines.append((h, a, grid[h, a]))

    scorelines.sort(key=lambda x: x[2], reverse=True)

    print(f"\n{home_team} vs {away_team}")
    print(f"Predicted xG — Home: {home_xg:.2f}  Away: {away_xg:.2f}")
    print(f"\nTop 5 most likely scorelines:")
    for h, a, prob in scorelines[:5]:
        print(f"  {h}-{a}:  {prob*100:.1f}%")

    # ── Outcome probabilities ─────────────────────────────────────────────
    home_win = sum(grid[h, a] for h in range(max_goals+1) for a in range(max_goals+1) if h > a)
    draw     = sum(grid[h, a] for h in range(max_goals+1) for a in range(max_goals+1) if h == a)
    away_win = sum(grid[h, a] for h in range(max_goals+1) for a in range(max_goals+1) if h < a)

    print(f"\nOutcome probabilities:")
    print(f"  Home win: {home_win*100:.1f}%")
    print(f"  Draw:     {draw*100:.1f}%")
    print(f"  Away win: {away_win*100:.1f}%")

    return scorelines[0][:2]  # return most likely scoreline
