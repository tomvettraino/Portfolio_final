"""
Shared prediction code used by BOTH notebooks.

    from prediction import save_model, load_model, predict_match, score_predictions, ...

- save_model / load_model: write the trained models (+ the feature list they
  expect) to one file, and read them back, so live predictions never retrain.
- predict_scoreline, best_scoreline_from_grid: turn expected goals into scorelines.
- get_h2h_stats, calculate_points, score_predictions: evaluation.
- predict_match: predict one upcoming fixture.

Edit a function here once and both notebooks use the new version.
"""
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

MODEL_PATH = "models/score_model.joblib"


# ── Saving / loading the trained model ────────────────────────────────────
def save_model(model_home, model_away, feature_cols, path=MODEL_PATH):
    """Save both trained models and the feature list they were trained on."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(
        {
            "model_home": model_home,
            "model_away": model_away,
            "feature_cols": list(feature_cols),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
        path,
    )
    print(f"Saved {path}")


def load_model(path=MODEL_PATH):
    """Load what save_model wrote. Returns model_home, model_away, feature_cols."""
    saved = joblib.load(path)
    print(f"Loaded model trained at {saved['trained_at']}")
    return saved["model_home"], saved["model_away"], saved["feature_cols"]


# ── Prediction + evaluation functions (from the notebook) ─────────────────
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


def predict_match(home_team, away_team, df_model, model_home, model_away, feature_cols, max_goals=6):
    """
    Predict scoreline probabilities for ONE upcoming fixture.

    The fixture must already be in df_model as an unplayed row (no score yet).
    The live notebook does this with add_fixtures_to_results() before
    build_features(), so build_features calculates this game's features the
    same way it did for every training match:
      - home team's HOME form and away team's AWAY form (not the opponent's),
      - league points / goal difference up to and including the last game,
      - head-to-head from THIS pairing's previous meetings,
      - includes the most recent match (shift(1) only skips this unplayed game).

    (The old version took each team's last row, whether they were home or
    away in it. If a team's last game was away, it read the "home_..." columns,
    which belong to the OTHER team in that game. It also took h2h from that
    unrelated last game and missed the most recent result because of shift(1).)
    """

    # ── Find this fixture's row (unplayed = no full-time home goals yet) ──
    fixture_rows = df_model[
        (df_model["HomeTeam"] == home_team) &
        (df_model["AwayTeam"] == away_team) &
        (df_model["FTHG"].isna())
    ]
    if fixture_rows.empty:
        raise ValueError(
            f"{home_team} v {away_team} isn't in df_model as an upcoming fixture. "
            "Add it with add_fixtures_to_results() before build_features()."
        )
    fixture = fixture_rows.sort_values("Date").iloc[0]   # the next meeting if there are several

    # ── Build the feature row ─────────────────────────────────────────────
    # Take exactly the columns the saved model was trained on, in the same order.
    row = fixture[feature_cols].astype(float)

    # A team with no earlier home (or away) game in the data, e.g. a newly
    # promoted side, would have empty (NaN) form features and the model can't use them.
    missing = row[row.isna()].index.tolist()
    if missing:
        print(f"\nWARNING {home_team} v {away_team}: no data for {missing}. "
              "Filling with 0, so treat this prediction with care.")
        row = row.fillna(0)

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
