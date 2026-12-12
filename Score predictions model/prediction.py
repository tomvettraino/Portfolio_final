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

from features import name_map

MODEL_PATH = "models/score_model.joblib"
LOG_PATH = "prediction_log.csv"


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


def model_trained_at(path=MODEL_PATH):
    """When the saved model was trained, so each logged prediction says which model made it."""
    return joblib.load(path)["trained_at"]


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

    # ── The pick for the competition ──────────────────────────────────────
    # Not always the most likely score: best_scoreline_from_grid picks the score
    # with the most EXPECTED POINTS (3 exact / 1 right result), like the backtest.
    pick_home, pick_away = best_scoreline_from_grid(grid)
    print(f"\nPick (most expected points): {pick_home}-{pick_away}")

    # Return everything, so the notebook can save it in the prediction log.
    # Scores are kept as two numbers, not "1-0" text: Excel turns "1-0" into a date.
    top_home, top_away, top_prob = scorelines[0]
    return {
        "home_xg": round(float(home_xg), 3),
        "away_xg": round(float(away_xg), 3),
        "p_home": round(float(home_win), 4),
        "p_draw": round(float(draw), 4),
        "p_away": round(float(away_win), 4),
        "top_home": int(top_home),
        "top_away": int(top_away),
        "top_prob": round(float(top_prob), 4),
        "pick_home": int(pick_home),
        "pick_away": int(pick_away),
        "pick_prob": round(float(grid[pick_home, pick_away]), 4),
    }


# ── Prediction log ────────────────────────────────────────────────────────
# One CSV, one row per game. Written BEFORE kickoff (log_prediction), and the
# real score is filled in AFTER the game (update_results). This is the honest
# scorecard: a row is never changed after kickoff, apart from adding the result.
#
# Every column, in order. Empty ones get filled later (results after the game,
# news columns in later stages of the project).
LOG_COLUMNS = [
    # when / what
    "logged_at", "kickoff", "season", "div", "home", "away",
    # the model's prediction
    "model_trained_at", "home_xg", "away_xg", "p_home", "p_draw", "p_away",
    "top_home", "top_away", "top_prob", "pick_home", "pick_away", "pick_prob",
    # bookmaker odds before the game (optional, typed in by hand)
    "odds_home", "odds_draw", "odds_away", "odds_source",
    # filled in after the game by update_results
    "actual_home", "actual_away", "points", "result_correct",
    "closing_odds_home", "closing_odds_draw", "closing_odds_away",
    # news context (later stages: news, classifier, LLM summary)
    "news_items_kept", "news_items_relevant", "news_home_summary", "news_away_summary",
    "llm_model", "classifier_version",
]


def read_log(log_path=LOG_PATH):
    """The prediction log as a table (an empty one if it doesn't exist yet)."""
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
    else:
        log = pd.DataFrame(columns=LOG_COLUMNS)
    log = log.reindex(columns=LOG_COLUMNS)        # same columns, same order, every time
    # Times as real dates (also when the log is empty), so .dt and < work on them
    for col in ["kickoff", "logged_at"]:
        log[col] = pd.to_datetime(log[col])
    return log


def kickoff_time(game):
    """
    Kick-off as one date+time (UK time) from a fixtures row.
    API fixtures have a Time like "15:00". Hand-added ones may not: then we
    assume 12:00, so the row locks no later than the earliest normal kick-off.
    """
    time = game.get("Time")
    if not isinstance(time, str) or not time:
        print(f"  (no kick-off time for {game['HomeTeam']} v {game['AwayTeam']}, assuming 12:00)")
        time = "12:00"
    return pd.Timestamp(f"{game['Date']:%Y-%m-%d} {time}")


def log_prediction(game, result, season, trained_at, odds=None, log_path=LOG_PATH):
    """
    Save one prediction in the log.

    game:       one row of the fixtures table (Date, Time, HomeTeam, AwayTeam, Div)
    result:     the dict predict_match returns
    season:     e.g. "2026/27"
    trained_at: model_trained_at(), so we know which model made the prediction
    odds:       optional (home, draw, away, source), e.g. (2.10, 3.40, 3.50, "Bet365")
    """
    now = pd.Timestamp.now(tz="Europe/London").tz_localize(None)   # UK time, like kickoff
    kickoff = kickoff_time(game)

    new_row = {
        "logged_at": now.floor("s"),
        "kickoff": kickoff,
        "season": season,
        "div": game["Div"],
        "home": game["HomeTeam"],
        "away": game["AwayTeam"],
        "model_trained_at": trained_at,
        **result,                                 # home_xg, p_home, pick_home, ...
    }
    if odds is not None:
        new_row["odds_home"], new_row["odds_draw"], new_row["odds_away"], new_row["odds_source"] = odds

    log = read_log(log_path)

    # Is this game already in the log? (same teams, same kick-off DAY:
    # the time can move, e.g. when a game is picked for TV)
    same_game = (
        (log["home"] == new_row["home"]) &
        (log["away"] == new_row["away"]) &
        (log["kickoff"].dt.normalize() == kickoff.normalize())
    )

    # ── TODO (you): the "replace before kickoff, lock after" rule ─────────
    # Three cases:
    #   1. same_game.any() is False  -> new game: just add the row (below).
    #   2. it's already logged and `now` is BEFORE kickoff -> remove the old
    #      row, so the newest prediction replaces it (no duplicates).
    #   3. it's already logged and `now` is AT/AFTER kickoff -> the row is
    #      locked: print a message and `return` without changing anything.
    # Hints: `log = log[~same_game]` keeps every row EXCEPT this game
    #        (~ means "not"). Compare times with `now >= kickoff`.


    if same_game.any():
        if now >= kickoff:
            print(f"  {new_row['home']} v {new_row['away']} (kickoff {kickoff:%H:%M}): locked.")
            return
        log = log[~same_game]

    new = pd.DataFrame([new_row])
    log = new if log.empty else pd.concat([log, new], ignore_index=True)
    log = log.reindex(columns=LOG_COLUMNS).sort_values("kickoff")
    log.to_csv(log_path, index=False)
    print(f"Logged {new_row['home']} v {new_row['away']} "
          f"(pick {new_row['pick_home']}-{new_row['pick_away']}) in {log_path}")


def update_results(df_results, log_path=LOG_PATH):
    """
    Fill in the real score for logged games that have been played.

    df_results: the results table from load_data() (step 1 of the live notebook).
    Adds actual_home/actual_away, points (3 exact / 1 right result / 0, using
    calculate_points), result_correct and the closing odds (AvgH/AvgD/AvgA).
    """
    log = read_log(log_path)
    if log.empty:
        print("The prediction log is empty: nothing to update.")
        return log

    # Only games with a score (df from the live notebook also holds the upcoming
    # games, with no score), and the same team names as the log ("QPR" -> ...)
    results = df_results.dropna(subset=["FTHG", "FTAG"])
    results = results.replace({"HomeTeam": name_map, "AwayTeam": name_map})
    now = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    log["result_correct"] = log["result_correct"].astype(object)   # so it can hold True/False

    filled = 0
    for i, row in log[log["actual_home"].isna()].iterrows():
        played = results[
            (results["HomeTeam"] == row["home"]) &
            (results["AwayTeam"] == row["away"]) &
            (results["Date"].dt.normalize() == row["kickoff"].normalize())
        ]
        if played.empty:
            # Normal for a game that hasn't happened yet, or whose result isn't
            # on football-data.co.uk yet (it can take a day or two).
            if now - row["kickoff"] > pd.Timedelta(days=4):
                print(f"  No result yet for {row['home']} v {row['away']} on "
                      f"{row['kickoff']:%d %b}: postponed or moved to another date?")
            continue

        game = played.iloc[0]
        actual_home, actual_away = int(game["FTHG"]), int(game["FTAG"])
        points = calculate_points(row["pick_home"], row["pick_away"], actual_home, actual_away)

        log.loc[i, "actual_home"] = actual_home
        log.loc[i, "actual_away"] = actual_away
        log.loc[i, "points"] = points
        log.loc[i, "result_correct"] = points >= 1
        log.loc[i, "closing_odds_home"] = game["AvgH"]
        log.loc[i, "closing_odds_draw"] = game["AvgD"]
        log.loc[i, "closing_odds_away"] = game["AvgA"]
        filled += 1
        print(f"  {row['home']} {actual_home}-{actual_away} {row['away']}: "
              f"picked {row['pick_home']:.0f}-{row['pick_away']:.0f}, {points} point(s)")

    log.to_csv(log_path, index=False)
    print(f"Filled in {filled} result(s).")
    return log


def log_summary(log_path=LOG_PATH):
    """
    How the logged predictions have done so far.

    ── TODO (you) ──────────────────────────────────────────────────────────
    Use only games that have a result: log[log["points"].notna()]
    Print:
      - games scored, total points, points per game
      - exact scores (points == 3) and right results (points >= 1), as counts and %
      - the model's average probability for the outcome that actually happened.
        For each game: p_home if actual_home > actual_away, p_draw if equal,
        else p_away. (np.where or np.select are handy for this.) Higher is better;
        always guessing 1/3 each would score 0.333.
    Return the summary as a dict, so it can go in the README later.
    """
    log = read_log(log_path)
    played = log[log["points"].notna()]
    total_points = played["points"].sum()
    total_games = len(played)

    # Guard clause: nothing to summarise, so stop here
    if total_games == 0:
        print("No games with results yet.")
        return {}

    points_per_game = total_points / total_games   # safe: total_games is at least 1 here

    print(
        f"Games scored: {total_games}, total points: {total_points:.0f}, "
        f"points per game: {points_per_game:.2f}"
        )

    # A mask is True/False per game; .sum() counts the Trues
    exact = (played["points"] == 3).sum()
    right_result = (played["points"] >= 1).sum()   # exact scores got the result right too
    print(f"Exact scores:   {exact}  ({exact / total_games * 100:.0f}%)")
    print(f"Right result:   {right_result}  ({right_result / total_games * 100:.0f}%)")

    # The probability the model gave to what actually happened, per game.
    # np.select goes row by row and takes the value for the FIRST condition
    # that is True; if none are, it takes the default.
    prob_of_actual = np.select(
        [played["actual_home"] > played["actual_away"],     # home win  -> p_home
         played["actual_home"] == played["actual_away"]],   # draw      -> p_draw
        [played["p_home"], played["p_draw"]],
        default=played["p_away"],                           # otherwise -> p_away
    )
    avg_prob = prob_of_actual.mean()
    print(f"Avg probability of the actual outcome: {avg_prob:.3f}  (random guessing = 0.333)")

    # Also return the numbers, so they can go in the README later
    return {
        "games": total_games,
        "points": int(total_points),
        "points_per_game": round(float(points_per_game), 2),
        "exact_scores": int(exact),
        "right_results": int(right_result),
        "avg_prob_actual": round(float(avg_prob), 3),
    }