"""
Step 2: build the model features from the raw match data.

    python features.py

Input:  data/football_data.csv   (from data.py)
Output: data/df_model.pkl        (every match + all feature columns)

This is the feature part of the notebook's big modelling cell, unchanged.
The .pkl format is used instead of .csv so column types (like Date being a
real date) come back exactly as they were saved.
"""
import numpy as np
import pandas as pd

from config import RAW_DATA_PATH, FEATURES_PATH, name_map


# ── Rolling stats for HOME team ───────────────────────────────────────────
def rolling_team_stats(df, team_col, goals_for_col, goals_against_col, shots_col, prefix, n=5):
    """Calculate rolling averages for a team across all their matches"""
    results = []

    for team in df[team_col].unique():
        team_matches = df[df[team_col] == team].copy()
        team_matches[f"{prefix}_goals_scored_avg"] = (
            team_matches[goals_for_col].shift(1).ewm(span=n, min_periods=1).mean()
        )
        team_matches[f"{prefix}_goals_conceded_avg"] = (
            team_matches[goals_against_col].shift(1).ewm(span=n, min_periods=1).mean()
        )
        team_matches[f"{prefix}_shots_avg"] = (
            team_matches[shots_col].shift(1).ewm(span=n, min_periods=1).mean()
        )
        team_matches[f"{prefix}_std_goals_scored"] = (
            team_matches[goals_for_col].shift(1).rolling(n, min_periods=1).std()
        )
        team_matches[f"{prefix}_std_goals_conceded"] = (
            team_matches[goals_against_col].shift(1).rolling(n, min_periods=1).std()
        )
        results.append(team_matches)

    return pd.concat(results).sort_values("Date")


def get_points_and_gd(row, team):
    if team == row["HomeTeam"]:
        team_goals = row["FTHG"]
        opp_goals = row["FTAG"]
    else:
        team_goals = row["FTAG"]
        opp_goals = row["FTHG"]

    if team_goals > opp_goals:
        points = 3
    elif team_goals == opp_goals:
        points = 1
    else:
        points = 0

    goal_diff = team_goals - opp_goals

    return points, goal_diff


def build_features(df):
    # Sort all matches by date first
    df_sorted = df.sort_values("Date").reset_index(drop=True)

    df_sorted["HomeTeam"] = df_sorted["HomeTeam"].replace(name_map)
    df_sorted["AwayTeam"] = df_sorted["AwayTeam"].replace(name_map)

    # Home team rolling stats
    home_rolling = rolling_team_stats(
        df_sorted, "HomeTeam", "FTHG", "FTAG", "HS", "home"
    )[["Date", "HomeTeam", "home_goals_scored_avg", "home_goals_conceded_avg", "home_shots_avg", "home_std_goals_scored", "home_std_goals_conceded"]]

    # Away team rolling stats
    away_rolling = rolling_team_stats(
        df_sorted, "AwayTeam", "FTAG", "FTHG", "AS", "away"
    )[["Date", "AwayTeam", "away_goals_scored_avg", "away_goals_conceded_avg", "away_shots_avg", "away_std_goals_scored", "away_std_goals_conceded"]]

    # Home team long-window rolling stats (baseline for mean-regression signal)
    home_rolling_long = rolling_team_stats(
        df_sorted, "HomeTeam", "FTHG", "FTAG", "HS", "home_long", n=8
    )[["Date", "HomeTeam", "home_long_goals_scored_avg", "home_long_goals_conceded_avg", "home_long_shots_avg"]]

    # Away team long-window rolling stats
    away_rolling_long = rolling_team_stats(
        df_sorted, "AwayTeam", "FTAG", "FTHG", "AS", "away_long", n=8
    )[["Date", "AwayTeam", "away_long_goals_scored_avg", "away_long_goals_conceded_avg", "away_long_shots_avg"]]

    # ── Join rolling stats onto main dataframe ────────────────────────────
    df_model = df_sorted.merge(home_rolling, on=["Date", "HomeTeam"], how="left")
    df_model = df_model.merge(away_rolling, on=["Date", "AwayTeam"], how="left")
    df_model = df_model.merge(home_rolling_long, on=["Date", "HomeTeam"], how="left")
    df_model = df_model.merge(away_rolling_long, on=["Date", "AwayTeam"], how="left")

    df_model["HomeTeam"] = df_model["HomeTeam"].replace(name_map)
    df_model["AwayTeam"] = df_model["AwayTeam"].replace(name_map)

    print(df_model.shape)

    #adding mean regression features
    df_model["home_goals_scored_overperformance"] = df_model["home_goals_scored_avg"] - df_model["home_long_goals_scored_avg"]
    df_model["away_goals_scored_overperformance"] = df_model["away_goals_scored_avg"] - df_model["away_long_goals_scored_avg"]
    df_model["home_goals_conceded_overperformance"] = df_model["home_goals_conceded_avg"] - df_model["home_long_goals_conceded_avg"]
    df_model["away_goals_conceded_overperformance"] = df_model["away_goals_conceded_avg"] - df_model["away_long_goals_conceded_avg"]

    # adding the league points and goal difference in here
    results = []

    for season in df_model["season"].unique():

        for team in df_model["HomeTeam"].unique():
            team_matches = df_model[((df_model["HomeTeam"] == team) | (df_model["AwayTeam"] == team)) & (df_model["season"] == season)].sort_values("Date")
            team_matches["team"] = team

            points_list = []
            gd_list = []

            for index, row in team_matches.iterrows():
                points, gd = get_points_and_gd(row, team)
                points_list.append(points)
                gd_list.append(gd)

            team_matches["league_points"] = pd.Series(points_list).cumsum().shift(1).values
            team_matches["league_gd"] = pd.Series(gd_list).cumsum().shift(1).values

            results.append(team_matches)
    league_position_df = pd.concat(results)

    home_league = league_position_df[league_position_df["team"] == league_position_df["HomeTeam"]]
    away_league = league_position_df[league_position_df["team"] == league_position_df["AwayTeam"]]

    df_model = df_model.merge(
        home_league[["HomeTeam", "season", "Date", "league_points", "league_gd"]].rename(columns={"league_points": "home_league_points", "league_gd": "home_league_gd"}),
        on=["HomeTeam", "season", "Date"], how="left"
    )

    df_model = df_model.merge(
        away_league[["AwayTeam", "season", "Date", "league_points", "league_gd"]].rename(columns={"league_points": "away_league_points", "league_gd": "away_league_gd"}),
        on=["AwayTeam", "season", "Date"], how="left"
    )

    print(df_model.shape)

    for col in ["home_league_points", "home_league_gd", "away_league_points", "away_league_gd"]:
        df_model[col] = pd.to_numeric(df_model[col], errors="coerce")

    # ── Rename problem columns ────────────────────────────────────────────
    df_model = df_model.rename(columns={
        "Avg>2.5": "Avg_over_2_5",
        "Avg<2.5": "Avg_under_2_5"
    })

    # -- add the h2h features
    mean_scored = []
    mean_conceded = []
    has_h2h_history = []

    for index, row in df_model.iterrows():
        home_team = row["HomeTeam"]
        away_team = row["AwayTeam"]

        trying = df_model[(df_model["HomeTeam"] == home_team) & (df_model["AwayTeam"] == away_team) & (df_model["Date"] < row["Date"])  | (df_model["AwayTeam"] == home_team) & (df_model["HomeTeam"] == away_team) & (df_model["Date"] < row["Date"]) ].sort_values("Date").iloc[-2:]

        if len(trying) >= 2:
            h2h_scored = np.where(trying["HomeTeam"] == home_team, trying["FTHG"], trying["FTAG"])
            h2h_conceded = np.where(trying["HomeTeam"] == home_team, trying["FTAG"], trying["FTHG"])

            mean_scored.append(h2h_scored.mean())
            mean_conceded.append(h2h_conceded.mean())
            has_h2h_history.append(1)

        elif len(trying) == 1:
            single_row = trying.iloc[0]

            if single_row["HomeTeam"] == home_team:
                h2h_scored = single_row["FTHG"]
                h2h_conceded = single_row["FTAG"]
            else:
                h2h_scored = single_row["FTAG"]
                h2h_conceded = single_row["FTHG"]

            mean_scored.append(h2h_scored)
            mean_conceded.append(h2h_conceded)
            has_h2h_history.append(0)

        else:
            mean_scored.append(0)  # Use home team's average scored if no history
            mean_conceded.append(0) # Use home team's average conceded if no history
            has_h2h_history.append(0)

    df_model["h2h_mean_scored"] = mean_scored
    df_model["h2h_mean_conceded"] = mean_conceded
    df_model["h2h_has_history"] = has_h2h_history

    # (The commented-out home-advantage / merge_asof experiment from the
    #  notebook is kept in experiments/notebook_experiments.py)

    return df_model


def main():
    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["Date"])
    df_model = build_features(df)
    df_model.to_pickle(FEATURES_PATH)
    print(f"\nSaved {len(df_model)} rows x {df_model.shape[1]} columns to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
