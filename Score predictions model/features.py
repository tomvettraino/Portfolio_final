"""
Shared data + feature code used by BOTH notebooks.

    from features import load_data, build_features

    df = load_data(seasons)          # download football-data.co.uk results
    df_model = build_features(df)    # rolling form, league points, h2h, ...

Change a feature here once and both development.ipynb and
live_predictions.ipynb pick it up. After changing this file, restart the
notebook kernel (or re-run the autoreload cell) so the change is loaded.
"""
import numpy as np
import pandas as pd


name_map = {
    'Bristol Rvs': 'Bristol Rovers', 'Cambridge': 'Cambridge United',
    'Lincoln': 'Lincoln City', 'Man City': 'Manchester City',
    'Man United': 'Manchester United', "Nott'm Forest": 'Nottingham Forest',
    'Peterboro': 'Peterborough', 'QPR': 'Queens Park Rangers',
    'Sheffield Weds': 'Sheffield Wednesday', 'Stockport': 'Stockport County',
    'West Brom': 'West Bromwich Albion'
}

keep_cols = [
    "Div", "Date", "Time", "HomeTeam", "AwayTeam", "season",
    "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
    "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA", "Avg>2.5", "Avg<2.5"
]


# ── Data loading ──────────────────────────────────────────────────────────
def load_season(season_str, season_year):
    urls = {
        "E0": f"https://www.football-data.co.uk/mmz4281/{season_str}/E0.csv",
        "E1": f"https://www.football-data.co.uk/mmz4281/{season_str}/E1.csv",
        "E2": f"https://www.football-data.co.uk/mmz4281/{season_str}/E2.csv",
    }

    dfs = []
    for div, url in urls.items():
        try:
            df = pd.read_csv(url).copy()
            df["season"] = season_year
            dfs.append(df)
            print(f"Loaded {div} {season_year}: {len(df)} rows")

        except Exception as e:
            print(f"Skipping {div} {season_year}: {e}")

    return pd.concat(dfs, ignore_index=True)


def load_data(seasons):
    all_data = pd.concat([load_season(s, y) for s, y in seasons], ignore_index=True)

    # Keep only the columns we want
    df = all_data[keep_cols].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Drop rows with no result yet (future fixtures)
    df = df.dropna(subset=["FTHG", "FTAG"])

    df.to_csv("football_data.csv", index=False)
    return df


# ── Feature building ──────────────────────────────────────────────────────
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

    return df_model


# ── Upcoming fixtures (for live predictions) ──────────────────────────────
# football-data.co.uk publishes the next few days of fixtures for all its
# leagues in ONE file, in the same column format as the results files
# (Div, Date, Time, HomeTeam, AwayTeam, odds...). The goal columns (FTHG,
# FTAG) are missing because the games haven't been played yet.
# The site usually refreshes this file a couple of times a week, so a game
# can be missing if it was added late: then use the manual list in the notebook.
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"


def load_upcoming_fixtures(teams=("Norwich", "Ipswich"), days_ahead=5,
                           divisions=("E0", "E1", "E2"), today=None):
    """
    Download fixtures.csv and keep only games that:
      - are in the leagues we model (E0 = Premier League, E1 = Championship, E2 = League One)
      - involve one of `teams` (home OR away)
      - kick off between today and `days_ahead` days from now.
    There is no "one game a week" assumption: midweek games are picked up too.
    Returns a DataFrame with Div, Date, Time, HomeTeam, AwayTeam (empty if none).
    """
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    last_day = today + pd.Timedelta(days=days_ahead)

    # encoding="utf-8-sig" removes an invisible character the site sometimes
    # puts at the very start of the file (otherwise "Div" can be read as "﻿Div")
    fixtures = pd.read_csv(FIXTURES_URL, encoding="utf-8-sig")
    fixtures["Date"] = pd.to_datetime(fixtures["Date"], dayfirst=True)   # dates are DD/MM/YYYY

    # Use the same team names as the results data (e.g. "Nott'm Forest" -> "Nottingham Forest")
    fixtures["HomeTeam"] = fixtures["HomeTeam"].replace(name_map)
    fixtures["AwayTeam"] = fixtures["AwayTeam"].replace(name_map)

    upcoming = fixtures[
        fixtures["Div"].isin(divisions)
        & (fixtures["HomeTeam"].isin(teams) | fixtures["AwayTeam"].isin(teams))
        & (fixtures["Date"] >= today)
        & (fixtures["Date"] <= last_day)
    ]
    upcoming = upcoming[["Div", "Date", "Time", "HomeTeam", "AwayTeam"]].sort_values("Date")

    if upcoming.empty:
        print(f"No {' or '.join(teams)} games in fixtures.csv between "
              f"{today:%a %d %b} and {last_day:%a %d %b}. "
              "(The file covers only the next few days; add a game by hand if it's missing.)")
    else:
        print("Upcoming fixtures found:")
        print(upcoming.to_string(index=False))

    return upcoming.reset_index(drop=True)


def add_fixtures_to_results(df, fixtures, season):
    """
    Add upcoming fixtures to the results table as rows with NO score yet.

    Why: build_features works out each row's features from the matches BEFORE
    that row (that's what .shift(1) does). So if we add tomorrow's game as a
    row, build_features gives it form, league points and head-to-head that
    include every match already played, including the most recent one.
    That is exactly the feature row the model needs for the prediction.

    `season` must match the season label used in `seasons`, e.g. "2026/27",
    so league points keep adding up within the current season.
    """
    new_rows = fixtures[["Div", "Date", "Time", "HomeTeam", "AwayTeam"]].copy()

    # If a game has already been played and is in the results (e.g. it was
    # today), don't add it again as an upcoming fixture.
    already_played = new_rows.merge(df[["Date", "HomeTeam", "AwayTeam"]], how="inner")
    if not already_played.empty:
        print("Already played, skipping:", list(zip(already_played["HomeTeam"], already_played["AwayTeam"])))
        new_rows = new_rows.merge(df[["Date", "HomeTeam", "AwayTeam"]], how="left", indicator=True)
        new_rows = new_rows[new_rows["_merge"] == "left_only"].drop(columns="_merge")
    new_rows["season"] = season
    new_rows["is_fixture"] = True          # marks rows that haven't been played

    played = df.copy()
    played["is_fixture"] = False

    # Columns like FTHG/FTAG don't exist in new_rows, so pandas fills them with NaN (= no score yet)
    combined = pd.concat([played, new_rows], ignore_index=True)
    return combined.sort_values("Date").reset_index(drop=True)
