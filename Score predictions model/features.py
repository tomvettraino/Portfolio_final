"""
Shared data + feature code used by BOTH notebooks.

    from features import load_data, build_features

    df = load_data(seasons)          # download football-data.co.uk results
    df_model = build_features(df)    # rolling form, league points, h2h, ...

Change a feature here once and both development.ipynb and
live_predictions.ipynb pick it up. After changing this file, restart the
notebook kernel (or re-run the autoreload cell) so the change is loaded.
"""
import difflib
import io
import time
import os
import re

import numpy as np
import pandas as pd
import requests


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
# ── Downloading with a time limit ─────────────────────────────────────────
# pd.read_csv(url) has no time limit: if the website stops answering halfway,
# Python waits forever (and on Windows even Interrupt can take minutes).
# So we download with requests, which gives up after `timeout` seconds,
# try again a couple of times, and only then hand the file to pandas.
def download_csv(url, timeout=30, tries=3, **read_csv_args):
    for attempt in range(1, tries + 1):
        print(f"  downloading {url} (try {attempt})...", flush=True)   # flush = show it straight away
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return pd.read_csv(io.BytesIO(response.content), **read_csv_args)
        except Exception as e:
            print(f"  failed: {e}", flush=True)
            if attempt == tries:
                raise                      # give up: the caller prints "Skipping ..."
            time.sleep(2)                  # short pause before trying again


# Finished seasons never change, so we save a copy of each downloaded file in
# this folder and read it from disk next time instead of downloading again.
# (The folder is in .gitignore. Delete it to force fresh downloads.)
CACHE_DIR = "data_cache"


def load_season(season_str, season_year, use_cache=False):
    """
    Load one season of E0/E1/E2 results.
    use_cache=True: read from data_cache/ if we've downloaded it before
    (only for finished seasons; the current season is always downloaded).
    """
    dfs = []
    for div in ["E0", "E1", "E2"]:
        url = f"https://www.football-data.co.uk/mmz4281/{season_str}/{div}.csv"
        cache_file = os.path.join(CACHE_DIR, f"{season_str}_{div}.csv")
        try:
            if use_cache and os.path.exists(cache_file):
                df = pd.read_csv(cache_file)
                where = "from cache"
            else:
                df = download_csv(url)
                where = "downloaded"
                if use_cache:                               # save it for next time
                    os.makedirs(CACHE_DIR, exist_ok=True)
                    df.to_csv(cache_file, index=False)
            df["season"] = season_year
            dfs.append(df)
            print(f"Loaded {div} {season_year}: {len(df)} rows ({where})", flush=True)

        except Exception as e:
            print(f"Skipping {div} {season_year}: {e}")

    return pd.concat(dfs, ignore_index=True)


def load_data(seasons):
    # Every season except the last one in the list is finished, so it can be cached.
    last = len(seasons) - 1
    all_data = pd.concat(
        [load_season(s, y, use_cache=(i < last)) for i, (s, y) in enumerate(seasons)],
        ignore_index=True,
    )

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
    start = time.time()
    def progress(step):
        # Prints e.g. "[build_features 3.2s] league points..." so a stall shows where
        print(f"[build_features {time.time() - start:.1f}s] {step}", flush=True)

    progress(f"start, {len(df)} matches")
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

    progress("rolling form done, joining")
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

    progress("league points and goal difference...")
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

    progress("head-to-head...")
    # ── Head-to-head features ─────────────────────────────────────────────
    # For each match: how many goals the home team scored / conceded in the
    # last 2 meetings of these two teams (home or away), before this match.
    # Rather than searching the whole table once per match (slow), we put
    # every pairing's matches next to each other in date order and look one
    # and two rows back with .shift(), which pandas does in one go.
    df_model["h2h_mean_scored"], df_model["h2h_mean_conceded"], df_model["h2h_has_history"] = \
        head_to_head_features(df_model)

    # Safety check: joins should never add rows. If they did, two rows share
    # the same date and team, which multiplies rows (and slows everything).
    if len(df_model) != len(df):
        print(f"WARNING: build_features started with {len(df)} rows and ended with "
              f"{len(df_model)}. Look for a team with two games on the same date.")
    progress("done")
    return df_model


def head_to_head_features(df):
    """
    Returns three columns (scored, conceded, has_history), same results as
    the old row-by-row loop:
      2+ earlier meetings -> mean of the last 2, has_history = 1
      1 earlier meeting   -> that meeting's goals, has_history = 0
      none                -> 0, 0, has_history = 0
    Goals are always from the point of view of THIS match's home team.
    """
    # reset_index: number the rows 0, 1, 2... so we can put them back in order at the end
    h = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].reset_index(drop=True)
    h["HomeTeam"] = h["HomeTeam"].astype(str)
    h["AwayTeam"] = h["AwayTeam"].astype(str)

    # 1. A label for the pairing that ignores who is at home:
    #    Norwich v Ipswich and Ipswich v Norwich both get "Ipswich|Norwich"
    #    (the two names in alphabetical order).
    home_first = h["HomeTeam"] < h["AwayTeam"]                # True if the home name comes first A-Z
    team_a = h["HomeTeam"].where(home_first, h["AwayTeam"])   # alphabetically first team
    team_b = h["AwayTeam"].where(home_first, h["HomeTeam"])   # the other team
    h["pair"] = team_a + "|" + team_b

    # 2. Goals for team_a and team_b in each match, whoever was at home.
    a_is_home = h["HomeTeam"] == team_a
    h["a_goals"] = np.where(a_is_home, h["FTHG"], h["FTAG"])
    h["b_goals"] = np.where(a_is_home, h["FTAG"], h["FTHG"])

    # 3. Sort so each pairing's matches sit together, oldest first.
    h = h.sort_values(["pair", "Date"], kind="stable")
    by_pair = h.groupby("pair")

    # 4. Look back within each pairing: shift(1) = previous meeting,
    #    shift(2) = the one before. The first meeting gets NaN (nothing before).
    a_prev1, a_prev2 = by_pair["a_goals"].shift(1), by_pair["a_goals"].shift(2)
    b_prev1, b_prev2 = by_pair["b_goals"].shift(1), by_pair["b_goals"].shift(2)
    n_before = by_pair.cumcount()          # how many earlier meetings: 0, 1, 2, 3...

    # 5. Turn "team_a / team_b" back into "this match's home team / away team".
    home_is_a = h["HomeTeam"] == team_a.loc[h.index]
    scored_1   = np.where(home_is_a, a_prev1, b_prev1)
    scored_2   = np.where(home_is_a, a_prev2, b_prev2)
    conceded_1 = np.where(home_is_a, b_prev1, a_prev1)
    conceded_2 = np.where(home_is_a, b_prev2, a_prev2)

    # 6. Apply the rules from the docstring.
    two_or_more = n_before >= 2
    one = n_before == 1
    scored   = np.select([two_or_more, one], [(scored_1 + scored_2) / 2, scored_1], default=0)
    conceded = np.select([two_or_more, one], [(conceded_1 + conceded_2) / 2, conceded_1], default=0)
    has_history = two_or_more.astype(int)

    # 7. Put the rows back in the table's original order before returning.
    result = pd.DataFrame({"scored": scored, "conceded": conceded, "has": has_history}, index=h.index)
    result = result.sort_index()           # back to row order 0, 1, 2...
    return result["scored"].values, result["conceded"].values, result["has"].values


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
    try:
        fixtures = download_csv(FIXTURES_URL, encoding="utf-8-sig")
    except Exception as e:
        print(f"Couldn't download fixtures.csv ({e}). Carrying on without it.")
        return pd.DataFrame(columns=["Div", "Date", "Time", "HomeTeam", "AwayTeam"])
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
    # (name_map first, so both lists use the same team names before comparing)
    played_games = df[["Date", "HomeTeam", "AwayTeam"]].replace({"HomeTeam": name_map, "AwayTeam": name_map})
    new_rows = new_rows.replace({"HomeTeam": name_map, "AwayTeam": name_map})
    new_rows = new_rows.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"])
    check = new_rows.merge(played_games.drop_duplicates(), how="left", indicator=True)
    already_played = check[check["_merge"] == "both"]
    if not already_played.empty:
        print("Already played, skipping:", list(zip(already_played["HomeTeam"], already_played["AwayTeam"])))
    new_rows = check[check["_merge"] == "left_only"].drop(columns="_merge")
    new_rows["season"] = season
    new_rows["is_fixture"] = True          # marks rows that haven't been played

    played = df.copy()
    played["is_fixture"] = False

    # Columns like FTHG/FTAG don't exist in new_rows, so pandas fills them with NaN (= no score yet)
    combined = pd.concat([played, new_rows], ignore_index=True)
    return combined.sort_values("Date").reset_index(drop=True)


# ── Upcoming fixtures from the football-data.org API ──────────────────────
# fixtures.csv only covers the next few days and isn't updated every day,
# so games (especially midweek ones) can be missing. football-data.org is a
# free API (a different site from football-data.co.uk!) that has the whole
# season's schedule, kept up to date when games are moved for TV.
#
# Free plan: Premier League + Championship (NOT League One), 10 requests a
# minute. We make 2 requests (one per league) each time the notebook runs.
#
# It needs a free API key (a password for the API):
#   1. Register at https://www.football-data.org/client/register
#   2. The key arrives by email.
#   3. Create a text file called football_data_api_key.txt in the
#      "Score predictions model" folder and paste the key in it (just the key).
# That file is in .gitignore, so git never uploads your key to GitHub.
# (Alternatively set an environment variable FOOTBALL_DATA_API_KEY.)
API_KEY_FILE = "football_data_api_key.txt"
API_BASE = "https://api.football-data.org/v4"

# API competition code -> the division code used in our results data
API_COMPETITIONS = {"PL": "E0", "ELC": "E1"}

# Club names the automatic matching below can't work out on its own:
# simplified API name -> our name. Add to this if you see a warning.
api_name_overrides = {
    "wolverhampton": "Wolves",
    "brighton": "Brighton",
    "tottenham": "Tottenham",
    "bournemouth": "Bournemouth",
    "preston north end": "Preston",
    "plymouth argyle": "Plymouth",
    "milton keynes dons": "Milton Keynes Dons",
}


def get_api_key():
    """
    Read the API key from the environment variable, or else from the key file.
    Returns None (and says why) if there's no key or it's empty.
    """
    key = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip()
    if key:
        return key

    full_path = os.path.abspath(API_KEY_FILE)   # the exact place Python looks
    if not os.path.exists(full_path):
        print(f"No API key found at {full_path}")
        return None
    # encoding="utf-8-sig": Windows Notepad sometimes saves an invisible
    # character at the start of the file (a "BOM"); this removes it.
    # .strip() removes spaces and the newline at the end, and any quotes.
    with open(full_path, encoding="utf-8-sig") as f:
        key = f.read().strip().strip('"').strip("'").strip()
    if not key:
        print(f"The API key file is empty: {full_path} (is it saved?)")
        return None
    return key


def basic_name(name):
    """Lower-case, "&" -> "and", and drop "FC"/"AFC": "Manchester City FC" -> "manchester city"."""
    name = name.lower().replace("&", "and")
    name = re.sub(r"\b(a?fc)\b", "", name)
    return re.sub(r"\s+", " ", name).strip()


def simplify_name(name):
    """
    basic_name, then drop an ending like City/Town/United, so the API's
    "Norwich City FC" and our "Norwich" both become "norwich".
    """
    name = basic_name(name)
    for ending in [" and hove albion", " city", " town", " united", " rovers",
                   " athletic", " wanderers", " hotspur", " county", " albion", " argyle"]:
        if name.endswith(ending):
            return name[: -len(ending)]
    return name


def to_our_team_name(api_name, our_names):
    """
    Translate an API club name to the name used in our results data.
    our_names = every team name in the results data.
    Returns None if there's no safe match (then we print a warning).
    """
    # 1. Exact match, ignoring capitals and "FC" ("Manchester City FC" -> "Manchester City")
    exact = {basic_name(n): n for n in our_names}
    if basic_name(api_name) in exact:
        return exact[basic_name(api_name)]

    key = simplify_name(api_name)

    # 2. Names we've told it about by hand
    if key in api_name_overrides:
        return api_name_overrides[key]

    # 3. Match on the simplified name ("norwich"), but only when exactly one of
    #    our teams simplifies to it. Otherwise "Manchester City" and
    #    "Manchester United" would both be "manchester" and could get mixed up.
    simple = {}
    for n in our_names:
        simple.setdefault(simplify_name(n), []).append(n)
    if key in simple and len(simple[key]) == 1:
        return simple[key][0]

    # 4. Closest spelling, only if it's very similar (cutoff 0.85)
    unique = [k for k, v in simple.items() if len(v) == 1]
    close = difflib.get_close_matches(key, unique, n=1, cutoff=0.85)
    return simple[close[0]][0] if close else None


def load_fixtures_from_api(our_names, teams=("Norwich", "Ipswich"), days_ahead=5, today=None):
    """
    Same output as load_upcoming_fixtures (Div, Date, Time, HomeTeam, AwayTeam),
    but from the football-data.org API. Returns an empty table if there's no
    API key or the request fails, so the notebook still runs on fixtures.csv.
    """
    empty = pd.DataFrame(columns=["Div", "Date", "Time", "HomeTeam", "AwayTeam"])
    key = get_api_key()
    if key is None:
        print("Skipping the football-data.org API (no key).")
        return empty
    # Show only the start and length of the key, never the whole thing,
    # so you can check it was read correctly (keys are 32 characters).
    print(f"Using API key {key[:4]}... ({len(key)} characters)")

    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    last_day = today + pd.Timedelta(days=days_ahead)

    # One request for both leagues: /v4/matches with a list of competitions
    # (the codes in API_COMPETITIONS, e.g. "PL,ELC") and a date range.
    print(f"  asking football-data.org for {','.join(API_COMPETITIONS)} fixtures...", flush=True)
    response = None                           # so we know if a reply arrived
    try:
        response = requests.get(
            API_BASE + "/matches",
            headers={"X-Auth-Token": key},              # this is how the API checks your key
            params={"competitions": ",".join(API_COMPETITIONS),
                    "dateFrom": f"{today:%Y-%m-%d}", "dateTo": f"{last_day:%Y-%m-%d}"},
            timeout=20,
        )
        response.raise_for_status()                     # turns an error reply (e.g. bad key) into an exception
        matches = response.json()["matches"]
    except Exception as e:
        print(f"API request failed: {e}")
        # The API explains what went wrong in its reply, so print that too.
        if response is not None:
            print(f"  API says: {response.text[:300]}")
        print("  To see what your key can access, run: from features import api_diagnostics; api_diagnostics()")
        matches = []

    rows = []
    for match in matches:
        div = API_COMPETITIONS.get(match["competition"]["code"])
        if div is None:                             # a league we don't model
            continue
        # Only games not played yet (SCHEDULED = no kick-off time yet, TIMED = time confirmed)
        if match["status"] not in ("SCHEDULED", "TIMED"):
            continue

        home = to_our_team_name(match["homeTeam"]["name"], our_names)
        away = to_our_team_name(match["awayTeam"]["name"], our_names)
        if home is None or away is None:
            # Only worth a warning if it's one of our teams' games
            names = f"{match['homeTeam']['name']} v {match['awayTeam']['name']}"
            if any(t.lower() in names.lower() for t in teams):
                print(f"WARNING: couldn't match team names for {names}. "
                      "Add the missing one to api_name_overrides in features.py.")
            continue

        # The API gives kick-off in UTC; convert to UK time for Date and Time
        kickoff = pd.Timestamp(match["utcDate"]).tz_convert("Europe/London")
        rows.append({
            "Div": div,
            "Date": kickoff.tz_localize(None).normalize(),
            "Time": f"{kickoff:%H:%M}",
            "HomeTeam": home,
            "AwayTeam": away,
        })

    fixtures = pd.DataFrame(rows, columns=empty.columns)
    fixtures = fixtures[fixtures["HomeTeam"].isin(teams) | fixtures["AwayTeam"].isin(teams)]
    fixtures = fixtures.sort_values("Date").reset_index(drop=True)

    if fixtures.empty:
        print(f"API: no {' or '.join(teams)} games between {today:%a %d %b} and {last_day:%a %d %b}.")
    else:
        print("API: upcoming fixtures found:")
        print(fixtures.to_string(index=False))
    return fixtures


def api_diagnostics():
    """
    Ask football-data.org a few simple questions with your key and print the
    answers, to see what the key is allowed to access. Makes 5 requests
    (the free plan allows 10 a minute). Paste the output to Claude.
    """
    key = get_api_key()
    if key is None:
        return                                   # get_api_key already said why
    print(f"Key: {key[:4]}... ({len(key)} characters)")
    today = pd.Timestamp.today().normalize()
    checks = [
        ("all competitions", "/competitions", {}),
        ("Premier League info", "/competitions/PL", {}),
        ("Championship info", "/competitions/ELC", {}),
        ("today's matches, any league", "/matches", {}),
        ("PL+ELC next 5 days", "/matches", {"competitions": "PL,ELC",
                                             "dateFrom": f"{today:%Y-%m-%d}",
                                             "dateTo": f"{today + pd.Timedelta(days=5):%Y-%m-%d}"}),
    ]
    for label, path, params in checks:
        try:
            r = requests.get(API_BASE + path, headers={"X-Auth-Token": key}, params=params, timeout=20)
        except Exception as e:
            print(f"{label}: request failed ({e})")
            continue
        # The API says in this header who it thinks you are ("anonymous" = key not recognised)
        who = r.headers.get("X-Authenticated-Client", "?")
        print(f"\n{label}: status {r.status_code}, you are: {who}")
        if r.status_code != 200:
            print("  ", r.text[:300])
            continue
        data = r.json()
        if path == "/competitions":
            print("   competitions:", ", ".join(f"{c['code']} ({c.get('plan')})" for c in data["competitions"]))
        elif "matches" in data:
            print(f"   {len(data['matches'])} matches")
        else:
            print("   ok:", data.get("name"))
