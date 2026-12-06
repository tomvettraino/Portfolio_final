"""
Shared settings used by more than one script.

Anything that MUST be identical in training and in prediction lives here
(e.g. feature_cols: if predict.py used a different list or order than
train.py, the model would be fed the wrong columns). Change it once here,
and every script picks it up.
"""
from pathlib import Path

# ── Folders / file paths ──────────────────────────────────────────────────
# Paths are relative to this file, so the scripts work whichever folder
# VS Code's terminal happens to be in.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_DATA_PATH = DATA_DIR / "football_data.csv"   # written by data.py
FEATURES_PATH = DATA_DIR / "df_model.pkl"        # written by features.py
MODEL_PATH = MODELS_DIR / "score_model.joblib"   # written by train.py

# ── Data (from the notebook's load cell) ──────────────────────────────────
seasons = [
    ("2324", "2023/24"),
    ("2425", "2024/25"),
    ("2526", "2025/26"),
    ("2627", "2026/27")
]

keep_cols = [
    "Div", "Date", "Time", "HomeTeam", "AwayTeam", "season",
    "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
    "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA", "Avg>2.5", "Avg<2.5"
]

name_map = {
    'Bristol Rvs': 'Bristol Rovers', 'Cambridge': 'Cambridge United',
    'Lincoln': 'Lincoln City', 'Man City': 'Manchester City',
    'Man United': 'Manchester United', "Nott'm Forest": 'Nottingham Forest',
    'Peterboro': 'Peterborough', 'QPR': 'Queens Park Rangers',
    'Sheffield Weds': 'Sheffield Wednesday', 'Stockport': 'Stockport County',
    'West Brom': 'West Bromwich Albion'
}

# ── Split (unchanged from the notebook) ───────────────────────────────────
train_seasons = ["2023/24", "2024/25"]
test_season = "2025/26"

# ── Features (unchanged from the notebook) ────────────────────────────────
feature_cols = [
    "home_goals_scored_avg", "home_goals_conceded_avg", "home_shots_avg",
    "away_goals_scored_avg", "away_goals_conceded_avg", "away_shots_avg",
    "home_league_points", "home_league_gd", "away_league_points", "away_league_gd",
    "h2h_mean_scored", "h2h_mean_conceded", "h2h_has_history",
    "home_goals_scored_overperformance", "away_goals_scored_overperformance",
    "home_goals_conceded_overperformance", "away_goals_conceded_overperformance",
    #"home_teams_home_advantage_scored", "away_teams_home_advantage_scored"
]

# ── XGBoost settings (the notebook repeated these 4 times) ────────────────
xgb_params = dict(
    objective="count:poisson",
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
