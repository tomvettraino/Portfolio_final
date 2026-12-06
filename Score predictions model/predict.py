"""
Live predictions: load the saved model and predict a fixture.

    python predict.py "Norwich" "Ipswich"
    python predict.py                      (runs the notebook's example)

Input: data/df_model.pkl, models/score_model.joblib
No training happens here: it just loads what train.py saved.

To use the newest results, refresh the data first:
    python data.py
    python features.py
(and python train.py if you want the model retrained too)
"""
import argparse

from model_utils import load_model, load_features, predict_match


def main():
    parser = argparse.ArgumentParser(description="Predict a match scoreline.")
    parser.add_argument("home_team", nargs="?", default="Crystal Palace")
    parser.add_argument("away_team", nargs="?", default="Ipswich")
    parser.add_argument("--season", default="2026/27")
    parser.add_argument("--div", default="E0")
    args = parser.parse_args()

    df_model = load_features()
    bundle = load_model()

    for team in (args.home_team, args.away_team):
        known = set(df_model["HomeTeam"]) | set(df_model["AwayTeam"])
        if team not in known:
            close = sorted(t for t in known if team.lower()[:4] in t.lower())
            raise SystemExit(f"Unknown team '{team}'. Did you mean one of: {close}?")

    predict_match(args.home_team, args.away_team, args.season, args.div,
                  df_model, bundle["model_home"], bundle["model_away"],
                  bundle["feature_cols"])


if __name__ == "__main__":
    main()
