"""
Step 1: download match data from football-data.co.uk and save it.

    python data.py

Output: data/football_data.csv
(Same code as the notebook's load cell; only the save location changed.)
"""
import pandas as pd

from config import DATA_DIR, RAW_DATA_PATH, seasons, keep_cols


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


def main():
    # Load multiple seasons
    all_data = pd.concat([load_season(s, y) for s, y in seasons], ignore_index=True)

    # Keep only the columns we want
    df = all_data[keep_cols].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Drop rows with no result yet (future fixtures)
    df = df.dropna(subset=["FTHG", "FTAG"])

    print(df.shape)
    print(df.isnull().sum())
    print(df.head())
    print(df.groupby(["season", "Div"]).size())

    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"\nSaved {len(df)} matches to {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
