# Football score predictor: scripts version

The same code as `Score predictor (2).ipynb`, split into scripts that each do one job.
The notebook is untouched; these files sit next to it.

## Run order

```
pip install -r requirements.txt   # the existing requirements.txt covers everything

python data.py        # 1. download matches        -> data/football_data.csv
python features.py    # 2. build features          -> data/df_model.pkl
python train.py       # 3. train + save the models -> models/score_model.joblib
python evaluate.py    # 4. points on 2025/26, feature importance, bootstrap -> reports/
python backtest.py    #    5-fold walk-forward CV (trains its own models)
python predict.py "Norwich" "Ipswich"   # live prediction using the saved model
```

You only re-run a step when something before it changed. For a new prediction
after a weekend of games: `data.py`, then `features.py`, then `predict.py`.

## What each file is

| File | From notebook cell | Job |
|---|---|---|
| `config.py` | bits of several | Settings shared by more than one script: seasons, team-name map, train/test seasons, `feature_cols`, XGBoost settings |
| `data.py` | load cell | Downloads football-data.co.uk CSVs |
| `features.py` | top half of the big model cell | Rolling form, mean-regression, league points/GD, h2h |
| `model_utils.py` | function cells | `predict_scoreline`, `get_h2h_stats`, `best_scoreline_from_grid`, `score_predictions`, `predict_match`, `calculate_points`, plus save/load |
| `train.py` | split + XGBoost cell | Trains home & away models, prints MAE, saves them |
| `evaluate.py` | scoring / importance / bootstrap cells | Scores the saved model on the test season |
| `backtest.py` | TimeSeriesSplit cell | Cross-validation vs constant-scoreline baseline |
| `predict.py` | `predict_match` call | Loads saved model, predicts a fixture |
| `experiments/notebook_experiments.py` | all commented-out cells | Clustering, WhoScored scraping, Club Elo, home-advantage idea, kept so nothing is lost |

Left out: the one-off `print(...)` checking cells and the `pip`/`apt-get` install cell
(replaced by `requirements.txt`; Selenium isn't needed because the scraping is commented out).

## How the model gets from train.py to predict.py

It isn't copy-paste. In the notebook, the trained model only existed in memory
while the notebook was open. Separate scripts don't share memory, so `train.py`
**saves** the trained model objects to a file and `predict.py` **loads** them back.
This is called serialising (saving) the model; we use `joblib`, which is
the standard tool for scikit-learn/XGBoost models.

```python
# train.py, at the end
save_model(model_home, model_away, feature_cols, train_seasons)
# -> models/score_model.joblib contains both models + the feature list

# predict.py / evaluate.py
bundle = load_model()
bundle["model_home"].predict(X)
```

The feature list is saved alongside the models so prediction always feeds
columns in the same order the model was trained on. There is no scaler or
other fitted preprocessing to save at the moment (the StandardScaler was only
used by the commented-out clustering). If you add one later, save it in the
same bundle.

One thing to know: a `.joblib` file should be loaded with the same XGBoost
version it was saved with. If you upgrade XGBoost, just re-run `train.py`.

The feature table is passed the same way: `features.py` saves `data/df_model.pkl`
and the other scripts load it, so the slow h2h loop only runs once.

## Things I noticed but did NOT change

The goal of this step was "same code, new structure", so the modelling logic is
untouched. Worth a look next:

1. **`predict_match` can pick up the wrong team's numbers.** It takes each team's
   most recent row whether they were home or away in it. If Norwich's last game was
   away, `home_stats["home_goals_scored_avg"]` is the *opponent's* home form.
   `score_predictions` does it properly (last home game for the home team, last away
   game for the away team). The h2h values in `predict_match` also come from the team's
   last match, not from this pairing; `get_h2h_stats` would fix that.
2. **The latest match isn't in the live form numbers.** Rolling stats use `shift(1)`, so
   each row's averages are "before this match". Taking the last row therefore leaves
   out the most recent result.
3. **The test season is also the tuning season**: roadmap item 1 (untouched test set).
4. `name_map` is applied twice in the feature code; harmless, just redundant.
