"""
Commented-out experiments from the original notebook, kept here so nothing
is lost. None of this runs (it is all commented out, as it was in the
notebook). It needs selenium / webdriver-manager and the whoscored data if
you ever revive it.
"""

# ======================================================================
# Notebook cell 3: Club Elo: team-name mismatch check
# ======================================================================
# import pandas as pd
# import requests
# import io

# # 1. Get a list of all unique teams in your fixture dataset
# my_fixture_teams = set(df['HomeTeam'].unique())

# # 2. Disguise our request as a standard Chrome web browser
# headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
# url = 'http://api.clubelo.com/2023-01-01'

# # 3. Download the data using requests, then feed the raw text into pandas
# response = requests.get(url, headers=headers)
# print(f"Club Elo API response status code: {response.status_code}")
# print(f"Club Elo API response text length: {len(response.text)}")
# print(f"Club Elo API response (first 200 chars):\n{response.text[:200]}")
# daily_elo = pd.read_csv(io.StringIO(response.text))

# # 4. Filter for English teams and turn them into a set
# clubelo_english_teams = set(daily_elo[daily_elo['Country'] == 'ENG']['Club'].unique())

# # 5. Find the spelling mismatches
# mismatched_teams = my_fixture_teams - clubelo_english_teams

# print("Teams I need to add to my dictionary:")
# for team:
#     print(team)

# ======================================================================
# Notebook cell 4: Club Elo via soccerdata
# ======================================================================
# import soccerdata as sd

# # Initialize the ClubElo scraper
# elo = sd.ClubElo()

# # Pull the complete historical DataFrame for all teams
# elo_df = elo.read_by_date("2023-01-01")
# print(elo_df.head())

# ======================================================================
# Notebook cell 5: Club Elo API test
# ======================================================================
# import requests

# url = 'http://api.clubelo.com/2023-01-01'
# headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

# response = requests.get(url, headers=headers)

# print(f"Status Code: {response.status_code}")
# print(f"Raw Text Length: {len(response.text)}")
# print(f"First 100 characters: {response.text[:100]}")

# ======================================================================
# Notebook cell 6: Club Elo per-team download
# ======================================================================
# #loading global rankings
# # 1. Grab every home team and away team from your training data
# all_teams = pd.concat([df['HomeTeam'], df['AwayTeam']])

# # 2. Drop the duplicates to get a clean list of just the ~70-80 English clubs
# unique_english_clubs = all_teams.unique()

# # 3. Only pull the historical API data for those specific clubs
# for team in unique_english_clubs:
#     # Remember to use your TEAM_NAME_MAP here if the spellings differ!
#     url = f'http://api.clubelo.com/{team}'
#     # ... download and save the data ...

# ======================================================================
# Notebook cell 8: WhoScored scraping (selenium)
# ======================================================================
# # All seasons
# seasons = [
#     # Championship
#     ("2026/27", "Championship", "https://www.whoscored.com/regions/252/tournaments/7/seasons/11184/england-championship"),
#     ("2025/26", "Championship", "https://www.whoscored.com/regions/252/tournaments/7/seasons/10784/stages/24580/teamstatistics/england-championship-2025-2026"),
#     ("2024/25", "Championship", "https://www.whoscored.com/regions/252/tournaments/7/seasons/10343/stages/23427/teamstatistics/england-championship-2024-2025"),
#     ("2023/24", "Championship", "https://www.whoscored.com/regions/252/tournaments/7/seasons/9622/stages/23160/teamstatistics/england-championship-2023-2024"),

#     # Premier League
#     ("2026/27", "PL", "https://www.whoscored.com/regions/252/tournaments/2/england-premier-league"),
#     ("2025/26", "PL", "https://www.whoscored.com/regions/252/tournaments/2/seasons/10743/stages/24533/teamstatistics/england-premier-league-2025-2026"),
#     ("2024/25", "PL", "https://www.whoscored.com/regions/252/tournaments/2/seasons/10316/stages/23400/teamstatistics/england-premier-league-2024-2025"),
#     ("2023/24", "PL", "https://www.whoscored.com/regions/252/tournaments/2/seasons/9618/stages/22076/teamstatistics/england-premier-league-2023-2024"),

#     # League One
#     ("2026/27", "L1", "https://www.whoscored.com/regions/252/tournaments/8/seasons/11185/england-league-one"),
#     ("2025/26", "L1", "https://www.whoscored.com/regions/252/tournaments/8/seasons/10785/stages/24581/teamstatistics/england-league-one-2025-2026"),
#     ("2024/25", "L1", "https://www.whoscored.com/regions/252/tournaments/8/seasons/10342/stages/24356/teamstatistics/england-league-one-2024-2025"),
#     ("2023/24", "L1", "https://www.whoscored.com/regions/252/tournaments/8/seasons/9623/stages/22081/teamstatistics/england-league-one-2023-2024"),
# ]

# def scrape_whoscored(driver, season, competition, url):
#     driver.get(url)
#     time.sleep(6)

#     tables = pd.read_html(io.StringIO(driver.page_source))
#     summary = tables[0].copy()

#     # Click passing tab
#     try:
#         tab = driver.find_element(By.CSS_SELECTOR, "a[href*='stage-passes']")
#         driver.execute_script("arguments[0].click();", tab)
#         time.sleep(4)
#         tables_passing = pd.read_html(io.StringIO(driver.page_source))
#         passing = tables_passing[2].copy() if len(tables_passing) > 2 and not tables_passing[2].empty else None
#     except Exception as e:
#         print(f"Could not get passing tab for {competition} {season}: {e}")
#         passing = None

#     # Clean team names
#     summary["Team"] = summary["Team"].str.replace(r'\\d+\\.\\s*', '', regex=True)
#     summary["season"] = season
#     summary["competition"] = competition

#     if passing is not None and not passing.empty:
#         passing["Team"] = passing["Team"].str.replace(r'\\d+\\.\\s*', '', regex=True)
#         if "R" in passing.columns:
#             passing = passing.drop(columns=["R"])
#         merged = summary.merge(passing, on="Team", how="left")
#     else:
#         merged = summary

#     return merged

# driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))

# all_whoscored = []
# for season, competition, url in seasons:
#     print(f"Scraping {competition} {season}...")
#     temp = scrape_whoscored(driver, season, competition, url)
#     all_whoscored.append(temp)
#     print(f"  Got {len(temp)} teams")

# driver.quit()

# whoscored_df = pd.concat(all_whoscored, ignore_index=True)
# print(whoscored_df.shape)
# print(whoscored_df.columns.tolist())
# whoscored_df.to_csv("whoscored_data.csv", index=False)

# ======================================================================
# Notebook cell 9: Team profile stats for clustering
# ======================================================================
# # Get home stats per team
# home = df.groupby(["HomeTeam", "season", "Div"]).agg(
#     home_games=("FTHG", "count"),
#     home_goals_scored=("FTHG", "mean"),
#     home_goals_conceded=("FTAG", "mean"),
#     home_shots=("HS", "mean"),
#     home_shots_target=("HST", "mean"),
#     home_corners=("HC", "mean"),
#     home_fouls=("HF", "mean"),
#     home_yellows=("HY", "mean")
# ).reset_index().rename(columns={"HomeTeam": "team"})

# # Get away stats per team
# away = df.groupby(["AwayTeam", "season", "Div"]).agg(
#     away_games=("FTAG", "count"),
#     away_goals_scored=("FTAG", "mean"),
#     away_goals_conceded=("FTHG", "mean"),
#     away_shots=("AS", "mean"),
#     away_shots_target=("AST", "mean"),
#     away_corners=("AC", "mean"),
#     away_fouls=("AF", "mean"),
#     away_yellows=("AY", "mean")
# ).reset_index().rename(columns={"AwayTeam": "team"})

# # Merge and average home+away into one profile per team
# team_stats = home.merge(away, on=["team", "season", "Div"])

# team_stats["goals_scored"] = (team_stats["home_goals_scored"] + team_stats["away_goals_scored"]) / 2
# team_stats["goals_conceded"] = (team_stats["home_goals_conceded"] + team_stats["away_goals_conceded"]) / 2
# team_stats["shots"] = (team_stats["home_shots"] + team_stats["away_shots"]) / 2
# team_stats["shots_on_target"] = (team_stats["home_shots_target"] + team_stats["away_shots_target"]) / 2
# team_stats["corners"] = (team_stats["home_corners"] + team_stats["away_corners"]) / 2
# team_stats["fouls"] = (team_stats["home_fouls"] + team_stats["away_fouls"]) / 2
# team_stats["yellows"] = (team_stats["home_yellows"] + team_stats["away_yellows"]) / 2

# # Keep only what we need
# cluster_features = team_stats[["team", "season", "Div", "goals_scored", "goals_conceded",
#                                 "shots", "shots_on_target", "corners", "fouls", "yellows"]]

# print(cluster_features.head(20))
# print(cluster_features.shape)

# ======================================================================
# Notebook cell 10
# ======================================================================
# print(cluster_features.columns.tolist())

# ======================================================================
# Notebook cell 11: Merge WhoScored stats onto team profiles
# ======================================================================
# name_map = {
#     'Bristol Rvs': 'Bristol Rovers',
#     'Cambridge': 'Cambridge United',
#     'Crawley Town': 'Crawley Town',
#     'Fleetwood Town': 'Fleetwood Town',
#     'Lincoln': 'Lincoln City',
#     'Man City': 'Manchester City',
#     'Man United': 'Manchester United',
#     "Nott'm Forest": 'Nottingham Forest',
#     'Peterboro': 'Peterborough',
#     'QPR': 'Queens Park Rangers',
#     'Sheffield Weds': 'Sheffield Wednesday',
#     'Stockport': 'Stockport County',
#     'West Brom': 'West Bromwich Albion'
# }

# cluster_features["team"] = cluster_features["team"].replace(name_map)


# cluster_features = cluster_features.merge(
#     whoscored_df[["Team", "season", "Possession%", "Pass%", "Short Passes pg", "Long Balls pg"]],
#     left_on=["team", "season"],
#     right_on=["Team", "season"],
#     how="left"
# ).drop(columns=["Team"])
# cluster_features.head(20)
# print(cluster_features.columns.tolist())

# ======================================================================
# Notebook cell 12: Clustering train/test split
# ======================================================================
# train = cluster_features[cluster_features["season"] != "2025/26"].copy()
# test = cluster_features[cluster_features["season"] == "2025/26"].copy()

# ======================================================================
# Notebook cell 13: Elbow method
# ======================================================================
# # Scale the features first — important so goals don't dominate over fouls
# features = ["goals_scored", "goals_conceded", "shots", "shots_on_target", "corners", "fouls", "yellows",
#             "Possession%", "Pass%", "Short Passes pg", "Long Balls pg"]
# X = train[features].dropna()
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)


# # ── Elbow method ──────────────────────────────────────────────────
# # The Elbow Method is a heuristic used to find the optimal number of clusters (k).
# # It plots the Within-Cluster Sum of Squares (Inertia) against a range of k values.
# # The goal is to find the "elbow point"—the point where adding another cluster
# # yields significantly diminishing returns in reducing inertia.


# # --- 1. Setting Up the Evaluation Variables ---
# # Initialize an empty list to store the calculated inertia score for each model setup.
# inertias = []

# # Define the search space: test everything from 1 single global group up to 10 distinct clusters.
# k_range  = range(1, 11)


# # --- 2. Iterative Optimization Loop ---
# # Run the clustering algorithm repeatedly for every k configuration in our range.
# for k in k_range:
#     # Instantiate the K-Means engine for the current value of k.
#     # 'n_init=10' ensures stable, optimal centroid initializations on each loop.
#     m = KMeans(n_clusters=k, random_state=42, n_init=10)

#     # Train the model on the pre-scaled feature matrix.
#     m.fit(X_scaled)

#     # Extract the resulting .inertia_ metric (Within-Cluster Sum of Squares)
#     # and append it to our tracking array list.
#     inertias.append(m.inertia_)


# # --- 3. Plotting the Elbow Curve ---
# # Establish a clean layout canvas measuring 7 inches wide by 4 inches tall.
# plt.figure(figsize=(7, 4))

# # Plot k values on the X-axis and their matching inertia scores on the Y-axis.
# # 'o-' creates a solid line with explicit circle markers highlighting each data point.
# plt.plot(k_range, inertias, 'o-', color='steelblue', linewidth=2)

# # Draw a vertical reference line to pinpoint the "elbow bend" inflection point.
# # For this specific dataset, k=4 is highlighted as the mathematically optimal cluster split.


# # --- 4. Chart Labeling & Aesthetics ---
# # Add contextual axis labels to make the visualization easily readable.
# plt.xlabel('Number of clusters  k')
# plt.ylabel('Inertia (WCSS)')

# # Set the overarching chart title.
# plt.title('Elbow Method')

# # Automatically adjust the padding around the figure to prevent label clipping.
# plt.tight_layout()

# # Render the final interactive canvas figure window on screen.
# plt.show()

# ======================================================================
# Notebook cell 14: Silhouette score
# ======================================================================
# ── Silhouette score for each k ───────────────────────────────────
# The Silhouette Score evaluates the quality of clustering configurations.
# It measures how similar an object is to its own cluster (cohesion) compared
# to other neighboring clusters (separation).
# The score ranges from -1.0 to +1.0:
#   * Near +1.0: Data points are far away from neighboring clusters (highly isolated).
#   * Near  0.0: Data points sit right on the decision boundary between two clusters.
#   * Near -1.0: Data points are likely assigned to the wrong cluster.


# # --- 1. Setting Up Evaluation Variables ---
# # Initialize an empty list to track the average silhouette coefficient for each model.
# sil_scores = []

# # CRUCIAL STEP: The silhouette score requires calculating distances between separate groups.
# # Therefore, it cannot be evaluated for k=1 (a single global cluster has no neighbors).
# # We begin testing from 2 distinct clusters up to 10 clusters.
# k_range2   = range(2, 11)


# --- 2. Iterative Group Optimization & Evaluation Loop ---
# Run the clustering algorithm repeatedly for each k in our specified domain range.
# for k in k_range2:
#     # Instantiate the K-Means engine for the current iteration's cluster count.
#     m      = KMeans(n_clusters=k, random_state=42, n_init=10)

#     # .fit_predict(X) trains the model and immediately outputs the resulting array
#     # of cluster assignment integer labels (e.g., [0, 1, 0, 2, ...]).
#     labels = m.fit_predict(X_scaled)

#     # Compute the mean silhouette coefficient across all individual data points.
#     # It takes the full normalized features array and the matching predicted labels.
#     s      = silhouette_score(X_scaled, labels)

#     # Store the calculated score inside our tracking list array.
#     sil_scores.append(s)

#     # Neatly output the real-time calculated score metrics.
#     print(f'k={k:2d}   silhouette = {s:.3f}')


# # --- 3. Programmatically Extracting the Optimal Configuration ---
# # Look up the index position containing the highest metric value within our results list,
# # then match that index index against our cluster range list to grab the optimal 'k' integer value.
# best_k = list(k_range2)[sil_scores.index(max(sil_scores))]
# print(f'\n→ Best k by silhouette: {best_k}')


# # --- 4. Plotting the Silhouette Metric Distribution Curve ---
# # Establish a clean layout canvas measuring 7 inches wide by 4 inches tall.
# plt.figure(figsize=(7, 4))

# # Plot the test k choices on the X-axis against their calculated silhouette coefficients on the Y-axis.
# # 's-' connects data points with a solid line highlighted by explicit square markers.
# plt.plot(list(k_range2), sil_scores, 's-', color='seagreen', linewidth=2)

# # Draw a vertical reference line precisely at the peak coordinate position to emphasize the optimal model setup.
# plt.axvline(x=best_k, color='tomato', linestyle='--', linewidth=1.5,
#             label=f'Best k={best_k}')


# # --- 5. Chart Labeling & Aesthetics ---
# # Add descriptive labels to provide context for coordinates.
# plt.xlabel('Number of clusters  k')
# plt.ylabel('Silhouette score')

# # Set the main visualization graph title.
# plt.title('Silhouette Score vs k')

# # Draw the interactive legend bounding box mapping our vertical line 'label' text properties.
# plt.legend()

# # Automatically adjust padding to eliminate clipped outer text elements.
# plt.tight_layout()

# # Render the final figure visualization panel on the screen.
# plt.show()

# ======================================================================
# Notebook cell 15: KMeans fit (k chosen)
# ======================================================================
# went with 4 as meaningful but may not be clear-cut categories, come back to add passes and possession stats which are likely to help
# km = KMeans(n_clusters=2, random_state=42, n_init=10)
# km.fit(X_scaled)


# # --- 4. Evaluating Mathematical Training Output Diagnostics ---
# # Print the unique assignment integer tokens created by the model (0, 1, 2, 3).
# print('Cluster labels:     ', np.unique(km.labels_))

# # Inertia measures the Within-Cluster Sum of Squares (WCSS).
# # It calculates the sum of squared distances from every individual point to its assigned centroid.
# # Lower values mean the data points are tightly packed inside their groups.
# print('Inertia (WCSS):     ', round(km.inertia_, 2))

# # Check the dimensions of the final group coordinate matrix.
# # Shape is (4, 2) because we have 4 clusters tracked across a 2-dimensional feature space.
# print('Cluster centres shape:', km.cluster_centers_.shape)


# # --- 5. Visualizing the Segmented Clusters and Centroids ---
# # Create a standard layout canvas measuring 7x5 inches.
# plt.figure(figsize=(7, 5))

# # Layer 1: Plot the raw data coordinate points.
# # - 'c=km.labels_': Color-codes each dot according to its newly assigned K-Means cluster index.
# # - 'cmap='tab10'': Uses a discrete categorical color palette.
# plt.scatter(X_scaled[:,0], X_scaled[:,1],
#             c=km.labels_, cmap='tab10', s=30, alpha=0.7)

# # Layer 2: Overlay the final calculated group anchor centroids on top.
# # - 'marker='X'': Changes the shape parameter to a distinct cross.
# # - 's=200': Increases the marker scale dramatically so they stand out.
# # - 'zorder=5': Guarantees the centroid crosses sit cleanly on the top visual layer.
# plt.scatter(km.cluster_centers_[:,0], km.cluster_centers_[:,1],
#             c='black', marker='X', s=200, label='Centroids', zorder=5)

# # Add title, legend markers, clean margins, and display.
# plt.title('K-Means Clustering  (k=4)')
# plt.legend()
# plt.tight_layout()
# plt.show()
# train.loc[X.index, "cluster"] = km.labels_

# print(train.groupby("cluster")[features].mean().round(2))

# cluster_labels = train.loc[X.index, ["team", "season", "cluster"]].copy()

# ======================================================================
# Notebook cell 16
# ======================================================================
# print(train[train["team"].isin(["Norwich", "Ipswich"])][["team", "season", "cluster"]])

# ======================================================================
# Notebook cell 17
# ======================================================================
# print(train[train["cluster"].isna()][["team", "season", "Div"]])

# ======================================================================
# From the big modelling cell: cluster join + home-advantage experiment
# ======================================================================
# ── Join cluster labels ───────────────────────────────────────────────────
# df_model = df_model.merge(
#     cluster_labels.rename(columns={"team": "HomeTeam", "cluster": "home_cluster"}),
#     on=["HomeTeam", "season"], how="left"
# )
# df_model = df_model.merge(
#     cluster_labels.rename(columns={"team": "AwayTeam", "cluster": "away_cluster"}),
#     on=["AwayTeam", "season"], how="left"
# )

#  --- Creating actual form and home advantage features for the model
# df_model = pd.merge_asof(df_model, away_rolling, left_on="Date", right_on="Date", left_by="HomeTeam", right_by="AwayTeam", direction="backward")
# df_model = pd.merge_asof(df_model, home_rolling, left_on="Date", right_on="Date", left_by="AwayTeam_x", right_by="HomeTeam", direction="backward")

# df_model = df_model.rename(columns={
#     "HomeTeam_x": "HomeTeam",
#     "AwayTeam_x": "AwayTeam",
#     "home_goals_scored_avg_x": "home_goals_scored_avg",
#     "home_goals_conceded_avg_x": "home_goals_conceded_avg",
#     "home_shots_avg_x": "home_shots_avg",
#     "away_goals_scored_avg_x": "away_goals_scored_avg",
#     "away_goals_conceded_avg_x": "away_goals_conceded_avg",
#     "away_shots_avg_x": "away_shots_avg",
#     "away_goals_scored_avg_y": "home_teams_away_form_scored",
#     "away_goals_conceded_avg_y": "home_teams_away_form_conceded",
#     "away_shots_avg_y": "home_teams_away_form_shots",
#     "home_goals_scored_avg_y": "away_teams_home_form_scored",
#     "home_goals_conceded_avg_y": "away_teams_home_form_conceded",
#     "home_shots_avg_y": "away_teams_home_form_shots",
# })

# df_model = df_model.drop(columns=["AwayTeam_y", "HomeTeam_y"])

# df_model["home_teams_home_advantage_scored"] = df_model["home_goals_scored_avg"] - df_model["home_teams_away_form_scored"]
# df_model["away_teams_home_advantage_scored"] = df_model["away_teams_home_form_scored"] - df_model["away_goals_scored_avg"]
