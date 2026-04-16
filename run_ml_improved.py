"""
Olympic Medal Prediction - IMPROVED VERSION
============================================
Next steps from the Dataquest tutorial:
  1. Engineer powerful features from athlete_events.csv
  2. Add more predictors (height, weight, events, prev_3_medals)
  3. Try multiple models (Linear Regression, Random Forest, Gradient Boosting)
  4. Compare all results
"""

import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1: Engineer features from athlete-level data
# ============================================================
print("=" * 65)
print("STEP 1: Engineering features from athlete_events.csv")
print("=" * 65)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
athletes = pd.read_csv(os.path.join(BASE_DIR, "athlete_events.csv"))

# Filter to Summer Olympics only (teams.csv is Summer only)
athletes = athletes[athletes["Season"] == "Summer"].copy()
print(f"Summer athlete records: {athletes.shape[0]:,}")

# --- 1a. Athlete experience: avg prior Olympics per athlete per team/year ---
print("  [1/6] Computing athlete experience...")
# For each athlete, find the first year they appeared
athlete_first = athletes.groupby("ID")["Year"].min().reset_index()
athlete_first.columns = ["ID", "first_year"]
athletes = athletes.merge(athlete_first, on="ID")

# Count distinct prior Olympics each athlete has been to
athlete_all_years = athletes.groupby("ID")["Year"].apply(set).reset_index()
athlete_all_years.columns = ["ID", "all_years"]
athletes = athletes.merge(athlete_all_years, on="ID")
athletes["prior_olympics_count"] = athletes.apply(
    lambda row: len([y for y in row["all_years"] if y < row["Year"]]), axis=1
)

# Team-level avg experience
avg_experience = (
    athletes.groupby(["NOC", "Year"])["prior_olympics_count"]
    .mean()
    .reset_index()
    .rename(columns={"prior_olympics_count": "avg_athlete_experience"})
)

# --- 1b. Returning athlete ratio ---
print("  [2/6] Computing returning athlete ratio...")
athletes["is_returning"] = (athletes["Year"] > athletes["first_year"]).astype(int)
returning_ratio = (
    athletes.drop_duplicates(subset=["ID", "Year"])
    .groupby(["NOC", "Year"])["is_returning"]
    .mean()
    .reset_index()
    .rename(columns={"is_returning": "returning_ratio"})
)

# --- 1c. Gender ratio ---
print("  [3/6] Computing gender ratio...")
gender = (
    athletes.drop_duplicates(subset=["ID", "Year"])
    .groupby(["NOC", "Year", "Sex"])["ID"]
    .nunique()
    .reset_index()
)
gender_pivot = gender.pivot_table(index=["NOC", "Year"], columns="Sex", values="ID", fill_value=0).reset_index()
gender_pivot.columns.name = None
if "F" in gender_pivot.columns and "M" in gender_pivot.columns:
    gender_pivot["female_ratio"] = gender_pivot["F"] / (gender_pivot["F"] + gender_pivot["M"])
else:
    gender_pivot["female_ratio"] = 0.0
gender_pivot = gender_pivot[["NOC", "Year", "female_ratio"]]

# --- 1d. Sport diversity ---
print("  [4/6] Computing sport diversity...")
sport_diversity = (
    athletes.groupby(["NOC", "Year"])["Sport"]
    .nunique()
    .reset_index()
    .rename(columns={"Sport": "num_sports"})
)

# --- 1e. Historical win rate (% of athlete-events that won medals) ---
print("  [5/6] Computing historical win rate...")
athletes["won_medal"] = athletes["Medal"].notna().astype(int)

# For each team/year, compute the win rate from ALL PRIOR years
team_years = athletes[["NOC", "Year"]].drop_duplicates().sort_values(["NOC", "Year"])
historical_win_rates = []
for _, row in team_years.iterrows():
    noc, year = row["NOC"], row["Year"]
    prior = athletes[(athletes["NOC"] == noc) & (athletes["Year"] < year)]
    if len(prior) > 0:
        win_rate = prior["won_medal"].mean()
    else:
        win_rate = np.nan
    historical_win_rates.append({"NOC": noc, "Year": year, "hist_win_rate": win_rate})

hist_win_rate_df = pd.DataFrame(historical_win_rates)

# --- 1f. Team size growth (change from previous Olympics) ---
print("  [6/6] Computing team size growth...")
team_sizes = (
    athletes.drop_duplicates(subset=["ID", "Year"])
    .groupby(["NOC", "Year"])["ID"]
    .nunique()
    .reset_index()
    .rename(columns={"ID": "team_size"})
    .sort_values(["NOC", "Year"])
)
team_sizes["prev_team_size"] = team_sizes.groupby("NOC")["team_size"].shift(1)
team_sizes["team_size_growth"] = (
    (team_sizes["team_size"] - team_sizes["prev_team_size"]) / team_sizes["prev_team_size"]
)
team_size_growth = team_sizes[["NOC", "Year", "team_size_growth"]]

print("  Done! 6 new features engineered.")

# ============================================================
# STEP 2: Load teams.csv and merge all features
# ============================================================
print("\n" + "=" * 65)
print("STEP 2: Merging features into teams data")
print("=" * 65)

teams = pd.read_csv(os.path.join(BASE_DIR, "teams.csv"))
print(f"Original: {teams.shape[0]} rows, {teams.shape[1]} columns")

teams = teams.sort_values(by=["team", "year"])
teams["prev_medals"] = teams.groupby("team")["medals"].shift(1)
teams["prev_3_medals"] = teams.groupby("team")["prev_medals"].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)

# Merge all engineered features
feature_dfs = [
    avg_experience, returning_ratio, gender_pivot,
    sport_diversity, hist_win_rate_df, team_size_growth
]

for fdf in feature_dfs:
    teams = teams.merge(fdf, left_on=["team", "year"], right_on=["NOC", "Year"], how="left")
    teams = teams.drop(columns=["NOC", "Year"], errors="ignore")

print(f"Enhanced: {teams.shape[0]} rows, {teams.shape[1]} columns")
print(f"\nNew columns added:")
new_cols = ["avg_athlete_experience", "returning_ratio", "female_ratio",
            "num_sports", "hist_win_rate", "team_size_growth"]
for col in new_cols:
    non_null = teams[col].notna().sum()
    print(f"  {col:30s}  ({non_null} non-null values)")

# ============================================================
# STEP 3: Correlation analysis
# ============================================================
print("\n" + "=" * 65)
print("STEP 3: Feature correlations with medals")
print("=" * 65)

all_features = [
    "athletes", "prev_medals", "prev_3_medals", "age", "height", "weight",
    "events", "num_sports", "female_ratio", "returning_ratio",
    "avg_athlete_experience", "hist_win_rate", "team_size_growth"
]

numeric_data = teams[all_features + ["medals"]].dropna()
correlations = numeric_data.corr(numeric_only=True)["medals"].drop("medals").sort_values(ascending=False)
print()
for feat, corr in correlations.items():
    bar = "#" * int(abs(corr) * 40)
    sign = "+" if corr >= 0 else "-"
    print(f"  {feat:30s} {corr:+.4f}  {sign}{bar}")

# ============================================================
# STEP 4: Clean and split
# ============================================================
print("\n" + "=" * 65)
print("STEP 4: Cleaning and splitting data")
print("=" * 65)

keep_cols = ["team", "country", "year"] + all_features + ["medals"]
teams_clean = teams[[c for c in keep_cols if c in teams.columns]].copy()
teams_clean = teams_clean.dropna()

train = teams_clean[teams_clean["year"] < 2012].copy()
test = teams_clean[teams_clean["year"] >= 2012].copy()
print(f"Clean data: {teams_clean.shape[0]} rows")
print(f"Train: {train.shape[0]} rows (before 2012)")
print(f"Test:  {test.shape[0]} rows (2012+)")

# ============================================================
# STEP 5: Train and compare models
# ============================================================
print("\n" + "=" * 65)
print("STEP 5: Model comparison")
print("=" * 65)

# Feature groups
original_feats = ["athletes", "prev_medals"]
expanded_feats = ["athletes", "prev_medals", "prev_3_medals", "events", "height", "weight", "age"]
new_feats = ["avg_athlete_experience", "returning_ratio", "female_ratio",
             "num_sports", "hist_win_rate", "team_size_growth"]
best_corr_feats = ["prev_medals", "prev_3_medals", "athletes", "events",
                    "num_sports", "hist_win_rate"]

configs = [
    ("1. Original (LinReg, 2 feats)", LinearRegression(), original_feats),
    ("2. LinReg + expanded feats", LinearRegression(), expanded_feats),
    ("3. LinReg + NEW athlete feats", LinearRegression(), original_feats + new_feats),
    ("4. LinReg + best correlated", LinearRegression(), best_corr_feats),
    ("5. RandomForest (2 feats)", RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42), original_feats),
    ("6. RandomForest + NEW feats", RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42), original_feats + new_feats),
    ("7. RandomForest + best corr", RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42), best_corr_feats),
    ("8. RandomForest + ALL feats", RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42), all_features),
    ("9. GradientBoost + best corr", GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42), best_corr_feats),
    ("10.GradientBoost + ALL feats", GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42), all_features),
]

print(f"\n{'#':<36} {'Feats':>5} {'MAE':>8}  {'vs Base':>8}")
print("-" * 65)

baseline_mae = None
results = []

for name, model, feats in configs:
    tr = train.dropna(subset=feats + ["medals"])
    te = test.dropna(subset=feats + ["medals"])

    model.fit(tr[feats], tr["medals"])
    preds = model.predict(te[feats])
    preds = np.maximum(preds, 0).round()

    mae = mean_absolute_error(te["medals"], preds)

    if baseline_mae is None:
        baseline_mae = mae
        vs = "(baseline)"
    else:
        pct = (baseline_mae - mae) / baseline_mae * 100
        vs = f"{pct:+.1f}%"

    print(f"  {name:<34} {len(feats):>5} {mae:>8.4f}  {vs:>8}")
    results.append({"name": name, "mae": mae, "preds": preds, "test": te, "model": model, "feats": feats})

# ============================================================
# STEP 6: Best model analysis
# ============================================================
print("\n" + "=" * 65)
print("STEP 6: Best model - detailed results")
print("=" * 65)

best = min(results, key=lambda x: x["mae"])
print(f"\n>>> BEST: {best['name']} (MAE = {best['mae']:.4f})")
print(f"    Improvement over baseline: {(baseline_mae - best['mae']) / baseline_mae * 100:.1f}%")

best_test = best["test"].copy()
best_test["predictions"] = best["preds"]

# Country predictions
print("\n--- Predictions for major countries ---")
countries = ["USA", "GBR", "CHN", "RUS", "GER", "AUS", "JPN", "FRA", "KEN", "IND", "BRA", "CUB"]
for code in countries:
    rows = best_test[best_test["team"] == code]
    if len(rows) > 0:
        for _, r in rows.iterrows():
            diff = r["medals"] - r["predictions"]
            print(f"  {r['country']:20s} {r['year']:.0f}: "
                  f"Actual={r['medals']:3.0f}  Pred={r['predictions']:5.0f}  "
                  f"Diff={diff:+4.0f}")

# Feature importance
if hasattr(best["model"], "feature_importances_"):
    print(f"\n--- Feature Importance ---")
    imps = sorted(zip(best["feats"], best["model"].feature_importances_), key=lambda x: -x[1])
    for feat, imp in imps:
        bar = "#" * int(imp * 50)
        print(f"  {feat:30s} {imp:.4f}  {bar}")

# Error analysis
print("\n--- Error analysis ---")
errors = (best_test["medals"] - best_test["predictions"]).abs()
error_by_team = errors.groupby(best_test["team"]).mean()
medals_by_team = best_test["medals"].groupby(best_test["team"]).mean()
error_ratio = error_by_team / medals_by_team
error_ratio = error_ratio[np.isfinite(error_ratio)]

print("\nBest predicted (lowest error ratio):")
for team, ratio in error_ratio.sort_values().head(5).items():
    print(f"  {team}: {ratio:.3f}")

print("\nWorst predicted (highest error ratio):")
for team, ratio in error_ratio.sort_values().tail(5).items():
    print(f"  {team}: {ratio:.3f}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"""
NEW FEATURES FROM athlete_events.csv:
  - avg_athlete_experience: avg prior Olympics per athlete
  - returning_ratio:        % of athletes who competed before
  - female_ratio:           gender balance of the team
  - num_sports:             number of different sports entered
  - hist_win_rate:          historical medal-winning percentage
  - team_size_growth:       team size change vs previous Olympics

MODELS TESTED: {len(configs)}
  - Linear Regression (4 variants)
  - Random Forest (4 variants)
  - Gradient Boosting (2 variants)

RESULTS:
  Baseline MAE:  {baseline_mae:.4f} (Linear Regression, 2 features)
  Best MAE:      {best['mae']:.4f} ({best['name']})
  Improvement:   {(baseline_mae - best['mae']) / baseline_mae * 100:.1f}%
""")
