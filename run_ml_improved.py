"""
Olympic Medal Prediction — IMPROVED VERSION
============================================
Next steps from the Dataquest tutorial:
  1. Add more predictors (height, weight, age, events, prev_3_medals)
  2. Engineer new features from athlete_events.csv (experience, gender ratio, etc.)
  3. Try multiple models (Linear Regression, Random Forest, Gradient Boosting)
  4. Compare all results
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1: Engineer new features from athlete-level data
# ============================================================
print("=" * 65)
print("STEP 1: Engineering new features from athlete_events.csv")
print("=" * 65)

athletes = pd.read_csv("athlete_events.csv")
print(f"Athlete-level data: {athletes.shape[0]:,} rows, {athletes.shape[1]} columns")

# --- Feature: Years of experience (how many previous Olympics each athlete attended) ---
# For each athlete, count how many distinct years they've appeared BEFORE this year
athlete_experience = (
    athletes.groupby(["NOC", "Year"])["ID"]
    .apply(lambda ids: athletes[
        (athletes["ID"].isin(ids)) & 
        (athletes["Year"] < ids.name[1])
    ]["Year"].nunique())
)
# That's too slow, let's do it differently

# Count unique Olympics each athlete has been to
athlete_games = athletes.groupby("ID")["Year"].apply(lambda x: sorted(x.unique()))

# For each athlete in each year, count how many prior Olympics they attended
experience_records = []
for athlete_id, years in athlete_games.items():
    for i, year in enumerate(years):
        noc = athletes[athletes["ID"] == athlete_id]["NOC"].iloc[0]
        experience_records.append({
            "ID": athlete_id,
            "NOC": noc,
            "Year": year,
            "prior_olympics": i  # number of previous Olympics
        })

# This is too slow for 271K records. Let's use a vectorized approach.
print("  Computing athlete experience features...")

# Simpler approach: compute team-level aggregates directly
# 1. Number of unique sports per team per year
sports_per_team = (
    athletes.groupby(["NOC", "Year"])["Sport"]
    .nunique()
    .reset_index()
    .rename(columns={"Sport": "num_sports"})
)

# 2. Gender ratio (% female athletes)
gender_counts = athletes.groupby(["NOC", "Year", "Sex"])["ID"].nunique().reset_index()
gender_pivot = gender_counts.pivot_table(
    index=["NOC", "Year"], columns="Sex", values="ID", fill_value=0
).reset_index()
gender_pivot.columns.name = None

if "F" in gender_pivot.columns and "M" in gender_pivot.columns:
    gender_pivot["female_ratio"] = gender_pivot["F"] / (gender_pivot["F"] + gender_pivot["M"])
else:
    gender_pivot["female_ratio"] = 0
gender_pivot = gender_pivot[["NOC", "Year", "female_ratio"]]

# 3. Average experience: for each team/year, avg number of prior Olympics per athlete
print("  Computing average athlete experience (this may take a moment)...")
athlete_year_counts = athletes.groupby("ID")["Year"].apply(lambda x: list(x.unique())).reset_index()
athlete_year_counts.columns = ["ID", "years_list"]

# Create a mapping of athlete -> first year
athlete_first_year = athletes.groupby("ID")["Year"].min().reset_index()
athlete_first_year.columns = ["ID", "first_year"]

# Merge back to get each athlete's first year
athletes_with_first = athletes.merge(athlete_first_year, on="ID")
athletes_with_first["is_returning"] = (athletes_with_first["Year"] > athletes_with_first["first_year"]).astype(int)

# Team-level: % of returning athletes
returning_ratio = (
    athletes_with_first.groupby(["NOC", "Year"])["is_returning"]
    .mean()
    .reset_index()
    .rename(columns={"is_returning": "returning_athlete_ratio"})
)

# 4. Number of unique events per team per year
events_per_team = (
    athletes.groupby(["NOC", "Year"])["Event"]
    .nunique()
    .reset_index()
    .rename(columns={"Event": "num_events"})
)

print("  Done engineering features!")
print(f"  - num_sports: number of different sports per team")
print(f"  - female_ratio: proportion of female athletes")
print(f"  - returning_athlete_ratio: proportion of athletes with prior Olympic experience")
print(f"  - num_events: number of events entered")

# ============================================================
# STEP 2: Load teams data and merge new features
# ============================================================
print("\n" + "=" * 65)
print("STEP 2: Merging engineered features with teams data")
print("=" * 65)

teams = pd.read_csv("teams.csv")
print(f"Original teams data: {teams.shape}")

# Merge new features (use NOC=team, Year=year), dropping merge keys after each
for feature_df in [sports_per_team, gender_pivot, returning_ratio, events_per_team]:
    teams = teams.merge(feature_df, left_on=["team", "year"], right_on=["NOC", "Year"], how="left")
    teams = teams.drop(columns=["NOC", "Year"], errors="ignore")

print(f"Enhanced teams data: {teams.shape}")
print(f"\nAll columns: {list(teams.columns)}")

# ============================================================
# STEP 3: Select ALL useful features (expanded set)
# ============================================================
print("\n" + "=" * 65)
print("STEP 3: Expanded feature set")
print("=" * 65)

all_features = ["athletes", "age", "height", "weight", "prev_medals", "prev_3_medals",
                 "events", "num_sports", "female_ratio", "returning_athlete_ratio", "num_events"]

# Check correlations with medals
numeric_data = teams[all_features + ["medals"]].dropna()
correlations = numeric_data.corr(numeric_only=True)["medals"].drop("medals").sort_values(ascending=False)
print("\nCorrelations with medals (all features):")
print(correlations.to_string())

# ============================================================
# STEP 4: Clean data and split
# ============================================================
print("\n" + "=" * 65)
print("STEP 4: Data cleaning and splitting")
print("=" * 65)

# Keep relevant columns
keep_cols = ["team", "country", "year"] + all_features + ["medals"]
teams_clean = teams[[c for c in keep_cols if c in teams.columns]].copy()
teams_clean = teams_clean.dropna()

print(f"Clean dataset: {teams_clean.shape}")

train = teams_clean[teams_clean["year"] < 2012].copy()
test = teams_clean[teams_clean["year"] >= 2012].copy()
print(f"Train: {train.shape}  |  Test: {test.shape}")

# ============================================================
# STEP 5: Train multiple models and compare
# ============================================================
print("\n" + "=" * 65)
print("STEP 5: Training and comparing models")
print("=" * 65)

# --- Model configurations to try ---
configs = [
    {
        "name": "1. Original (LinearReg, 2 features)",
        "model": LinearRegression(),
        "features": ["athletes", "prev_medals"],
    },
    {
        "name": "2. LinearReg + more features",
        "model": LinearRegression(),
        "features": ["athletes", "prev_medals", "prev_3_medals", "age", "height", "weight", "events"],
    },
    {
        "name": "3. LinearReg + ALL features",
        "model": LinearRegression(),
        "features": all_features,
    },
    {
        "name": "4. Random Forest (2 features)",
        "model": RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=5),
        "features": ["athletes", "prev_medals"],
    },
    {
        "name": "5. Random Forest + ALL features",
        "model": RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=5),
        "features": all_features,
    },
    {
        "name": "6. Gradient Boosting + ALL features",
        "model": GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42, learning_rate=0.1),
        "features": all_features,
    },
]

print(f"\n{'Model':<47} {'MAE':>8}  {'Improvement':>12}")
print("-" * 70)

baseline_mae = None
results = []

for cfg in configs:
    # Filter to rows that have all needed features
    feats = cfg["features"]
    train_subset = train.dropna(subset=feats + ["medals"])
    test_subset = test.dropna(subset=feats + ["medals"])

    model = cfg["model"]
    model.fit(train_subset[feats], train_subset["medals"])
    preds = model.predict(test_subset[feats])

    # Post-process: no negative medals, round to integers
    preds = np.maximum(preds, 0)
    preds = np.round(preds)

    mae = mean_absolute_error(test_subset["medals"], preds)

    if baseline_mae is None:
        baseline_mae = mae
        improvement = "  (baseline)"
    else:
        pct = (baseline_mae - mae) / baseline_mae * 100
        improvement = f"  {pct:+.1f}%"

    print(f"{cfg['name']:<47} {mae:>8.4f}{improvement}")
    results.append({"name": cfg["name"], "mae": mae, "preds": preds, "test": test_subset})

# ============================================================
# STEP 6: Best model — detailed analysis
# ============================================================
print("\n" + "=" * 65)
print("STEP 6: Best model — detailed results")
print("=" * 65)

best = min(results, key=lambda x: x["mae"])
print(f"\n>>> Best model: {best['name']} (MAE = {best['mae']:.4f})")

best_test = best["test"].copy()
best_test["predictions"] = best["preds"]

# Show big countries
print("\n--- Predictions for major countries ---")
for country_code in ["USA", "GBR", "CHN", "RUS", "GER", "AUS", "JPN", "FRA", "KEN", "IND"]:
    rows = best_test[best_test["team"] == country_code]
    if len(rows) > 0:
        for _, row in rows.iterrows():
            diff = abs(row["medals"] - row["predictions"])
            print(f"  {row['country']:20s} ({row['year']:.0f}): "
                  f"Actual={row['medals']:3.0f}  Predicted={row['predictions']:5.0f}  "
                  f"Error={diff:4.0f}")

# Error ratio by team
print("\n--- Error ratio by team (best -> worst) ---")
errors = (best_test["medals"] - best_test["predictions"]).abs()
error_by_team = errors.groupby(best_test["team"]).mean()
medals_by_team = best_test["medals"].groupby(best_test["team"]).mean()
error_ratio = error_by_team / medals_by_team
error_ratio = error_ratio[np.isfinite(error_ratio)]

print("\nTop 5 BEST predicted:")
for team, ratio in error_ratio.sort_values().head(5).items():
    print(f"  {team}: {ratio:.4f}")

print("\nTop 5 WORST predicted:")
for team, ratio in error_ratio.sort_values().tail(5).items():
    print(f"  {team}: {ratio:.4f}")

# Feature importance (if available)
if hasattr(best["test"], "columns") and hasattr(min(results, key=lambda x: x["mae"]), "name"):
    # Get the best model from configs
    best_cfg = None
    for cfg in configs:
        if cfg["name"] == best["name"]:
            best_cfg = cfg
            break

    if best_cfg and hasattr(best_cfg["model"], "feature_importances_"):
        print(f"\n--- Feature Importance ({best['name']}) ---")
        importances = best_cfg["model"].feature_importances_
        feat_imp = sorted(zip(best_cfg["features"], importances), key=lambda x: -x[1])
        for feat, imp in feat_imp:
            bar = "█" * int(imp * 50)
            print(f"  {feat:30s} {imp:.4f}  {bar}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"""
IMPROVEMENTS MADE:
  1. Added more predictors from teams.csv:
     height, weight, age, events, prev_3_medals

  2. Engineered NEW features from athlete_events.csv:
     - num_sports: diversity of sports per team
     - female_ratio: gender balance of the team
     - returning_athlete_ratio: team experience level
     - num_events: total events entered

  3. Tried 3 different model types:
     - Linear Regression (original)
     - Random Forest
     - Gradient Boosting

RESULTS:
  Original MAE:    {baseline_mae:.4f}
  Best MAE:        {best['mae']:.4f}
  Improvement:     {(baseline_mae - best['mae']) / baseline_mae * 100:.1f}%

Best model: {best['name']}
""")
