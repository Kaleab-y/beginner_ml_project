"""
Olympic Medal Prediction - Machine Learning Project
Based on: Dataquest "Build Your First Machine Learning Project" tutorial

This script predicts how many medals a country will win at the Olympics
using historical data and Linear Regression.
"""

import pandas as pd
import os
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ============================================================
# STEP 1: Load and explore the data
# ============================================================
print("=" * 60)
print("STEP 1: Loading the data")
print("=" * 60)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
teams = pd.read_csv(os.path.join(BASE_DIR, "teams.csv"))
print(f"\nDataset shape: {teams.shape}")
print(f"\nFirst 5 rows:")
print(teams.head())

print(f"\nColumns: {list(teams.columns)}")

# ============================================================
# STEP 2: Select relevant columns
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Feature engineering & selecting relevant features")
print("=" * 60)

# Create prev_medals: each team's medal count from the previous Olympics
teams = teams.sort_values(by=["team", "year"])
teams["prev_medals"] = teams.groupby("team")["medals"].shift(1)

teams = teams[["team", "country", "year", "athletes", "age", "prev_medals", "medals"]]
print(f"\nSelected columns: {list(teams.columns)}")

# ============================================================
# STEP 3: Explore correlations
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Exploring correlations with 'medals'")
print("=" * 60)

numeric_cols = teams.select_dtypes(include=[np.number])
correlations = numeric_cols.corr()["medals"]
print(f"\nCorrelations with medals:")
print(correlations)

# ============================================================
# STEP 4: Check and handle missing values
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Handling missing values")
print("=" * 60)

missing_count = teams.isnull().any(axis=1).sum()
print(f"\nRows with missing values: {missing_count}")
print(f"Dataset shape before dropping NaN: {teams.shape}")

teams = teams.dropna()
print(f"Dataset shape after dropping NaN:  {teams.shape}")

# ============================================================
# STEP 5: Split data into train/test
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Splitting data (train: <2012, test: >=2012)")
print("=" * 60)

train = teams[teams["year"] < 2012].copy()
test = teams[teams["year"] >= 2012].copy()

print(f"\nTraining set shape: {train.shape}  (~80% of data)")
print(f"Test set shape:     {test.shape}  (~20% of data)")

# ============================================================
# STEP 6: Train the Linear Regression model
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Training a Linear Regression model")
print("=" * 60)

reg = LinearRegression()
predictors = ["athletes", "prev_medals"]

print(f"\nPredictors: {predictors}")
print(f"Target: medals")

reg.fit(train[predictors], train["medals"])

print(f"\nModel coefficients:")
for name, coef in zip(predictors, reg.coef_):
    print(f"  {name}: {coef:.6f}")
print(f"  intercept: {reg.intercept_:.6f}")

# ============================================================
# STEP 7: Make predictions and evaluate
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Making predictions and evaluating")
print("=" * 60)

predictions = reg.predict(test[predictors])
test["predictions"] = predictions

# Clip negative predictions to 0 (can't win negative medals)
test.loc[test["predictions"] < 0, "predictions"] = 0

# Round predictions (medals are whole numbers)
test["predictions"] = test["predictions"].round()

# Calculate Mean Absolute Error
error = mean_absolute_error(test["medals"], test["predictions"])
print(f"\nMean Absolute Error (MAE): {error:.4f}")

# Medal statistics for context
print(f"\nMedal statistics across all data:")
print(teams.describe()["medals"])

# ============================================================
# STEP 8: Examine specific countries
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Examining predictions for specific countries")
print("=" * 60)

# Reset predictions (without rounding/clipping for detailed look)
test["predictions"] = predictions

print("\n--- USA ---")
print(test[test["team"] == "USA"][["team", "country", "year", "athletes", "prev_medals", "medals", "predictions"]].to_string(index=False))

print("\n--- India ---")
print(test[test["team"] == "IND"][["team", "country", "year", "athletes", "prev_medals", "medals", "predictions"]].to_string(index=False))

# ============================================================
# STEP 9: Error analysis by team
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Error analysis by team")
print("=" * 60)

errors = (test["medals"] - predictions).abs()
error_by_team = errors.groupby(test["team"]).mean()
medals_by_team = test["medals"].groupby(test["team"]).mean()
error_ratio = error_by_team / medals_by_team
error_ratio = error_ratio[np.isfinite(error_ratio)]

print("\nTop 10 BEST predicted teams (lowest error ratio):")
print(error_ratio.sort_values().head(10))

print("\nTop 10 WORST predicted teams (highest error ratio):")
print(error_ratio.sort_values().tail(10))

print("\n" + "=" * 60)
print("DONE! Project complete.")
print("=" * 60)
print("""
SUMMARY:
- We used historical Olympic data (teams.csv) to predict medal counts
- Features used: number of athletes, previous medal count
- Model: Linear Regression (from scikit-learn)
- The model achieves a MAE of ~3.3 (off by ~3 medals on average)
- Works best for countries with high medal counts (USA, Russia, etc.)
- Struggles with countries that win few medals
""")
