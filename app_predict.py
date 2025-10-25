# ============================================================
# Toronto Blue Jays - Win Prediction File Generator
# ============================================================

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Load cleaned merged dataset
data_path = "analysis_outputs/TOR_team_metrics_with_wins_clean.csv"
output_path = "analysis_outputs/TOR_predicted_vs_actual.csv"

df = pd.read_csv(data_path)

# 2. Define features for the prediction model
feature_cols = [c for c in ["Home_Runs", "Runs_Batted_In", "Batting_Average", "OPS", "ERA", "Strikeouts", "WHIP"] if c in df.columns]
target_col = "Wins"

# 3. Prepare training data
X = df[feature_cols].fillna(df[feature_cols].mean())
y = df[target_col]

# 4. Train Linear Regression model on all available data
model = LinearRegression()
model.fit(X, y)

# 5. Predict Wins
df["Predicted_Wins"] = model.predict(X)

# 6. Calculate difference
df["Difference_(Predicted-Actual)"] = df["Predicted_Wins"] - df["Wins"]

# 7. Save results
df.to_csv(output_path, index=False)
print(f"Predictions saved to: {output_path}")

# 8. Optional summary output
print("\nTop 5 Results:")
print(df[["Year", "Wins", "Predicted_Wins", "Difference_(Predicted-Actual)"]].head())
