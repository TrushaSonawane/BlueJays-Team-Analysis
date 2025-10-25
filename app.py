import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# -------------------------------------------------
# 1. Load datasets
# -------------------------------------------------
batting_path = "TOR_batting.csv"
pitching_path = "TOR_pitching.csv"
teams_path = "Teams.csv"

batting = pd.read_csv(batting_path)
pitching = pd.read_csv(pitching_path)
teams = pd.read_csv(teams_path)

# -------------------------------------------------
# 2. Merge batting and pitching data
# -------------------------------------------------
merged = pd.merge(batting, pitching, on=["Year", "Name"], suffixes=("_bat", "_pit"))

# -------------------------------------------------
# 3. Merge with team data from Lahman
# -------------------------------------------------
teams.rename(columns={"yearID": "Year"}, inplace=True)
bluejays_teams = teams[teams["teamID"] == "TOR"]

merged_team = pd.merge(merged, bluejays_teams, on="Year", how="left")

# -------------------------------------------------
# 4. Clean data
# -------------------------------------------------
merged_team.replace("—", np.nan, inplace=True)
merged_team.dropna(inplace=True)

# Keep only numeric columns for modeling
numeric_cols = merged_team.select_dtypes(include=[np.number]).columns
cleaned = merged_team[numeric_cols].copy()

# Remove infinite or NaN values
cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
cleaned.dropna(inplace=True)

# -------------------------------------------------
# 5. Define features and target (Win Probability)
# -------------------------------------------------
# Target: classify whether the team won more than 80 games (approx threshold)
cleaned["WinFlag"] = (cleaned["W"] > 80).astype(int)

X = cleaned.drop(columns=["WinFlag", "W"])
y = cleaned["WinFlag"]

# -------------------------------------------------
# 6. Split data and train model
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------------------------------
# 7. Model performance
# -------------------------------------------------
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc:.2f}")

# -------------------------------------------------
# 8. Confusion Matrix Visualization (Blue/Red)
# -------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdBu", 
            xticklabels=["Lost (<80 wins)", "Won (>80 wins)"],
            yticklabels=["Lost (<80 wins)", "Won (>80 wins)"])
plt.title("Blue Jays Win Prediction - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("analysis_outputs/confusion_matrix_bluejays.png", dpi=300)
plt.show()

# -------------------------------------------------
# 9. Save outputs
# -------------------------------------------------
output_dir = "analysis_outputs"
import os
os.makedirs(output_dir, exist_ok=True)

merged_team.to_csv(f"{output_dir}/TOR_team_metrics_with_wins_clean.csv", index=False)

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})
coef_df.to_csv(f"{output_dir}/TOR_model_coefficients.csv", index=False)

print("All outputs saved to:", output_dir)
