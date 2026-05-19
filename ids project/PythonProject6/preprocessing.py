import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. LOAD RAW DATA
# ------------------------------------------------------------
CSV_FILE = "E0.csv"

df = pd.read_csv(CSV_FILE)

print("=" * 60)
print("     PREMIER LEAGUE — PREPROCESSING & CLEANING")
print("=" * 60)
print(f"\n✅ Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ------------------------------------------------------------
# 2. SELECT ONLY RELEVANT COLUMNS
#    Keep match stats to compute rolling features, drop betting odds
# ------------------------------------------------------------
KEEP_COLS = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",  # Full time goals + result (TARGET)
    "HTHG", "HTAG", "HTR",  # Half time goals + result
    "HS", "AS",  # Shots
    "HST", "AST",  # Shots on target
    "HF", "AF",  # Fouls
    "HC", "AC",  # Corners
    "HY", "AY",  # Yellow cards
    "HR", "AR"  # Red cards
]

df = df[KEEP_COLS].copy()
print(f"\n📌 STEP 1 — Column Selection")
print(f"   Kept {len(KEEP_COLS)} columns to extract rolling historical profiles.")

# ------------------------------------------------------------
# 3. PARSE DATE
# ------------------------------------------------------------
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values("Date").reset_index(drop=True)
print(f"\n📅 STEP 2 — Date Parsing")
print(f"   Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")

# ------------------------------------------------------------
# 4. HANDLE MISSING VALUES
# ------------------------------------------------------------
print(f"\n🔍 STEP 3 — Missing Values")
before_missing = df.isnull().sum().sum()

numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

after_missing = df.isnull().sum().sum()
print(f"   Missing values handled successfully ✅")

# ------------------------------------------------------------
# 5. REMOVE DUPLICATE ROWS
# ------------------------------------------------------------
df.drop_duplicates(inplace=True)

# ------------------------------------------------------------
# 6. REMOVE ROWS WHERE MATCH NOT YET PLAYED (no FTR)
# ------------------------------------------------------------
df = df[df["FTR"].notna()].copy()

# ------------------------------------------------------------
# 7. ENGINEER ROLLING LAST-10-GAME FEATURES
#    (Note: This historical rolling calculator works beautifully!)
# ------------------------------------------------------------
print(f"\n⚙️  STEP 6 — Rolling Last-10-Game Feature Engineering")


def get_rolling_stats(df, team_col, goals_for_col, goals_against_col,
                      shots_col, shots_target_col, corners_col, prefix, n=10):
    results = []

    for idx, row in df.iterrows():
        team = row[team_col]
        match_date = row["Date"]

        home_mask = (df["HomeTeam"] == team) & (df["Date"] < match_date)
        away_mask = (df["AwayTeam"] == team) & (df["Date"] < match_date)

        home_games = df[home_mask][["Date", "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "FTR"]].copy()
        away_games = df[away_mask][["Date", "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "FTR"]].copy()

        home_games.rename(columns={
            "FTHG": "gf", "FTAG": "ga",
            "HS": "shots", "HST": "shots_target", "HC": "corners"
        }, inplace=True)
        home_games["win"] = (home_games["FTR"] == "H").astype(int)

        away_games.rename(columns={
            "FTAG": "gf", "FTHG": "ga",
            "AS": "shots", "AST": "shots_target", "AC": "corners"
        }, inplace=True)
        away_games["win"] = (away_games["FTR"] == "A").astype(int)

        combined = pd.concat([
            home_games[["Date", "gf", "ga", "shots", "shots_target", "corners", "win"]],
            away_games[["Date", "gf", "ga", "shots", "shots_target", "corners", "win"]]
        ]).sort_values("Date").tail(n)

        if len(combined) == 0:
            results.append({
                f"{prefix}_avg_goals_scored": 0,
                f"{prefix}_avg_goals_conceded": 0,
                f"{prefix}_avg_shots": 0,
                f"{prefix}_avg_shots_target": 0,
                f"{prefix}_avg_corners": 0,
                f"{prefix}_win_rate": 0,
                f"{prefix}_form_rating": 0,
                f"{prefix}_games_available": 0
            })
        else:
            avg_gf = combined["gf"].mean()
            avg_ga = combined["ga"].mean()
            avg_shots = combined["shots"].mean()
            avg_sot = combined["shots_target"].mean()
            avg_corners = combined["corners"].mean()
            win_rate = combined["win"].mean()

            form_rating = round(
                (avg_gf * 2) +
                (win_rate * 3) +
                (avg_sot * 0.5) -
                (avg_ga * 1.5), 4
            )

            results.append({
                f"{prefix}_avg_goals_scored": round(avg_gf, 4),
                f"{prefix}_avg_goals_conceded": round(avg_ga, 4),
                f"{prefix}_avg_shots": round(avg_shots, 4),
                f"{prefix}_avg_shots_target": round(avg_sot, 4),
                f"{prefix}_avg_corners": round(avg_corners, 4),
                f"{prefix}_win_rate": round(win_rate, 4),
                f"{prefix}_form_rating": form_rating,
                f"{prefix}_games_available": len(combined)
            })

    return pd.DataFrame(results, index=df.index)


print("   Computing home team rolling stats...")
home_features = get_rolling_stats(df, "HomeTeam", "FTHG", "FTAG", "HS", "HST", "HC", prefix="home")

print("   Computing away team rolling stats...")
away_features = get_rolling_stats(df, "AwayTeam", "FTAG", "FTHG", "AS", "AST", "AC", prefix="away")

df = pd.concat([df.reset_index(drop=True),
                home_features.reset_index(drop=True),
                away_features.reset_index(drop=True)], axis=1)

print(f"   ✅ Rolling features added successfully.")

# ------------------------------------------------------------
# 8. ENCODE TARGET VARIABLE
# ------------------------------------------------------------
ftr_map = {"H": 2, "D": 1, "A": 0}
df["FTR_encoded"] = df["FTR"].map(ftr_map)

# ------------------------------------------------------------
# 9. DEFINE FINAL FEATURE SET FOR ML (FIXED - NO LOOK-AHEAD BIAS)
#    We only use features known BEFORE the match starts.
# ------------------------------------------------------------
ML_FEATURES = [
    # Rolling last-10 home team features
    "home_avg_goals_scored", "home_avg_goals_conceded",
    "home_avg_shots", "home_avg_shots_target",
    "home_avg_corners", "home_win_rate", "home_form_rating",

    # Rolling last-10 away team features
    "away_avg_goals_scored", "away_avg_goals_conceded",
    "away_avg_shots", "away_avg_shots_target",
    "away_avg_corners", "away_win_rate", "away_form_rating",
]

TARGET = "FTR_encoded"

# ------------------------------------------------------------
# 10. NORMALISE FEATURES (Min-Max Scaling)
# ------------------------------------------------------------
print(f"\n📏 STEP 8 — Feature Normalisation (Min-Max Scaling)")

X = df[ML_FEATURES].copy()
y = df[TARGET].copy()

scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=ML_FEATURES)

print(f"   All {len(ML_FEATURES)} pre-match features scaled to range [0, 1] ✅")

# ------------------------------------------------------------
# 11. SAVE CLEANED DATA
# ------------------------------------------------------------
df.to_csv("pl_cleaned.csv", index=False)

ml_ready = X_scaled.copy()
ml_ready["FTR_encoded"] = y.values
ml_ready["HomeTeam"] = df["HomeTeam"].values
ml_ready["AwayTeam"] = df["AwayTeam"].values
ml_ready["Date"] = df["Date"].values
ml_ready["FTR"] = df["FTR"].values
ml_ready.to_csv("pl_ml_ready.csv", index=False)

print(f"\n💾 STEP 9 — Saving Outputs")
print(f"   ✅ pl_ml_ready.csv   — Ready for clean, un-biased ML training")
print("=" * 60)