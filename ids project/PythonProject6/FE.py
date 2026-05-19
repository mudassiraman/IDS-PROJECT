import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# LOAD CLEANED DATA
# ------------------------------------------------------------
df = pd.read_csv("pl_cleaned.csv")
df["Date"] = pd.to_datetime(df["Date"])

print("=" * 60)
print("       PREMIER LEAGUE — FEATURE ENGINEERING")
print("=" * 60)
print(f"\n✅ Loaded pl_cleaned.csv: {df.shape[0]} rows, {df.shape[1]} columns")

# styling
plt.rcParams.update({
    "figure.facecolor" : "#0d1117",
    "axes.facecolor"   : "#161b22",
    "axes.edgecolor"   : "#30363d",
    "axes.labelcolor"  : "#e6edf3",
    "xtick.color"      : "#8b949e",
    "ytick.color"      : "#8b949e",
    "text.color"       : "#e6edf3",
    "grid.color"       : "#21262d",
    "grid.linestyle"   : "--",
    "grid.alpha"       : 0.5,
    "font.family"      : "monospace",
})

HOME_CLR = "#38bdf8"
AWAY_CLR = "#f472b6"
ACCENT   = "#4ade80"
WARN_CLR = "#fb923c"
PURPLE   = "#a78bfa"

# ============================================================
# STEP 1 — FEATURE CREATION
# ============================================================
print("\n" + "=" * 60)
print("  STEP 1 — FEATURE CREATION")
print("=" * 60)

print("\n  1A. Computing Team Ratings (0–10 scale)...")

def compute_team_ratings(df, n=10):
    home_ratings = []
    away_ratings = []
    raw_scores   = []

    for idx, row in df.iterrows():
        match_date = row["Date"]

        for team_type in ["home", "away"]:
            if team_type == "home":
                team = row["HomeTeam"]
            else:
                team = row["AwayTeam"]

            home_mask  = (df["HomeTeam"] == team) & (df["Date"] < match_date)
            away_mask  = (df["AwayTeam"] == team) & (df["Date"] < match_date)

            home_games = df[home_mask][["Date","FTHG","FTAG","HST","HY","HR","FTR"]].copy()
            away_games = df[away_mask][["Date","FTHG","FTAG","AST","AY","AR","FTR"]].copy()

            home_games.rename(columns={"FTHG":"gf","FTAG":"ga","HST":"sot","HY":"yellow","HR":"red"}, inplace=True)
            home_games["win"] = (home_games["FTR"] == "H").astype(int)

            away_games.rename(columns={"FTAG":"gf","FTHG":"ga","AST":"sot","AY":"yellow","AR":"red"}, inplace=True)
            away_games["win"] = (away_games["FTR"] == "A").astype(int)

            combined = pd.concat([
                home_games[["Date","gf","ga","sot","yellow","red","win"]],
                away_games[["Date","gf","ga","sot","yellow","red","win"]]
            ]).sort_values("Date").tail(n)

            if len(combined) == 0:
                raw_score = 0.0
            else:
                avg_gf     = combined["gf"].mean()
                avg_ga     = combined["ga"].mean()
                avg_sot    = combined["sot"].mean()
                avg_cards  = (combined["yellow"] + combined["red"] * 2).mean()
                win_rate   = combined["win"].mean()

                raw_score = (
                    (avg_gf   * 2.0) +
                    (win_rate * 3.0) +
                    (avg_sot  * 0.5) -
                    (avg_ga   * 1.5) -
                    (avg_cards * 0.3)
                )

            raw_scores.append(raw_score)

    raw_arr  = np.array(raw_scores, dtype=float)
    min_val  = raw_arr.min()
    max_val  = raw_arr.max()
    if max_val - min_val == 0:
        norm_arr = np.full_like(raw_arr, 5.0)
    else:
        norm_arr = 10 * (raw_arr - min_val) / (max_val - min_val)

    home_ratings = norm_arr[0::2]
    away_ratings = norm_arr[1::2]

    return home_ratings, away_ratings

home_ratings, away_ratings = compute_team_ratings(df)
df["home_team_rating"] = np.round(home_ratings, 2)
df["away_team_rating"] = np.round(away_ratings, 2)

print("\n  1B. Computing Rating Difference & Ratio...")
df["rating_difference"] = (df["home_team_rating"] - df["away_team_rating"]).round(2)
df["rating_ratio"]      = (df["home_team_rating"] / (df["away_team_rating"] + 0.01)).round(4)

print("\n  1C. Computing Rolling Goal Difference...")
df["home_goal_diff"] = (df["home_avg_goals_scored"] - df["home_avg_goals_conceded"]).round(4)
df["away_goal_diff"] = (df["away_avg_goals_scored"] - df["away_avg_goals_conceded"]).round(4)

print("\n  1D. Computing Home/Away Specific Win Rates...")
def specific_win_rate(df, n=10):
    home_wr = []
    away_wr = []

    for idx, row in df.iterrows():
        match_date = row["Date"]

        home_team  = row["HomeTeam"]
        home_games = df[(df["HomeTeam"] == home_team) & (df["Date"] < match_date)]["FTR"].tail(n)
        h_wr = (home_games == "H").mean() if len(home_games) > 0 else 0.0
        home_wr.append(round(h_wr, 4))

        away_team  = row["AwayTeam"]
        away_games = df[(df["AwayTeam"] == away_team) & (df["Date"] < match_date)]["FTR"].tail(n)
        a_wr = (away_games == "A").mean() if len(away_games) > 0 else 0.0
        away_wr.append(round(a_wr, 4))

    return home_wr, away_wr

home_specific_wr, away_specific_wr = specific_win_rate(df)
df["home_specific_win_rate"] = home_specific_wr
df["away_specific_win_rate"] = away_specific_wr

print(f"\n📌 Total new features created: 8")

# ============================================================
# STEP 3 — FEATURE SELECTION (FIXED - PRE-MATCH VARIABLES ONLY)
# ============================================================
print("\n" + "=" * 60)
print("  STEP 3 — FEATURE SELECTION")
print("=" * 60)

# CRITICAL FIX: Removed in-game stats ("HTHG", "HS", "HST", etc.)
ALL_FEATURES = [
    # Rolling stats from prior match histories
    "home_avg_goals_scored", "home_avg_goals_conceded",
    "home_avg_shots", "home_avg_shots_target",
    "home_avg_corners", "home_win_rate", "home_form_rating",
    "away_avg_goals_scored", "away_avg_goals_conceded",
    "away_avg_shots", "away_avg_shots_target",
    "away_avg_corners", "away_win_rate", "away_form_rating",
    # New engineered pre-match features
    "home_team_rating", "away_team_rating",
    "rating_difference", "rating_ratio",
    "home_goal_diff", "away_goal_diff",
    "home_specific_win_rate", "away_specific_win_rate",
]

TARGET = "FTR_encoded"

X = df[ALL_FEATURES].copy()
y = df[TARGET].copy()

print(f"\n  Starting with {len(ALL_FEATURES)} valid pre-match features before selection")

# ------------------------------------------------------------
# 3A. CORRELATION-BASED SELECTION
# ------------------------------------------------------------
print("\n  3A. Correlation-based filtering (threshold = 0.05)...")
corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
low_corr_features = corr_with_target[corr_with_target < 0.05].index.tolist()

print(f"\n     Dropping weak correlation features:")
for f in low_corr_features:
    print(f"     ✂️  {f:35s} corr={corr_with_target[f]:.4f}")

X_filtered = X.drop(columns=low_corr_features)
print(f"\n     Features remaining after correlation filter: {X_filtered.shape[1]}")

# ------------------------------------------------------------
# 3B. RANDOM FOREST IMPORTANCE-BASED SELECTION
# ------------------------------------------------------------
print("\n  3B. Random Forest feature importance ranking...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_filtered, y)

importance_df = pd.DataFrame({
    "Feature"   : X_filtered.columns,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print(f"\n     {'Rank':<5} {'Feature':<35} {'Importance':>10}")
print(f"     {'-'*5} {'-'*35} {'-'*10}")
for i, row in importance_df.iterrows():
    marker = " ✅" if row["Importance"] >= 0.02 else " ✂️ "
    print(f"     {i+1:<5} {row['Feature']:<35} {row['Importance']:>10.4f}{marker}")

# Keep features with importance >= 0.02
SELECTED_FEATURES = importance_df[importance_df["Importance"] >= 0.02]["Feature"].tolist()
print(f"\n     ✅ Selected {len(SELECTED_FEATURES)} features for modeling")

# ============================================================
# FIGURES GENERATION (Identical to your original plotting logic)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor("#0d1117")
top_features = importance_df.head(20)
colors = [ACCENT if f in SELECTED_FEATURES else WARN_CLR for f in top_features["Feature"]]
bars = ax.barh(top_features["Feature"][::-1], top_features["Importance"][::-1], color=colors[::-1], edgecolor="#0d1117", height=0.7)
ax.set_title("FEATURE IMPORTANCE — Random Forest\n(Unbiased Historical Predictors Only)", color="#e6edf3", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score", color="#e6edf3")
ax.grid(axis="x")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=ACCENT, label="Selected (≥ 0.02)"), Patch(facecolor=WARN_CLR, label="Dropped  (< 0.02)")]
ax.legend(handles=legend_elements, loc="lower right", facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
plt.tight_layout()
plt.savefig("fe_fig1_feature_importance.png", dpi=150, facecolor="#0d1117")
plt.close()

# Figure 2: Team Ratings
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("TEAM RATINGS (0–10) — Based on Last 10 Games", fontsize=13, color="#e6edf3", fontweight="bold")
home_rating_by_team = df.groupby("HomeTeam")["home_team_rating"].mean().sort_values(ascending=False).head(10)
away_rating_by_team = df.groupby("AwayTeam")["away_team_rating"].mean().sort_values(ascending=False).head(10)
axes[0].barh(home_rating_by_team.index[::-1], home_rating_by_team.values[::-1], color=HOME_CLR, edgecolor="#0d1117", height=0.6)
axes[0].set_title("Top 10 — Avg Home Team Rating", color="#e6edf3")
axes[0].set_xlim(0, 10)
axes[0].grid(axis="x")
axes[1].barh(away_rating_by_team.index[::-1], away_rating_by_team.values[::-1], color=AWAY_CLR, edgecolor="#0d1117", height=0.6)
axes[1].set_title("Top 10 — Avg Away Team Rating", color="#e6edf3")
axes[1].set_xlim(0, 10)
axes[1].grid(axis="x")
plt.tight_layout()
plt.savefig("fe_fig2_team_ratings.png", dpi=150, facecolor="#0d1117")
plt.close()

# Figure 3: Rating Diff vs Result
fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#0d1117")
df["Result"] = df["FTR_encoded"].map({2: "Home Win", 1: "Draw", 0: "Away Win"})
for result, color in {"Home Win": HOME_CLR, "Draw": PURPLE, "Away Win": AWAY_CLR}.items():
    subset = df[df["Result"] == result]["rating_difference"]
    ax.hist(subset, bins=20, alpha=0.65, color=color, label=result, edgecolor="#0d1117")
ax.axvline(0, color=WARN_CLR, linestyle="--", linewidth=2, label="Equal Rating")
ax.set_title("RATING DIFFERENCE vs MATCH RESULT\n(Unbiased Pre-Match Matrix)", color="#e6edf3", fontsize=12, fontweight="bold")
ax.set_xlabel("Rating Difference (Home − Away)")
ax.set_ylabel("Frequency")
ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
ax.grid(axis="y")
plt.tight_layout()
plt.savefig("fe_fig3_rating_diff_vs_result.png", dpi=150, facecolor="#0d1117")
plt.close()

# ============================================================
# STEP 4 — FINAL SCALING ON SELECTED FEATURES
# ============================================================
print("\n" + "=" * 60)
print("  STEP 4 — FINAL SCALING ON SELECTED FEATURES")
print("=" * 60)

X_final  = df[SELECTED_FEATURES].copy()
scaler   = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_final), columns=SELECTED_FEATURES)

print(f"\n  Min-Max scaling applied to {len(SELECTED_FEATURES)} selected features ✅")

# SAVE FINAL DATASETS
final_df = X_scaled.copy()
final_df["FTR_encoded"] = y.values
final_df["HomeTeam"]    = df["HomeTeam"].values
final_df["AwayTeam"]    = df["AwayTeam"].values
final_df["Date"]        = df["Date"].values
final_df["FTR"]         = df["FTR"].values
final_df["home_team_rating"] = df["home_team_rating"].values
final_df["away_team_rating"] = df["away_team_rating"].values

final_df.to_csv("pl_final.csv", index=False)
print(f"  💾 Saved clean dataset to: pl_final.csv")
print("=" * 60)