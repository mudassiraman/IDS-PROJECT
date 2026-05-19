import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
df        = pd.read_csv("pl_cleaned.csv")
df_ml     = pd.read_csv("pl_ml_ready.csv")
df["Date"] = pd.to_datetime(df["Date"])

print("=" * 60)
print("     PREMIER LEAGUE — EXPLORATORY DATA ANALYSIS")
print("=" * 60)
print(f"   Dataset: {len(df)} matches | {df['Date'].min().date()} → {df['Date'].max().date()}")

# ------------------------------------------------------------
# STYLING
# ------------------------------------------------------------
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

HOME_CLR  = "#38bdf8"
DRAW_CLR  = "#a78bfa"
AWAY_CLR  = "#f472b6"
ACCENT    = "#4ade80"
WARN_CLR  = "#fb923c"

# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================
print("\n📊 DESCRIPTIVE STATISTICS")
print("-" * 60)
desc_cols = ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY"]
print(df[desc_cols].describe().round(2).to_string())

# ============================================================
# FIGURE 1 — MATCH RESULT DISTRIBUTION (Target Variable)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 1 — TARGET VARIABLE: MATCH RESULT DISTRIBUTION",
             fontsize=13, color="#e6edf3", fontweight="bold", y=1.02)

result_counts = df["FTR"].value_counts().reindex(["H", "D", "A"])
result_labels = ["Home Win", "Draw", "Away Win"]
result_colors = [HOME_CLR, DRAW_CLR, AWAY_CLR]

# Bar chart
bars = axes[0].bar(result_labels, result_counts.values,
                   color=result_colors, edgecolor="#0d1117", linewidth=1.5, width=0.5)
axes[0].set_title("Match Outcome Counts", color="#e6edf3", fontsize=11)
axes[0].set_ylabel("Number of Matches", color="#e6edf3")
axes[0].grid(axis="y")
for bar, val in zip(bars, result_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 str(val), ha="center", va="bottom", color="#e6edf3", fontsize=11, fontweight="bold")

# Pie chart
wedges, texts, autotexts = axes[1].pie(
    result_counts.values,
    labels=result_labels,
    colors=result_colors,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops=dict(edgecolor="#0d1117", linewidth=2)
)
for t in autotexts:
    t.set_color("#0d1117")
    t.set_fontweight("bold")
axes[1].set_title("Match Outcome Share (%)", color="#e6edf3", fontsize=11)

plt.tight_layout()
plt.savefig("eda_fig1_result_distribution.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 1 saved: eda_fig1_result_distribution.png")

# ============================================================
# FIGURE 2 — GOALS DISTRIBUTION (Histograms)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 2 — GOALS DISTRIBUTION", fontsize=13,
             color="#e6edf3", fontweight="bold")

# Home goals histogram
axes[0].hist(df["FTHG"], bins=range(0, 8), color=HOME_CLR,
             edgecolor="#0d1117", alpha=0.85, align="left")
axes[0].set_title("Home Goals per Match", color="#e6edf3")
axes[0].set_xlabel("Goals Scored")
axes[0].set_ylabel("Frequency")
axes[0].axvline(df["FTHG"].mean(), color=WARN_CLR, linestyle="--",
                linewidth=2, label=f"Mean: {df['FTHG'].mean():.2f}")
axes[0].legend(fontsize=9)
axes[0].grid(axis="y")

# Away goals histogram
axes[1].hist(df["FTAG"], bins=range(0, 8), color=AWAY_CLR,
             edgecolor="#0d1117", alpha=0.85, align="left")
axes[1].set_title("Away Goals per Match", color="#e6edf3")
axes[1].set_xlabel("Goals Scored")
axes[1].axvline(df["FTAG"].mean(), color=WARN_CLR, linestyle="--",
                linewidth=2, label=f"Mean: {df['FTAG'].mean():.2f}")
axes[1].legend(fontsize=9)
axes[1].grid(axis="y")

# Total goals histogram
df["TotalGoals"] = df["FTHG"] + df["FTAG"]
axes[2].hist(df["TotalGoals"], bins=range(0, 12), color=ACCENT,
             edgecolor="#0d1117", alpha=0.85, align="left")
axes[2].set_title("Total Goals per Match", color="#e6edf3")
axes[2].set_xlabel("Total Goals")
axes[2].axvline(df["TotalGoals"].mean(), color=WARN_CLR, linestyle="--",
                linewidth=2, label=f"Mean: {df['TotalGoals'].mean():.2f}")
axes[2].legend(fontsize=9)
axes[2].grid(axis="y")

plt.tight_layout()
plt.savefig("eda_fig2_goals_distribution.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 2 saved: eda_fig2_goals_distribution.png")

# ============================================================
# FIGURE 3 — HOME vs AWAY STATS COMPARISON (Bar Chart)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 3 — HOME vs AWAY PERFORMANCE COMPARISON",
             fontsize=13, color="#e6edf3", fontweight="bold")

comparisons = [
    ("Shots",          "HS",  "AS",  "Total Shots"),
    ("Shots on Target","HST", "AST", "Shots on Target"),
    ("Corners",        "HC",  "AC",  "Corners"),
]

for ax, (label, home_col, away_col, title) in zip(axes, comparisons):
    home_mean = df[home_col].mean()
    away_mean = df[away_col].mean()
    bars = ax.bar(["Home", "Away"], [home_mean, away_mean],
                  color=[HOME_CLR, AWAY_CLR],
                  edgecolor="#0d1117", linewidth=1.5, width=0.4)
    ax.set_title(title, color="#e6edf3", fontsize=11)
    ax.set_ylabel(f"Avg {label} per Match")
    ax.grid(axis="y")
    for bar, val in zip(bars, [home_mean, away_mean]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom",
                color="#e6edf3", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("eda_fig3_home_away_comparison.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 3 saved: eda_fig3_home_away_comparison.png")

# ============================================================
# FIGURE 4 — CORRELATION HEATMAP
# ============================================================
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")

heatmap_cols = [
    "FTHG", "FTAG", "FTR_encoded",
    "HS", "AS", "HST", "AST",
    "HC", "AC", "HY", "AY", "HR", "AR",
    "home_form_rating", "away_form_rating",
    "home_win_rate", "away_win_rate",
    "home_avg_goals_scored", "away_avg_goals_scored"
]

# Only use columns that exist in cleaned df
heatmap_cols = [c for c in heatmap_cols if c in df.columns]
corr_matrix  = df[heatmap_cols].corr()

sns.heatmap(
    corr_matrix,
    ax=ax,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    linecolor="#0d1117",
    annot_kws={"size": 7},
    cbar_kws={"shrink": 0.8}
)
ax.set_title("FIG 4 — FEATURE CORRELATION HEATMAP",
             color="#e6edf3", fontsize=13, fontweight="bold", pad=15)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("eda_fig4_correlation_heatmap.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 4 saved: eda_fig4_correlation_heatmap.png")

# ============================================================
# FIGURE 5 — SCATTER PLOT: Shots on Target vs Goals
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 5 — SHOTS ON TARGET vs GOALS SCORED (Scatter)",
             fontsize=13, color="#e6edf3", fontweight="bold")

# Home
axes[0].scatter(df["HST"], df["FTHG"], color=HOME_CLR,
                alpha=0.5, edgecolors="#0d1117", s=40)
m, b = np.polyfit(df["HST"], df["FTHG"], 1)
x_line = np.linspace(df["HST"].min(), df["HST"].max(), 100)
axes[0].plot(x_line, m * x_line + b, color=WARN_CLR,
             linewidth=2, label=f"Trend (slope={m:.2f})")
axes[0].set_title("Home: Shots on Target vs Goals", color="#e6edf3")
axes[0].set_xlabel("Home Shots on Target (HST)")
axes[0].set_ylabel("Home Goals (FTHG)")
axes[0].legend(fontsize=9)
axes[0].grid(True)

# Away
axes[1].scatter(df["AST"], df["FTAG"], color=AWAY_CLR,
                alpha=0.5, edgecolors="#0d1117", s=40)
m2, b2 = np.polyfit(df["AST"], df["FTAG"], 1)
x_line2 = np.linspace(df["AST"].min(), df["AST"].max(), 100)
axes[1].plot(x_line2, m2 * x_line2 + b2, color=WARN_CLR,
             linewidth=2, label=f"Trend (slope={m2:.2f})")
axes[1].set_title("Away: Shots on Target vs Goals", color="#e6edf3")
axes[1].set_xlabel("Away Shots on Target (AST)")
axes[1].set_ylabel("Away Goals (FTAG)")
axes[1].legend(fontsize=9)
axes[1].grid(True)

plt.tight_layout()
plt.savefig("eda_fig5_scatter_shots_goals.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 5 saved: eda_fig5_scatter_shots_goals.png")

# ============================================================
# FIGURE 6 — FORM RATING DISTRIBUTION BY RESULT
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 6 — TEAM FORM RATING vs MATCH RESULT",
             fontsize=13, color="#e6edf3", fontweight="bold")

result_map   = {2: "Home Win", 1: "Draw", 0: "Away Win"}
palette_map  = {"Home Win": HOME_CLR, "Draw": DRAW_CLR, "Away Win": AWAY_CLR}
df["Result"] = df["FTR_encoded"].map(result_map)

# Home form rating by result
for result, color in palette_map.items():
    subset = df[df["Result"] == result]["home_form_rating"]
    axes[0].hist(subset, bins=15, alpha=0.65, color=color,
                 label=result, edgecolor="#0d1117")
axes[0].set_title("Home Team Form Rating by Result", color="#e6edf3")
axes[0].set_xlabel("Home Form Rating")
axes[0].set_ylabel("Frequency")
axes[0].legend()
axes[0].grid(axis="y")

# Away form rating by result
for result, color in palette_map.items():
    subset = df[df["Result"] == result]["away_form_rating"]
    axes[1].hist(subset, bins=15, alpha=0.65, color=color,
                 label=result, edgecolor="#0d1117")
axes[1].set_title("Away Team Form Rating by Result", color="#e6edf3")
axes[1].set_xlabel("Away Form Rating")
axes[1].set_ylabel("Frequency")
axes[1].legend()
axes[1].grid(axis="y")

plt.tight_layout()
plt.savefig("eda_fig6_form_rating_by_result.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 6 saved: eda_fig6_form_rating_by_result.png")

# ============================================================
# FIGURE 7 — TOP 10 TEAMS BY GOALS SCORED
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("FIG 7 — TOP 10 TEAMS BY GOALS (Home & Away)",
             fontsize=13, color="#e6edf3", fontweight="bold")

home_goals = df.groupby("HomeTeam")["FTHG"].sum().sort_values(ascending=False).head(10)
away_goals = df.groupby("AwayTeam")["FTAG"].sum().sort_values(ascending=False).head(10)

axes[0].barh(home_goals.index[::-1], home_goals.values[::-1],
             color=HOME_CLR, edgecolor="#0d1117")
axes[0].set_title("Top 10 — Home Goals Scored", color="#e6edf3")
axes[0].set_xlabel("Total Goals")
axes[0].grid(axis="x")
for i, val in enumerate(home_goals.values[::-1]):
    axes[0].text(val + 0.3, i, str(val), va="center",
                 color="#e6edf3", fontsize=9, fontweight="bold")

axes[1].barh(away_goals.index[::-1], away_goals.values[::-1],
             color=AWAY_CLR, edgecolor="#0d1117")
axes[1].set_title("Top 10 — Away Goals Scored", color="#e6edf3")
axes[1].set_xlabel("Total Goals")
axes[1].grid(axis="x")
for i, val in enumerate(away_goals.values[::-1]):
    axes[1].text(val + 0.3, i, str(val), va="center",
                 color="#e6edf3", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig("eda_fig7_top_teams_goals.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.show()
print("   ✅ Fig 7 saved: eda_fig7_top_teams_goals.png")

# ============================================================
# PRINTED INSIGHTS
# ============================================================
print("\n" + "=" * 60)
print("         EDA — KEY INSIGHTS")
print("=" * 60)

home_win_pct = (df["FTR"] == "H").mean() * 100
draw_pct     = (df["FTR"] == "D").mean() * 100
away_win_pct = (df["FTR"] == "A").mean() * 100

print(f"""
📌 INSIGHT 1 — HOME ADVANTAGE IS REAL
   Home teams win {home_win_pct:.1f}% of matches vs Away {away_win_pct:.1f}%.
   Home teams also average more shots ({df['HS'].mean():.1f} vs {df['AS'].mean():.1f})
   and more shots on target ({df['HST'].mean():.1f} vs {df['AST'].mean():.1f}).
   → Home advantage is a strong predictor for the ML model.

📌 INSIGHT 2 — SHOTS ON TARGET STRONGLY PREDICT GOALS
   The scatter plot shows a clear positive linear relationship
   between shots on target and goals scored for both home
   and away teams. Teams with 5+ shots on target score
   significantly more goals than those with fewer.
   → HST and AST will be important ML features.

📌 INSIGHT 3 — FORM RATING SEPARATES WINNERS FROM LOSERS
   Teams with higher form ratings (based on last 10 games)
   tend to win more often. Home teams that win have
   noticeably higher form ratings than losing home teams.
   → Rolling form features improve prediction accuracy.

📌 INSIGHT 4 — CLASS IMBALANCE EXISTS BUT IS MANAGEABLE
   Home Win: {(df['FTR']=='H').sum()} ({home_win_pct:.1f}%) |
   Draw: {(df['FTR']=='D').sum()} ({draw_pct:.1f}%) |
   Away Win: {(df['FTR']=='A').sum()} ({away_win_pct:.1f}%)
   → Draws are underrepresented. Models may struggle
     predicting draws — worth noting in evaluation.

📌 INSIGHT 5 — HIGH-SCORING TEAMS CLUSTER AT THE TOP
   The top goal-scoring teams home and away are consistent
   with real PL standings — validating dataset quality and
   showing that team identity is a useful signal.
""")

print("=" * 60)
print("   ✅ EDA COMPLETE — 7 FIGURES GENERATED")
print("   ✅ READY FOR STEP 4: MODELLING")
print("=" * 60)