import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("     EVALUATION — ALL 3 MODELS COMPARED")
print("=" * 55)

# ============================================================
# 1. LOAD RESULTS SAVED BY MODELING.PY
# ============================================================
try:
    rf_res  = joblib.load("models/rf_results.pkl")
    xgb_res = joblib.load("models/xgb_results.pkl")
    lr_res  = joblib.load("models/lr_results.pkl")
    print("\n✅ Loaded results for all 3 models")
except FileNotFoundError as e:
    print(f"\n❌ Missing file: {e}")
    print("Please run modeling.py first:")
    print("  python modeling.py")
    exit()

results = [rf_res, xgb_res, lr_res]

# ============================================================
# 2. PRINT COMPARISON TABLE
# ============================================================
comparison = pd.DataFrame(results)[
    ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
]

print("\n" + "=" * 55)
print("  MODEL COMPARISON TABLE")
print("=" * 55)
print(f"\n  {'Model':<22} {'Accuracy':>10} {'Precision':>10} "
      f"{'Recall':>10} {'F1-Score':>10}")
print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
for _, row in comparison.iterrows():
    print(f"  {row['Model']:<22} "
          f"{row['Accuracy']:>10.4f} "
          f"{row['Precision']:>10.4f} "
          f"{row['Recall']:>10.4f} "
          f"{row['F1-Score']:>10.4f}")

# ============================================================
# 3. PICK BEST MODEL BY F1-SCORE
# ============================================================
best_idx = comparison["F1-Score"].idxmax()
best     = comparison.loc[best_idx]

print(f"\n  🏆 Best Model  : {best['Model']}")
print(f"     Accuracy   : {best['Accuracy']*100:.1f}%")
print(f"     Precision  : {best['Precision']*100:.1f}%")
print(f"     Recall     : {best['Recall']*100:.1f}%")
print(f"     F1-Score   : {best['F1-Score']*100:.1f}%")

# ============================================================
# 4. SAVE BEST MODEL & MANAGE SCALER DEPLOYMENT (Pipeline Fix)
# ============================================================
model_file_map = {
    "Random Forest"       : "models/rf_model.pkl",
    "XGBoost"             : "models/xgb_model.pkl",
    "Logistic Regression" : "models/lr_model.pkl"
}

# Export the chosen model architecture
best_model = joblib.load(model_file_map[best["Model"]])
joblib.dump(best_model,    "models/best_model.pkl")
joblib.dump(best["Model"], "models/best_model_name.pkl")

print(f"\n✅ Saved production artifact: models/best_model.pkl ({best['Model']})")
print(f"✅ Saved production reference: models/best_model_name.pkl")

# Lifecycle Management for Feature Scalers
scaler_prod_path = "models/scaler.pkl"
scaler_source_path = "models/lr_scaler.pkl"

if best["Model"] == "Logistic Regression":
    if os.path.exists(scaler_source_path):
        fitted_scaler = joblib.load(scaler_source_path)
        joblib.dump(fitted_scaler, scaler_prod_path)
        print(f"✅ Route Scaler: Registered '{scaler_source_path}' -> '{scaler_prod_path}' for web app inference.")
    else:
        print(f"⚠️ Warning: Logistic Regression won but '{scaler_source_path}' was not found!")
else:
    # If a tree model wins, remove any lingering production scaler so app.py doesn't scale raw values
    if os.path.exists(scaler_prod_path):
        os.remove(scaler_prod_path)
    print("ℹ️ Pipeline Note: Tree-based model selected. Production scaler cleared (not required).")

# ============================================================
# 5. STYLING FOR PLOTS
# ============================================================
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

RF_CLR  = "#38bdf8"   # blue
XGB_CLR = "#4ade80"   # green
LR_CLR  = "#f472b6"   # pink
colors  = [RF_CLR, XGB_CLR, LR_CLR]
labels  = ["RF", "XGB", "LR"]
CLASS_NAMES = ["Away Win", "Draw", "Home Win"]

# ============================================================
# 6. FIGURE 1 — CONFUSION MATRICES SIDE BY SIDE
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Confusion Matrices — All 3 Models",
             fontsize=13, color="#e6edf3", fontweight="bold")

cmap_map = {
    "Random Forest"       : "Blues",
    "XGBoost"             : "Greens",
    "Logistic Regression" : "RdPu"
}

for ax, res in zip(axes, results):
    sns.heatmap(
        res["cm"],
        annot=True, fmt="d",
        cmap=cmap_map[res["Model"]],
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        linewidths=0.5,
        linecolor="#0d1117",
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"}
    )
    ax.set_title(
        f"{res['Model']}\nAccuracy: {res['Accuracy']*100:.1f}%  "
        f"F1: {res['F1-Score']*100:.1f}%",
        color="#e6edf3", fontsize=11, fontweight="bold"
    )
    ax.set_xlabel("Predicted", color="#e6edf3")
    ax.set_ylabel("Actual",    color="#e6edf3")

plt.tight_layout()
plt.savefig("eval_fig1_confusion_matrices.png", dpi=150,
            bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("\n✅ Saved: eval_fig1_confusion_matrices.png")

# ============================================================
# 7. FIGURE 2 — METRIC COMPARISON BAR CHART
# ============================================================
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Model Metric Comparison — RF vs XGBoost vs Logistic Regression",
             fontsize=13, color="#e6edf3", fontweight="bold")

for ax, metric in zip(axes, metrics):
    values   = [rf_res[metric], xgb_res[metric], lr_res[metric]]
    best_val = max(values)
    bars     = ax.bar(labels, values, color=colors,
                      edgecolor="#0d1117", width=0.5)
    ax.set_title(metric, color="#e6edf3", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.grid(axis="y")

    for bar, val in zip(bars, values):
        label = f"{val:.3f}" + (" ⭐" if val == best_val else "")
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            label, ha="center", va="bottom",
            color="#e6edf3", fontsize=10, fontweight="bold"
        )

plt.tight_layout()
plt.savefig("eval_fig2_metric_comparison.png", dpi=150,
            bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: eval_fig2_metric_comparison.png")

# ============================================================
# 8. FINAL WRITTEN SUMMARY
# ============================================================
print("\n" + "=" * 55)
print("            EVALUATION SUMMARY")
print("=" * 55)
print(f"""
  All 3 models were trained on the same Premier League
  dataset using an 80/20 train/test split with identical
  features.

  Random Forest       — Accuracy: {rf_res['Accuracy']*100:.1f}%  F1: {rf_res['F1-Score']*100:.1f}%
  XGBoost             — Accuracy: {xgb_res['Accuracy']*100:.1f}%  F1: {xgb_res['F1-Score']*100:.1f}%
  Logistic Regression — Accuracy: {lr_res['Accuracy']*100:.1f}%  F1: {lr_res['F1-Score']*100:.1f}%

  Why F1-Score was used to pick the best model:
  The dataset has class imbalance — Draws (98 matches)
  are underrepresented vs Home Wins (152 matches).
  A model that ignores Draws can still score high Accuracy
  but F1-Score penalises it for missing any class.

  🏆 Best Model : {best['Model']}
     This model achieved the highest F1-Score and has
     been safely compiled with its dependencies for the
     Streamlit prediction app.
""")
print("=" * 55)
print("✅ EVALUATION COMPLETE — Run app.py next")
print("   streamlit run app.py")
print("=" * 55)