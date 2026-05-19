import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.ensemble        import RandomForestClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics         import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score,
    f1_score, classification_report
)
from xgboost import XGBClassifier

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv("pl_final.csv")

DROP = ["FTR_encoded", "HomeTeam", "AwayTeam", "Date", "FTR",
        "home_team_rating", "away_team_rating"]

X = df.drop(columns=[c for c in DROP if c in df.columns])
y = df["FTR_encoded"]  # 0=Away Win  1=Draw  2=Home Win

print("=" * 55)
print("        PREMIER LEAGUE — MODELLING")
print("=" * 55)
print(f"\nTotal matches : {len(df)}")
print(f"Features used : {X.shape[1]}")
print(f"\nClass breakdown:")
print(f"  Home Win  : {(y==2).sum()} matches")
print(f"  Draw      : {(y==1).sum()} matches")
print(f"  Away Win  : {(y==0).sum()} matches")

# ============================================================
# 2. TRAIN / TEST SPLIT  80% train — 20% test
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain/Test Split:")
print(f"  Training : {len(X_train)} matches (80%)")
print(f"  Testing  : {len(X_test)}  matches (20%)")

# ============================================================
# 3. DEFINE MODELS
# ============================================================

# Random Forest — many trees voting together
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=8,
    random_state=42, class_weight="balanced"
)

# XGBoost — trees built sequentially, each fixing last
xgb_model = XGBClassifier(
    n_estimators=100, max_depth=4, learning_rate=0.1,
    random_state=42, eval_metric="mlogloss", verbosity=0
)

# Logistic Regression — simple linear baseline
lr_model = LogisticRegression(
    max_iter=1000, random_state=42,
    class_weight="balanced", solver="lbfgs"
)

# Initialize and fit the scaler on your feature columns
scaler = MinMaxScaler()
X_encoded_scaled = scaler.fit_transform(X)

# 👇 PASTE THE SNIPPET HERE (At the bottom of Step 3.5) 👇
import joblib
import os
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")
print("✅ Saved MinMaxScaler to models/scaler.pkl")

# ============================================================
# 4. TRAIN
# ============================================================
print("\nTraining models...")
rf_model.fit(X_train, y_train);  print("  ✅ Random Forest       — trained")
xgb_model.fit(X_train, y_train); print("  ✅ XGBoost             — trained")
lr_model.fit(X_train, y_train);  print("  ✅ Logistic Regression — trained")

# ============================================================
# 5. PREDICT
# ============================================================
rf_pred  = rf_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)
lr_pred  = lr_model.predict(X_test)

# ============================================================
# 6. EVALUATION — all 6 required steps per model
# ============================================================
CLASS_NAMES = ["Away Win", "Draw", "Home Win"]

def evaluate(model_name, y_test, y_pred):
    cm   = confusion_matrix(y_test, y_pred)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 55)
    print(f"  RESULTS — {model_name}")
    print("=" * 55)

    # STEP 1 — CONFUSION MATRIX
    print("\n  STEP 1 — CONFUSION MATRIX")
    print(f"  {'':13} {'Pred Away':>10} {'Pred Draw':>10} {'Pred Home':>10}")
    print(f"  {'Actual Away':13} {cm[0][0]:>10} {cm[0][1]:>10} {cm[0][2]:>10}")
    print(f"  {'Actual Draw':13} {cm[1][0]:>10} {cm[1][1]:>10} {cm[1][2]:>10}")
    print(f"  {'Actual Home':13} {cm[2][0]:>10} {cm[2][1]:>10} {cm[2][2]:>10}")

    print(f"\n  TP/TN/FP/FN per class (One-vs-Rest):")
    for i, cls in enumerate(CLASS_NAMES):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - TP - FP - FN
        print(f"    {cls:10} — TP={TP}  TN={TN}  FP={FP}  FN={FN}")

    # STEP 2 — ACCURACY
    print(f"\n  STEP 2 — ACCURACY")
    print(f"    Formula : (TP + TN) / (TP + TN + FP + FN)")
    print(f"    Score   : {acc*100:.1f}%")
    print(f"    Note    : Can be misleading with class imbalance.")

    # STEP 3 — PRECISION
    print(f"\n  STEP 3 — PRECISION")
    print(f"    Formula : TP / (TP + FP)")
    print(f"    Score   : {prec*100:.1f}%")
    print(f"    Meaning : {prec*100:.1f}% of predictions made were correct.")

    # STEP 4 — RECALL
    print(f"\n  STEP 4 — RECALL")
    print(f"    Formula : TP / (TP + FN)")
    print(f"    Score   : {rec*100:.1f}%")
    print(f"    Meaning : Caught {rec*100:.1f}% of all actual outcomes.")

    # STEP 5 — F1-SCORE
    print(f"\n  STEP 5 — F1-SCORE")
    print(f"    Formula : 2 x (Precision x Recall) / (Precision + Recall)")
    print(f"    Score   : {f1*100:.1f}%")
    print(f"    Why F1 > Accuracy: Draws are underrepresented.")
    print(f"    A model ignoring Draws scores high Accuracy but")
    print(f"    F1-Score exposes that weakness by penalising it.")

    # STEP 6 — FULL REPORT
    print(f"\n  STEP 6 — CLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred,
          target_names=CLASS_NAMES, zero_division=0))

    return {"Model": model_name, "Accuracy": round(acc,4),
            "Precision": round(prec,4), "Recall": round(rec,4),
            "F1-Score": round(f1,4), "cm": cm}

rf_res  = evaluate("Random Forest",       y_test, rf_pred)
xgb_res = evaluate("XGBoost",             y_test, xgb_pred)
lr_res  = evaluate("Logistic Regression", y_test, lr_pred)

# ============================================================
# 7. PLOTS
# ============================================================
plt.rcParams.update({
    "figure.facecolor":"#0d1117","axes.facecolor":"#161b22",
    "axes.edgecolor":"#30363d","axes.labelcolor":"#e6edf3",
    "xtick.color":"#8b949e","ytick.color":"#8b949e",
    "text.color":"#e6edf3","grid.color":"#21262d",
    "grid.linestyle":"--","grid.alpha":0.5,"font.family":"monospace",
})
RF_CLR="#38bdf8"; XGB_CLR="#4ade80"; LR_CLR="#f472b6"
results=[rf_res,xgb_res,lr_res]; colors=[RF_CLR,XGB_CLR,LR_CLR]

# Figure 1 — Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Confusion Matrices — All 3 Models",
             fontsize=13, color="#e6edf3", fontweight="bold")
for ax, res in zip(axes, results):
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, linewidths=0.5, linecolor="#0d1117",
                cbar=False, annot_kws={"size":13,"weight":"bold"})
    ax.set_title(f"{res['Model']}\nAccuracy: {res['Accuracy']*100:.1f}%",
                 color="#e6edf3", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted", color="#e6edf3")
    ax.set_ylabel("Actual",    color="#e6edf3")
plt.tight_layout()
plt.savefig("model_fig1_confusion_matrices.png", dpi=150,
            bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("\n✅ Saved: model_fig1_confusion_matrices.png")

# Figure 2 — Metric Comparison
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Model Metric Comparison",
             fontsize=13, color="#e6edf3", fontweight="bold")
for ax, metric in zip(axes, ["Accuracy","Precision","Recall","F1-Score"]):
    values = [rf_res[metric], xgb_res[metric], lr_res[metric]]
    bars   = ax.bar(["RF","XGB","LR"], values, color=colors,
                    edgecolor="#0d1117", width=0.5)
    ax.set_title(metric, color="#e6edf3", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score"); ax.grid(axis="y")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                f"{val:.2f}", ha="center", va="bottom",
                color="#e6edf3", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("model_fig2_metric_comparison.png", dpi=150,
            bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("✅ Saved: model_fig2_metric_comparison.png")

# ============================================================
# 8. PICK BEST MODEL BY F1
# ============================================================
comparison = pd.DataFrame([rf_res, xgb_res, lr_res])[
    ["Model","Accuracy","Precision","Recall","F1-Score"]]
best     = comparison.loc[comparison["F1-Score"].idxmax()]

print("\n" + "=" * 55)
print("         FINAL MODEL COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False))
print(f"\n  🏆 Best Model : {best['Model']}")
print(f"     F1-Score  : {best['F1-Score']}")
print(f"     Accuracy  : {best['Accuracy']}")

# ============================================================
# 9. SAVE EVERYTHING TO DISK FOR APP.PY
# ============================================================
os.makedirs("models", exist_ok=True)

joblib.dump(rf_model,  "models/rf_model.pkl")
joblib.dump(xgb_model, "models/xgb_model.pkl")
joblib.dump(lr_model,  "models/lr_model.pkl")

# Save best model
model_map  = {"Random Forest": rf_model,
              "XGBoost": xgb_model,
              "Logistic Regression": lr_model}
joblib.dump(model_map[best["Model"]], "models/best_model.pkl")
joblib.dump(best["Model"],            "models/best_model_name.pkl")

# Save feature column names — app must use exact same columns
joblib.dump(list(X.columns), "models/feature_cols.pkl")

# Save training data — app uses it for rolling stats
raw_df = pd.read_csv("pl_cleaned.csv")
raw_df.to_csv("models/training_data.csv", index=False)

print(f"\n✅ Saved: models/best_model.pkl  ({best['Model']})")
print(f"✅ Saved: models/feature_cols.pkl")
print(f"✅ Saved: models/training_data.csv")
print("\n" + "=" * 55)
print("✅ MODELLING COMPLETE — RUN app.py NEXT")
print("=" * 55)