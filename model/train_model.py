"""
Train Random Forest classifier on URL phishing dataset.
Outputs:
  - model/rf_model.joblib       — trained RandomForest
  - model/feature_names.joblib  — ordered feature list
  - model/model_metadata.json   — accuracy, classification report, feature importances
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, accuracy_score, f1_score)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── Resolve paths relative to this script (works on Windows & Linux) ─────────
script_dir = os.path.dirname(os.path.abspath(__file__))

# ── Load dataset ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  SENTINEL — Random Forest Training Pipeline")
print("=" * 60)

df = pd.read_csv(os.path.join(script_dir, "url_dataset.csv"))
print(f"\n✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")
print(f"  Legit: {(df.label==0).sum()} | Phishing: {(df.label==1).sum()}")

# ── Feature columns ──────────────────────────────────────────────────────────
DROP_COLS = ["label", "url"]
FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]

X = df[FEATURE_COLS].fillna(0).values
y = df["label"].values

print(f"\n✓ Features: {len(FEATURE_COLS)}")
print(f"  {FEATURE_COLS}")

# ── Train/test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✓ Train: {len(X_train)} | Test: {len(X_test)}")

# ── Train Random Forest ──────────────────────────────────────────────────────
print("\n⚙ Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
print("✓ Training complete")

# ── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]

acc   = accuracy_score(y_test, y_pred)
f1    = f1_score(y_test, y_pred)
auc   = roc_auc_score(y_test, y_prob)
cm    = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Legit","Phishing"], output_dict=True)

print(f"\n{'='*60}")
print(f"  MODEL PERFORMANCE")
print(f"{'='*60}")
print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1 Score : {f1*100:.2f}%")
print(f"  ROC-AUC  : {auc*100:.2f}%")
print(f"\n  Confusion Matrix:")
print(f"  TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
print(f"  FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Phishing'])}")

# ── Cross-validation ─────────────────────────────────────────────────────────
print("⚙ Running 5-fold cross-validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf, X, y, cv=cv, scoring="f1", n_jobs=-1)
print(f"  CV F1 scores: {[round(s,4) for s in cv_scores]}")
print(f"  Mean F1: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ── Feature importances ──────────────────────────────────────────────────────
importances = rf.feature_importances_
feat_imp = sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True)
print(f"\n  Top 15 Feature Importances:")
for fname, fimp in feat_imp[:15]:
    bar = "█" * int(fimp * 400)
    print(f"  {fname:30s} {fimp:.4f}  {bar}")

# ── Save model ───────────────────────────────────────────────────────────────
joblib.dump(rf, os.path.join(script_dir, "rf_model.joblib"), compress=3)
joblib.dump(FEATURE_COLS, os.path.join(script_dir, "feature_names.joblib"))

metadata = {
    "model_type": "RandomForestClassifier",
    "n_estimators": 200,
    "n_features": len(FEATURE_COLS),
    "feature_names": FEATURE_COLS,
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "accuracy": round(acc, 6),
    "f1_score": round(f1, 6),
    "roc_auc": round(auc, 6),
    "cv_f1_mean": round(float(cv_scores.mean()), 6),
    "cv_f1_std": round(float(cv_scores.std()), 6),
    "confusion_matrix": cm.tolist(),
    "classification_report": report,
    "feature_importances": {k: round(float(v), 6) for k, v in feat_imp},
    "top_features": [k for k, _ in feat_imp[:10]],
}

with open(os.path.join(script_dir, "model_metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✓ Model saved  → model/rf_model.joblib")
print(f"✓ Features     → model/feature_names.joblib")
print(f"✓ Metadata     → model/model_metadata.json")
print(f"\n{'='*60}")
print(f"  Training pipeline complete!")
print(f"{'='*60}")