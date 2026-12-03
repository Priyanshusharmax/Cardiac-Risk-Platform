import json, joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, recall_score, precision_score, roc_auc_score,
                             average_precision_score, confusion_matrix, precision_recall_curve, brier_score_loss)

TARGET = "HeartDiseaseorAttack"
path = Path("C:\\Cardiac Risk Platform\\data\\processed\\brfss_dedup.csv")
print("loading", path.resolve())
df = pd.read_csv(path)
assert df.shape == (229781, 22), f"wrong file: {df.shape}"
assert df.duplicated().sum() == 0, "duplicates present"
X, y = df.drop(columns=TARGET), df[TARGET]

# 1. Split FIRST. Stratify keeps the ~10.3% disease rate equal in both parts. Test set stays locked until step 5.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(X_train.shape, X_test.shape, round(y_train.mean(), 4), round(y_test.mean(), 4))

# 2. Baseline: predict "healthy" for everyone
d = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)
print("DUMMY acc", round(accuracy_score(y_test, d), 4), "recall", recall_score(y_test, d))

# 3. Models. Scaler lives INSIDE the pipeline so each CV fold fits it on its own training part only (no leakage).
NUM = ["BMI", "MentHlth", "PhysHlth"]
def lr_model(cols):
    pre = ColumnTransformer([("sc", StandardScaler(), [c for c in NUM if c in cols])], remainder="passthrough")
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
def hgb_model():
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42)  # class_weight: errors on sick patients cost ~8.7x more

cv = StratifiedKFold(5, shuffle=True, random_state=42)
def cv_report(name, model, Xtr):
    r = cross_validate(model, Xtr, y_train, cv=cv, n_jobs=-1,
                       scoring=["roc_auc", "average_precision", "recall"])
    print(f"{name:28s} ROC-AUC {r['test_roc_auc'].mean():.3f}±{r['test_roc_auc'].std():.3f} | "
          f"PR-AUC {r['test_average_precision'].mean():.3f}±{r['test_average_precision'].std():.3f} | "
          f"recall@0.5 {r['test_recall'].mean():.3f}")

print("random PR-AUC would be about", round(y_train.mean(), 3))
cv_report("A: LogReg, all 21 features", lr_model(X_train.columns), X_train)
cv_report("A: HistGB,  all 21 features", hgb_model(), X_train)

# 4. Ablation: drop 'consequence' features (already-ill signals) -> honest risk-screening model
DROP = ["GenHlth", "DiffWalk", "PhysHlth", "Stroke"]
Xtr_B = X_train.drop(columns=DROP)
cv_report("B: LogReg, no consequence", lr_model(Xtr_B.columns), Xtr_B)
cv_report("B: HistGB,  no consequence", hgb_model(), Xtr_B)

# 5. Pick the final model's threshold on CV predictions (train only), then evaluate on test ONCE.
FINAL = "B"   # <- change to "A" only if you can justify it after reading the results above
FINAL_DROP = DROP + ["Income", "Education"]   # decided via ablate_features.py: costs ~0.007 PR-AUC, within 1 std
cols = list(X_train.columns) if FINAL == "A" else [c for c in X_train.columns if c not in FINAL_DROP]
print("final features (%d):" % len(cols), cols)
oof = cross_val_predict(hgb_model(), X_train[cols], y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
idx = max(i for i in range(len(thr)) if rec[i] >= 0.80)   # highest threshold that still catches >=80% of sick patients
T = float(thr[idx])
print("chosen threshold", round(T, 3), "| CV precision at that point", round(prec[idx], 3))

model = hgb_model().fit(X_train[cols], y_train)
p = model.predict_proba(X_test[cols])[:, 1]
pred = (p >= T).astype(int)
print("TEST ROC-AUC", round(roc_auc_score(y_test, p), 3), "PR-AUC", round(average_precision_score(y_test, p), 3),
      "Brier", round(brier_score_loss(y_test, p), 3))
print("TEST recall", round(recall_score(y_test, pred), 3), "precision", round(precision_score(y_test, pred), 3))
print(confusion_matrix(y_test, pred))   # [[TN FP],[FN TP]]

# 6. Save pipeline + threshold + feature list for the app
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/cad_model.joblib")
json.dump({"threshold": T, "features": cols}, open("models/cad_meta.json", "w"))