import json, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "processed" / "hf_clean.csv"
print("loading", path)
df = pd.read_csv(path)
assert df.shape == (299, 13), df.shape

y = df["DEATH_EVENT"]
X_all = df.drop(columns=["DEATH_EVENT", "time"])          # 'time' = leakage, never a classifier feature
assert X_all.shape[1] == 11 and "time" not in X_all.columns
print("deaths:", int(y.sum()), "of", len(y), "| random PR-AUC would be about", round(y.mean(), 3))

SETS = {
    "2 feat (EF, creatinine)": ["ejection_fraction", "serum_creatinine"],
    "4 feat (+age, sodium)": ["ejection_fraction", "serum_creatinine", "age", "serum_sodium"],
    "11 feat (all)": list(X_all.columns),
}
SKEWED = ["creatinine_phosphokinase", "serum_creatinine"]   # heavy right skew -> log1p, then scale
CONT = ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets", "serum_creatinine", "serum_sodium"]

def lr_model(cols):
    log_cols = [c for c in SKEWED if c in cols]
    other = [c for c in CONT if c in cols and c not in SKEWED]
    parts = []
    if log_cols:
        parts.append(("log", Pipeline([("f", FunctionTransformer(np.log1p)), ("s", StandardScaler())]), log_cols))
    if other:
        parts.append(("sc", StandardScaler(), other))
    pre = ColumnTransformer(parts, remainder="passthrough")
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])

def rf_model(cols=None):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                  random_state=42, n_jobs=1)

# Repeated stratified CV: 5 folds x 10 repeats = 50 trainings per model (a single split of 299 rows is too noisy)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
results = {}
for set_name, cols in SETS.items():
    for model_name, make in [("LogReg", lr_model), ("RandForest", rf_model)]:
        r = cross_validate(make(cols), X_all[cols], y, cv=cv, n_jobs=-1, scoring=["roc_auc", "average_precision"])
        key = (set_name, model_name)
        results[key] = (r["test_average_precision"].mean(), r["test_roc_auc"].mean())
        print(f"{set_name:26s} {model_name:11s} ROC-AUC {r['test_roc_auc'].mean():.3f}±{r['test_roc_auc'].std():.3f}"
              f" | PR-AUC {r['test_average_precision'].mean():.3f}±{r['test_average_precision'].std():.3f}")

# Pick the best configuration by mean PR-AUC
best = max(results, key=lambda k: results[k][0])
print("BEST:", best, "PR-AUC %.3f ROC-AUC %.3f" % results[best])
set_name, model_name = best
cols = SETS[set_name]
make = lr_model if model_name == "LogReg" else rf_model

# Out-of-fold predictions (every patient scored by a model that never saw them) + bootstrap CI
oof = cross_val_predict(make(cols), X_all[cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        method="predict_proba")[:, 1]
rng = np.random.default_rng(42)
roc_s, pr_s = [], []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if y.iloc[i].nunique() < 2:
        continue
    roc_s.append(roc_auc_score(y.iloc[i], oof[i]))
    pr_s.append(average_precision_score(y.iloc[i], oof[i]))
print("OOF ROC-AUC %.3f, 95%% CI [%.3f, %.3f]" % (roc_auc_score(y, oof), *np.percentile(roc_s, [2.5, 97.5])))
print("OOF PR-AUC  %.3f, 95%% CI [%.3f, %.3f]" % (average_precision_score(y, oof), *np.percentile(pr_s, [2.5, 97.5])))

# Threshold for ~80% recall on out-of-fold scores
prec, rec, thr = precision_recall_curve(y, oof)
idx = max(i for i in range(len(thr)) if rec[i] >= 0.80)
T = float(thr[idx])
pred = (oof >= T).astype(int)
print("threshold", round(T, 3), "| recall", round(rec[idx], 3), "| precision", round(prec[idx], 3))
print(confusion_matrix(y, pred))   # [[TN FP],[FN TP]]

# Fit the final model on all 299 patients and save
final = make(cols).fit(X_all[cols], y)
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(final, ROOT / "models" / "hf_model.joblib")
json.dump({"threshold": T, "features": cols, "config": list(best)}, open(ROOT / "models" / "hf_meta.json", "w"))
print("saved models/hf_model.joblib")