import json, joblib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (brier_score_loss, roc_auc_score, average_precision_score,
                             recall_score, precision_score, confusion_matrix, precision_recall_curve)

ROOT = Path(__file__).resolve().parents[1]
TARGET = "HeartDiseaseorAttack"
df = pd.read_csv(ROOT / "data" / "processed" / "brfss_dedup.csv")
assert df.shape == (229781, 22), df.shape
cols = json.load(open(ROOT / "models" / "cad_meta.json"))["features"]
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)  # same split as before
print(X_train.shape, X_test.shape)

def base():
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42)

# Before: the saved model. After: isotonic calibration, fitted on train only (internal 5-fold)
raw = joblib.load(ROOT / "models" / "cad_model.joblib")
p_raw = raw.predict_proba(X_test[cols])[:, 1]
cal = CalibratedClassifierCV(base(), method="isotonic", cv=5).fit(X_train[cols], y_train)
p_cal = cal.predict_proba(X_test[cols])[:, 1]

const = np.full(len(y_test), y_train.mean())
print("Brier  constant-guess %.3f | raw %.3f | calibrated %.3f" % (
    brier_score_loss(y_test, const), brier_score_loss(y_test, p_raw), brier_score_loss(y_test, p_cal)))
print("ROC-AUC raw %.3f cal %.3f | PR-AUC raw %.3f cal %.3f" % (
    roc_auc_score(y_test, p_raw), roc_auc_score(y_test, p_cal),
    average_precision_score(y_test, p_raw), average_precision_score(y_test, p_cal)))

# Calibration table: predicted vs observed in 10 equal-size groups (calibrated model)
obs, pred = calibration_curve(y_test, p_cal, n_bins=10, strategy="quantile")
print("predicted -> observed:", [(round(a, 3), round(b, 3)) for a, b in zip(pred, obs)])

# New threshold on calibrated scores, chosen from train-only out-of-fold predictions (recall >= 0.80)
oof = cross_val_predict(CalibratedClassifierCV(base(), method="isotonic", cv=5), X_train[cols], y_train,
                        cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba", n_jobs=-1)[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
T = float(thr[max(i for i in range(len(thr)) if rec[i] >= 0.80)])
flag = (p_cal >= T).astype(int)
print("calibrated threshold %.3f (= %.1f%% estimated risk)" % (T, 100 * T))
print("TEST recall %.3f precision %.3f" % (recall_score(y_test, flag), precision_score(y_test, flag)))
print(confusion_matrix(y_test, flag))

# Plot and save
(ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
o2, p2 = calibration_curve(y_test, p_raw, n_bins=10, strategy="quantile")
plt.figure(figsize=(5, 5))
plt.plot([0, 1], [0, 1], "k--", label="perfect")
plt.plot(p2, o2, "o-", label="raw (class-weighted)")
plt.plot(pred, obs, "o-", label="calibrated")
plt.xlabel("predicted risk"); plt.ylabel("observed rate"); plt.legend(); plt.tight_layout()
plt.savefig(ROOT / "reports" / "figures" / "cad_calibration.png", dpi=150)

joblib.dump(cal, ROOT / "models" / "cad_model_calibrated.joblib")
json.dump({"threshold": T, "features": cols}, open(ROOT / "models" / "cad_meta_calibrated.json", "w"))
print("saved calibrated model")