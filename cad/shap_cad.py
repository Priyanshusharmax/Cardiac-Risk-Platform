import json, joblib
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TARGET = "HeartDiseaseorAttack"
df = pd.read_csv(ROOT / "data" / "processed" / "brfss_dedup.csv")
assert df.shape == (229781, 22), df.shape
cols = json.load(open(ROOT / "models" / "cad_meta_calibrated.json"))["features"]
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)  # same split
cal = joblib.load(ROOT / "models" / "cad_model_calibrated.joblib")

bg = X_train[cols].sample(100, random_state=42)          # reference population
bg.to_csv(ROOT / "models" / "cad_background.csv", index=False)   # the app reuses this
sample = X_test[cols].sample(500, random_state=42)

def f(d):
    return cal.predict_proba(pd.DataFrame(d, columns=cols))[:, 1]

explainer = shap.Explainer(f, bg, algorithm="permutation")
sv = explainer(sample, max_evals=2 * len(cols) + 1 + 100)

mean_abs = pd.Series(abs(sv.values).mean(axis=0), index=cols).sort_values(ascending=False)
print("mean |SHAP| (average change in predicted risk, in probability points):")
print((mean_abs * 100).round(2).to_string())

(ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
plt.figure()
shap.summary_plot(sv.values, sample, show=False)
plt.tight_layout()
plt.savefig(ROOT / "reports" / "figures" / "cad_shap_summary.png", dpi=150)
print("saved reports/figures/cad_shap_summary.png")