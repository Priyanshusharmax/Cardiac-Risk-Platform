import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
TARGET = "HeartDiseaseorAttack"
df = pd.read_csv(ROOT / "data" / "processed" / "brfss_dedup.csv")
assert df.shape == (229781, 22), df.shape
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

B_DROP = ["GenHlth", "DiffWalk", "PhysHlth", "Stroke"]
configs = {
    "B  current (17 features)": B_DROP,
    "C1 drop Income": B_DROP + ["Income"],
    "C2 drop Income + Education": B_DROP + ["Income", "Education"],
    "D  C2 + Fruits, Veggies, AnyHealthcare, NoDocbcCost": B_DROP + ["Income", "Education", "Fruits", "Veggies", "AnyHealthcare", "NoDocbcCost"],
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)   # train set only; the test set stays untouched
for name, drop in configs.items():
    cols = [c for c in X_train.columns if c not in drop]
    r = cross_validate(HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
                       X_train[cols], y_train, cv=cv, n_jobs=-1, scoring=["roc_auc", "average_precision"])
    print(f"{name:55s} n={len(cols):2d} ROC-AUC {r['test_roc_auc'].mean():.3f}±{r['test_roc_auc'].std():.3f}"
          f" | PR-AUC {r['test_average_precision'].mean():.3f}±{r['test_average_precision'].std():.3f}")