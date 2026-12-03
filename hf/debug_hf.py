# hf/debug_hf.py
import json, joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = joblib.load(ROOT / "models" / "hf_model.joblib")
meta = json.load(open(ROOT / "models" / "hf_meta.json"))
print(meta)

base = {"age": 60, "anaemia": 0, "creatinine_phosphokinase": 250, "diabetes": 0, "ejection_fraction": 38,
        "high_blood_pressure": 0, "platelets": 262000.0, "serum_creatinine": 1.1,
        "serum_sodium": 137, "sex": 1, "smoking": 0}

for ef, cr in [(20, 2.5), (30, 1.1), (38, 1.1), (55, 0.9), (65, 0.7)]:
    p = dict(base, ejection_fraction=ef, serum_creatinine=cr)
    s = m.predict_proba(pd.DataFrame([p])[meta["features"]])[0, 1]
    print(f"EF {ef:3d}  creatinine {cr:.1f}  ->  score {s:.2f}")