import json, joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "cad_model.joblib")
meta = json.load(open(ROOT / "models" / "cad_meta.json"))

patient = {
    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 33, "Smoker": 1,
    "Diabetes": 2, "PhysActivity": 0, "Fruits": 0, "Veggies": 0,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
    "MentHlth": 0, "Sex": 1, "Age": 11, "Education": 3, "Income": 3,
}
row = pd.DataFrame([patient])[meta["features"]]   # same columns, same order as training
score = model.predict_proba(row)[0, 1]
print("score:", round(score, 3), "| flagged:", score >= meta["threshold"])