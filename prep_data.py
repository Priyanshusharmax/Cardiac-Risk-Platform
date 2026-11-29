import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)

# Extra places to look if the CSVs are not inside the project (edit or leave as is)
EXTRA_DIRS = [Path(r"C:\Users\priya\OneDrive\Desktop\Cardiac Risk Platform")]

def find(name):
    """Pass ONLY the file name, e.g. 'file.csv', never a full path."""
    hits = []
    for base in [ROOT] + [d for d in EXTRA_DIRS if d.exists()]:
        for dirpath, dirnames, files in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in (".venv", ".git", "processed")]
            if name in files:
                hits.append(Path(dirpath) / name)
    assert hits, f"{name} not found under {ROOT} or EXTRA_DIRS"
    hits.sort(key=lambda p: ("raw" not in p.parts, len(p.parts)))   # prefer data/raw
    print("using", hits[0])
    return hits[0]

# BRFSS: raw -> drop exact duplicates -> save
brfss = pd.read_csv(find("heart_disease_health_indicators_BRFSS2015.csv"))
assert brfss.shape == (253680, 22), brfss.shape
brfss = brfss.drop_duplicates().reset_index(drop=True)
brfss["HeartDiseaseorAttack"] = brfss["HeartDiseaseorAttack"].astype(int)
assert brfss.shape == (229781, 22), brfss.shape
brfss.to_csv(OUT / "brfss_dedup.csv", index=False)

# Heart failure: no cleaning needed, just a processed copy
hf = pd.read_csv(find("heart_failure_clinical_records_dataset.csv"))
assert hf.shape == (299, 13), hf.shape
hf.to_csv(OUT / "hf_clean.csv", index=False)

# Re-read from disk to prove what is actually saved
b = pd.read_csv(OUT / "brfss_dedup.csv")
h = pd.read_csv(OUT / "hf_clean.csv")
print("saved BRFSS:", b.shape, "dups:", b.duplicated().sum(), "rate:", round(b["HeartDiseaseorAttack"].mean(), 4))
print("saved HF:", h.shape)
print("saved to", OUT)