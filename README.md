# 🫀 Cardiac Risk Platform

Two-module cardiac risk app built with scikit-learn and Streamlit:

1. **CAD risk screening** estimates how likely a person with given risk-factor answers is to report heart disease or a heart attack (BRFSS 2015 survey).
2. **Heart failure prognosis** ranks mortality risk among patients already diagnosed with heart failure (clinical records, 299 patients).

> **Educational project. Not a medical device, not a diagnostic tool, not clinically validated.**

**Live demo:** TODO (add after deployment) | **Screenshots:** TODO (add 3 images to `reports/figures/`)

## Results

### Module 1: CAD screening (BRFSS 2015)
- 253,680 rows, **23,899 exact duplicates removed** (229,781 left, 10.3% positive). Stratified 80/20 split (183,824 / 45,957).
- Baseline: predicting "healthy" for everyone gets **89.7% accuracy and 0% recall**, so accuracy is not used.
- Model: gradient boosting with class weights, then isotonic calibration. 15 features (risk factors and lifestyle).

| Held-out test set (evaluated once) | Result |
|---|---|
| ROC-AUC | 0.807 |
| PR-AUC (random = 0.103) | 0.303 |
| Recall / precision at 10.4% threshold | 0.80 / 0.22 |
| Brier score (always predicting the base rate = 0.093) | 0.081 (0.186 before calibration) |
| Confusion matrix (TN / FP / FN / TP) | 28,031 / 13,183 / 959 / 3,784 |

**What this means:** the tool catches about 80% of reported cases but flags about 37% of people, and roughly 1 in 4.5 flags is a true case. It works as triage, not diagnosis.

**Design decisions (each tested, not assumed):**
- **Duplicate rows removed before the split.** The first run, with duplicates present, reported a test ROC-AUC about 0.01 higher. Identical rows landing in both train and test had inflated it.
- **Consequence features excluded** (GenHlth, DiffWalk, PhysHlth, Stroke): they mostly detect people who are already ill. Excluding them cost about 0.07 PR-AUC in cross-validation (0.378 → 0.308) and gives an honest risk-factor model.
- **Income and Education excluded on purpose** so the estimate doesn't change with socioeconomic status. This cost about 0.007 PR-AUC (within one standard deviation of the cross-validation noise).
- **Calibration:** class weighting inflated raw scores (Brier 0.186). After isotonic calibration, predicted and observed rates match across 10 risk bins (`reports/figures/cad_calibration.png`).
- **SHAP** (permutation, in percentage points of risk): Age 4.7, Sex 2.8, HighBP 2.8, HighChol 2.6, Smoker 1.8, Diabetes 1.7.

### Module 2: Heart failure prognosis (299 patients, 96 deaths)
- `time` (follow-up days) **excluded as leakage**: median 44.5 days in patients who died vs 172 in survivors, and unavailable for a new patient.
- Repeated stratified 5-fold CV (x10) over 6 configurations (3 feature sets x logistic regression / random forest).

| Feature set | LogReg PR-AUC | Random forest PR-AUC |
|---|---|---|
| 2 (ejection fraction, serum creatinine) | 0.638 ± 0.110 | **0.693 ± 0.070** |
| 4 (+ age, serum sodium) | 0.652 ± 0.100 | 0.667 ± 0.087 |
| 11 (all) | 0.633 ± 0.098 | 0.658 ± 0.088 |

Random PR-AUC = 0.321. Out-of-fold for the best model: **ROC-AUC 0.809 (95% CI 0.756-0.857), PR-AUC 0.674 (CI 0.578-0.763)**; at 80% recall, precision is 0.51.

**Reading it honestly:** the gaps between configurations are smaller than the fold-to-fold spread, so the supported conclusion is that the extra nine features did not help, not that two features are the best. The winner is the best of 6 on the same folds, so it is slightly optimistic, and the threshold was chosen on the same out-of-fold scores.

## Limitations
- Module 1 data is a self-reported 2015 US survey: no lab values, ECG, or family history, and it is cross-sectional, so it shows association, not causation or future risk.
- Module 2 is one hospital's 299 patients (events per variable are low), with wide confidence intervals and no test set.
- No external validation and no testing on Indian data. Not a medical device.
- Everyone in Module 2 already has heart failure, so risk factors for developing the disease (smoking, diabetes) show no effect there.

## Reproduce
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
# download the two datasets into data/raw/ (see "Data"), then:
python prep_data.py
python cad/train_cad.py
python cad/calibrate_cad.py
python cad/shap_cad.py
python hf/train_hf.py
python -m streamlit run app/app.py
```

## Data
- BRFSS 2015 Heart Disease Health Indicators (Kaggle, `heart_disease_health_indicators_BRFSS2015.csv`)
- Heart Failure Clinical Records (UCI Machine Learning Repository)

Raw data is not committed. See `docs/` for data dictionaries and cleaning logs.

## Structure
`prep_data.py` data cleaning | `cad/` and `hf/` training, calibration, SHAP | `app/app.py` Streamlit app | `models/` saved models | `docs/` dictionaries, cleaning logs, results

<img width="303" height="697" alt="Screenshot 2026-12-03 204753" src="https://github.com/user-attachments/assets/51b7db57-7503-48b3-a5b2-97a1f43dcf6e" />
<img width="321" height="695" alt="Screenshot 2026-12-03 204616" src="https://github.com/user-attachments/assets/9d920006-3c84-4b86-a2ed-3629375395ec" />
<img width="670" height="772" alt="Screenshot 2026-12-03 204847" src="https://github.com/user-attachments/assets/582e8aa3-e8d1-4386-aad9-b51707793271" />
<img width="680" height="588" alt="Screenshot 2026-12-03 204904" src="https://github.com/user-attachments/assets/b9b53242-94ef-4f8b-bf48-f76485a65635" />





Author: Priyanshu Sharma
