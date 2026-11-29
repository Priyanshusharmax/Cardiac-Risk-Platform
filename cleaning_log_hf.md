# Cleaning log: Heart Failure Clinical Records

## 1. Integrity
299 rows x 13 columns. 0 missing values, 0 duplicate rows. No rows dropped.

## 2. Target
DEATH_EVENT: 203 survived (67.9%), 96 died (32.1%). Imbalance about 2.1:1.

## 3. Outliers (all kept)
Extreme values are plausible severe clinical cases in a diagnosed heart failure cohort, and n=299 cannot afford to lose them.
- CPK > 2000: 18 rows (6.0%)
- serum_creatinine > 3: 14 rows (4.7%)
- serum_sodium < 125: 4 rows (1.3%)
- ejection_fraction > 65: 2 rows (0.7%)
- platelets < 100k: 8 rows; > 600k: 3 rows
TODO (Phase 2): test log transform on CPK and creatinine inside the Pipeline for Logistic Regression.

## 4. Leakage
`time` (follow-up days) excluded from the classifier. Median follow-up 44.5 days in deaths vs 172 days in survivors, so it encodes the outcome, and it is unavailable for a new patient. Used only for survival analysis.
Classifier feature list: 11 features (all columns except time and DEATH_EVENT).

## 5. Sample size note
96 events / 11 features is about 8.7 events per variable. Plan: regularized models, repeated stratified CV, bootstrap CIs, feature-set ablation (2 / 4 / 11 features).
