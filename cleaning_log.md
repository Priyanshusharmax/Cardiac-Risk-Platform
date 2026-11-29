# Cleaning log: BRFSS

## 1. Duplicates
Dropped 23,899 exact duplicate rows (9.4%). Reason: identical rows straddling train/test would inflate test scores. 99% of duplicates were healthy respondents (disease rate 0.94% vs 9.4% overall), consistent with coincidental matches among low-risk binary survey answers.
After dedup: 229,781 rows, disease rate 10.32%, imbalance 8.7:1.
TODO (Phase 2): ablation with vs without duplicates.

## 2. BMI outliers
Range 12-98. 68 rows < 15, 805 rows > 60. Kept as-is in the processed file.
TODO (Phase 2): test clipping to fixed bounds inside the Pipeline.

## 3. Dtypes
Target cast to int. All other columns left as float64 for now.
