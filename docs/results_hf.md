(Feature set)	(LogReg PR-AUC)	(RandForest PR-AUC)	(RandForest ROC-AUC)
2 (EF, creatinine) |	0.638 ± 0.110 |	0.693 ± 0.070 |  0.808
4 (+age, sodium)   |	0.652 ± 0.100 |	0.667 ± 0.087 |	0.800
11 (all)	       |0.633 ± 0.098     |	0.658 ± 0.088 |	0.786




How to read it :
>>Don't claim "the 2-feature model is the best." The gaps between configurations (0.693, 0.667, 0.658) are smaller than the ± 0.07-0.09 fold-to-fold spread. What the data supports is: adding the other 9 features did not help. That is the finding from your EDA, now confirmed by CV.
>>The winner is slightly optimistic. We picked the best of 6 configurations on the same CV folds. Say so in the README.
>>The threshold was chosen and scored on the same out-of-fold predictions, so "recall 0.80" is partly by construction, and precision 0.507 is a little rosy. With 299 patients there's no room for a separate test set, so state that limitation openly.
>>RandForest beat LogReg on 2 features (0.693 vs 0.638). That fits the EDA, where EF had a threshold effect at about 30% that a straight line can't capture. It's a good interview point.
>>Practical meaning: to catch 80% of deaths, the tool flags 51% of patients (152 of 299), and about half of them are real. This is prognosis in already-diagnosed patients, not screening.
>>Scope limit: one hospital's 299 patients, no external validation. It cannot be claimed to generalize.