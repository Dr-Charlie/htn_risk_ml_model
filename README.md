# Hypertension risk prediction: model comparison (Nepal WHO STEPS 2019)

R script that compares machine-learning classifiers for hypertension using the
Nepal WHO STEPS survey 2019 data.

## What the script does (`htn_risk_model_comparison.R`)

- **Outcome:** hypertension defined from the mean of three measured readings
  (systolic ≥ 140 or diastolic ≥ 90 mm Hg). Medication use is not part of the
  outcome definition.
- **Split:** 80/20 stratified train/test split (`set.seed(42)`), 5-fold
  cross-validation on the training set.
- **Models:** logistic regression (`glm`), random forest, XGBoost, SVM (radial),
  GBM, naive Bayes and a decision tree (`caret`), plus SMOTE-balanced versions of
  the best models.
- **Metrics:** test-set AUC (pROC) and the other `caret` two-class metrics,
  written to `model_comparison_results.csv` when the script is run.

## Status

- The raw survey file (`npl2019.csv`) is not included. WHO STEPS microdata are
  requested from the WHO NCD Microdata Repository.
- The results file is not yet committed, so this repository does not report
  model performance on its own.
- The web app in [`htn_risk_webapp`](https://github.com/Dr-Charlie/htn_risk_webapp)
  uses a separate logistic-regression model saved in Python. Its training code
  is not in either repository yet.

## Author

Sandip Pandey, MBBS ([ORCID 0009-0003-4335-0705](https://orcid.org/0009-0003-4335-0705)).
