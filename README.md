# Credit Card Fraud Detection (LearnSkillsWithMe)

Beginner-friendly project: detect fraudulent credit card transactions with a Random Forest and evaluate it with
metrics that make sense for imbalanced data.

## 1. Get the dataset
Download **creditcard.csv** from the public ULB dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
(284,807 transactions, 492 frauds = 0.173%). Put it in this folder.

## 2. Install
```bash
pip install -r requirements.txt
```

## 3. Run
```bash
python credit_card_fraud_detection.py --save-results results.json
```
or open `credit_card_fraud_detection.ipynb` in Jupyter and run all cells. A helpful message appears if the CSV is missing.

## What the project does
Load data -> explore -> stratified split **before** any preprocessing (no data leakage) -> scale `Time`/`Amount`
(fitted on training data only) -> handle imbalance with `class_weight="balanced_subsample"` -> train a 60-tree
Random Forest -> pick the decision threshold on a validation slice of the training data -> evaluate once on the
untouched test set -> sample predictions.

## Results shown in the video (seed 42, 56,962 test transactions, 98 of them fraud)
| Metric | Value |
|---|---|
| Confusion matrix | 56,848 legit approved, 16 false alarms, 17 missed frauds, 81 frauds caught |
| Precision | 83.5% |
| Recall | 82.7% |
| F1-score | 83.1% |
| "Always legit" baseline | 99.83% accuracy, 0% of fraud caught |

`run_output.txt` is the real console output and `results.json` holds the exact metrics.
Exact numbers can vary slightly with a different scikit-learn version. They describe this dataset and split only and are
**not** a guarantee of real-world fraud detection performance.
