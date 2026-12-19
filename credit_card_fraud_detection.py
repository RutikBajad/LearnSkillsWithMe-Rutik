"""
Credit Card Fraud Detection  |  LearnSkillsWithMe
=====================================================
A beginner-friendly, reproducible machine-learning project.

DATASET
    Credit Card Fraud Detection (ULB Machine Learning Group, public dataset)
    Download : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    Expected file: creditcard.csv (place it next to this script)
    284,807 transactions made by European cardholders over two days,
    of which 492 are fraud.  Features V1..V28 are anonymised PCA components.

INSTALL
    pip install -r requirements.txt

RUN
    python credit_card_fraud_detection.py
    python credit_card_fraud_detection.py --data path/to/creditcard.csv --save-results results.json

WHAT YOU WILL LEARN
    1 Load data            5 Class imbalance
    2 Explore the data     6 Train a Random Forest
    3 Preprocess           7 Choose the decision threshold (validation data only)
    4 Stratified split     8 Evaluate ONCE on the untouched test set
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42                        # fixed seed -> reproducible results
DEFAULT_FILE = "creditcard.csv"  # expected dataset filename
DATASET_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"


def banner(text):
    print("\n" + "=" * 64 + f"\n{text}\n" + "=" * 64)


# ---------------------------------------------------------------- 1. LOAD
def load_data(path):
    if not os.path.exists(path):
        sys.exit(
            f"\n[!] Could not find '{path}'.\n"
            f"    1) Download the dataset from: {DATASET_URL}\n"
            f"    2) Unzip it and put 'creditcard.csv' next to this script\n"
            f"       (or pass its location with  --data path/to/creditcard.csv)\n"
        )
    df = pd.read_csv(path)
    needed = {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
    missing = needed - set(df.columns)
    if missing:
        sys.exit(f"[!] This does not look like the credit card dataset. Missing columns: {sorted(missing)}")
    return df


# ---------------------------------------------------------------- 2. EDA
def explore(df):
    banner("2. EXPLORATORY DATA ANALYSIS")
    n, frauds = len(df), int(df["Class"].sum())
    print(f"Transactions      : {n:,}")
    print(f"Fraud transactions: {frauds:,}  ({frauds / n * 100:.3f}%)")
    print(f"Missing values    : {int(df.isna().sum().sum())}")
    print(f"Average amount    : legit ${df.loc[df.Class == 0, 'Amount'].mean():.2f} | "
          f"fraud ${df.loc[df.Class == 1, 'Amount'].mean():.2f}")
    return n, frauds


# ---------------------------------------------------------------- MAIN
def main():
    ap = argparse.ArgumentParser(description="Credit card fraud detection with a Random Forest")
    ap.add_argument("--data", default=DEFAULT_FILE, help="path to creditcard.csv")
    ap.add_argument("--save-results", default=None, help="optional path to save metrics as JSON")
    args = ap.parse_args()
    t0 = time.time()

    banner("1. LOAD DATA")
    df = load_data(args.data)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    n, frauds = explore(df)

    # ------------------------------------------------------------ 3/4. SPLIT FIRST (avoids data leakage)
    banner("3-4. STRATIFIED TRAIN / TEST SPLIT")
    X = df.drop(columns="Class")
    y = df["Class"]
    # stratify=y keeps the same fraud ratio in every split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    # a validation slice (taken ONLY from the training data) is used to pick the threshold
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED)
    for name, part in (("train", y_fit), ("validation", y_val), ("test", y_test)):
        print(f"{name:<10}: {len(part):>7,} rows | {int(part.sum()):>3} frauds ({part.mean() * 100:.3f}%)")

    # ------------------------------------------------------------ 3. PREPROCESS (fit on training data only)
    scaler = StandardScaler().fit(X_fit[["Time", "Amount"]])
    def prep(part):
        part = part.copy()
        part[["Time", "Amount"]] = scaler.transform(part[["Time", "Amount"]])
        return part
    X_fit, X_val, X_test_p = prep(X_fit), prep(X_val), prep(X_test)

    # ------------------------------------------------------------ baseline: a "lazy" model
    banner("BASELINE: A MODEL THAT ALWAYS SAYS 'LEGIT'")
    lazy_pred = np.zeros(len(y_test), dtype=int)
    lazy_acc = accuracy_score(y_test, lazy_pred)
    lazy_recall = recall_score(y_test, lazy_pred, zero_division=0)
    print(f"Accuracy: {lazy_acc * 100:.2f}%   |   Fraud caught (recall): {lazy_recall * 100:.0f}%")
    print("-> impressive accuracy, but it misses EVERY fraud. Accuracy is the wrong metric here.")

    # ------------------------------------------------------------ 5/6. CLASS IMBALANCE + TRAINING
    banner("5-6. TRAIN A RANDOM FOREST (class_weight handles the imbalance)")
    model = RandomForestClassifier(
        n_estimators=60, max_depth=14, min_samples_leaf=2,
        class_weight="balanced_subsample",   # fraud errors count much more than legit errors
        random_state=SEED, n_jobs=-1)
    model.fit(X_fit, y_fit)
    print("Model trained: 60 trees")

    # ------------------------------------------------------------ 7. THRESHOLD (validation data only)
    banner("7. CHOOSE THE DECISION THRESHOLD ON VALIDATION DATA")
    val_proba = model.predict_proba(X_val)[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    val_f1 = [f1_score(y_val, val_proba >= t, zero_division=0) for t in grid]
    threshold = float(grid[int(np.argmax(val_f1))])
    print(f"Best validation F1 = {max(val_f1):.3f} at threshold {threshold:.2f}")

    # ------------------------------------------------------------ 8. FINAL EVALUATION (test set, used once)
    banner("8. FINAL EVALUATION ON UNSEEN TEST DATA")
    proba = model.predict_proba(X_test_p)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    res = {
        "dataset_rows": int(n), "dataset_frauds": int(frauds), "fraud_pct": float(frauds / n * 100),
        "test_rows": int(len(y_test)), "test_frauds": int(y_test.sum()),
        "threshold": threshold, "lazy_accuracy": float(lazy_acc), "lazy_recall": float(lazy_recall),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(f"              pred legit   pred fraud")
    print(f"actual legit  {tn:>10,}   {fp:>10,}")
    print(f"actual fraud  {fn:>10,}   {tp:>10,}")
    print(f"\nAccuracy : {res['accuracy'] * 100:.2f}%   (misleading on its own!)")
    print(f"Precision: {res['precision'] * 100:.1f}%   (of the alerts, how many were real fraud)")
    print(f"Recall   : {res['recall'] * 100:.1f}%   (of all frauds, how many we caught)")
    print(f"F1-score : {res['f1'] * 100:.1f}%   (balance of precision and recall)")
    print(f"PR-AUC   : {res['pr_auc']:.3f}   ROC-AUC: {res['roc_auc']:.3f}")

    # ------------------------------------------------------------ sample transaction predictions
    banner("SAMPLE TRANSACTION PREDICTIONS")
    rng = np.random.default_rng(7)
    test = X_test.copy()
    test["proba"], test["actual"], test["pred"] = proba, y_test.values, pred
    legit_ok = test[(test.actual == 0) & (test.pred == 0)]
    fraud_ok = test[(test.actual == 1) & (test.pred == 1)]
    samples = []
    for kind, pool in (("legit", legit_ok), ("fraud", fraud_ok)):
        row = pool.iloc[int(rng.integers(len(pool)))]
        verdict = "FRAUD DETECTED" if row.pred == 1 else "APPROVED"
        print(f"{kind:<5} | amount ${row.Amount:>8,.2f} | fraud probability {row.proba * 100:5.1f}% | {verdict}")
        samples.append({"kind": kind, "amount": float(row.Amount), "proba": float(row.proba),
                        "verdict": verdict, "row_index": int(row.name)})
    res["samples"] = samples

    print(f"\nDone in {time.time() - t0:.0f}s.  Note: results describe THIS dataset and split; "
          f"they are not a guarantee of real-world fraud detection performance.")
    if args.save_results:
        with open(args.save_results, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"Metrics saved to {args.save_results}")


if __name__ == "__main__":
    main()
