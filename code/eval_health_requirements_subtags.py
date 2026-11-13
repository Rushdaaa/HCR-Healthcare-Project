# code/eval_health_requirements_subtags.py
"""
Evaluation script for HCR multi-label subtagging on the healthcare datasets.

- Trains a RandomForest MultiOutput model on health_requirements_train.csv
- Evaluates it on the held-out cchit_test.csv
- Computes Sentence-BERT embeddings for both sets
- Converts probabilities to binary predictions using a threshold
- Reports per-tag Precision/Recall/F1 and macro averages

Default threshold = TAU_TAG from config.py (matches runtime surfacing),
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multioutput import MultiOutputClassifier

from config import TAU_TAG  # runtime surfacing threshold

ROOT = Path(__file__).resolve().parents[1]  # project root
TRAIN_CSV = ROOT / "datasets" / "healthcare" / "health_requirements_train.csv"
TEST_CSV = ROOT / "datasets" / "healthcare" / "cchit_test.csv"
# Separate file so the runtime model (models/hcr_model.pkl) is not overwritten
MODEL_PATH = ROOT / "models" / "health_requirements_model.pkl"

TEXT_COL = "content"
SUBTAGS = ["AC", "US", "FA", "EX", "TR", "WB", "IN"]


def load(path):
    # utf-8-sig strips the BOM at the start of the healthcare CSVs
    return pd.read_csv(path, encoding="utf-8-sig")


def embed(sbert, df):
    return sbert.encode(df[TEXT_COL].astype(str).tolist(),
                        convert_to_numpy=True, normalize_embeddings=True)


def positive_proba(est, X):
    """Probability of class 1, even if the tag had only one class in training."""
    classes = list(est.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return est.predict_proba(X)[:, classes.index(1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=TAU_TAG,
                        help=f"Probability threshold for predicting a tag (default: TAU_TAG={TAU_TAG}).")
    args = parser.parse_args()
    thr = args.threshold

    train_df = load(TRAIN_CSV)
    test_df = load(TEST_CSV)
    print(f"Train: {len(train_df)} rows ({TRAIN_CSV.name})")
    print(f"Test:  {len(test_df)} rows ({TEST_CSV.name})\n")

    # embeddings (normalized, same settings for train and test)
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    X_train = embed(sbert, train_df)
    X_test = embed(sbert, test_df)

    y_train = train_df[SUBTAGS].values.astype(int)
    y_true = test_df[SUBTAGS].values.astype(int)

    # train on the training set only
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)

    # predict probabilities per tag (positive class) on the test set
    probs = np.zeros((len(test_df), len(SUBTAGS)), dtype=float)
    for j, est in enumerate(model.estimators_):
        probs[:, j] = positive_proba(est, X_test)

    y_pred = (probs >= thr).astype(int)

    print(f"Per-tag metrics on test set (threshold={thr:.2f}):")
    per_tag = []
    for j, tag in enumerate(SUBTAGS):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true[:, j], y_pred[:, j], average="binary", zero_division=0
        )
        per_tag.append((p, r, f1))
        print(f"{tag}: P={p:.3f}  R={r:.3f}  F1={f1:.3f}")

    per_tag = np.array(per_tag)
    print("\nMacro avg across tags:")
    print(f"P={per_tag[:,0].mean():.3f}  R={per_tag[:,1].mean():.3f}  F1={per_tag[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
