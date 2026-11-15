"""
Train the TF-IDF + Logistic Regression baseline on the SAME split as the transformer,
so the two can be compared fairly.

    train:      data/processed/transformer/train.csv       (machine-labeled)
    validation: data/processed/transformer/validation.csv  (machine-labeled)
    test:       data/processed/test_clean.csv              (human-labeled gold)

The original models/tfidf_logistic_regression.joblib (trained on all of train_clean.csv)
is left untouched because the existing explainability results were produced with it.

    python src/training/train_tfidf.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from evaluation import calculate_metrics, load_split, save_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data/processed/transformer/train.csv"
VAL_PATH = PROJECT_ROOT / "data/processed/transformer/validation.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test_clean.csv"

RUN_NAME = "tfidf_lr"
MODEL_PATH = PROJECT_ROOT / "models/baseline" / f"{RUN_NAME}.joblib"
RESULTS_DIR = PROJECT_ROOT / "results/baseline" / RUN_NAME


def build_model(c: float, seed: int) -> Pipeline:
    # Same features as the original baseline (src/models/tfidf_logistic.py).
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2)),
        ("classifier", LogisticRegression(C=c, max_iter=1000, random_state=seed)),
    ])


def evaluate(model, name, split, df):
    proba = model.predict_proba(df["text"])[:, 1]
    y_pred = (proba >= 0.5).astype(int).tolist()
    y_true = df["label"].tolist()
    metrics = calculate_metrics(y_true, y_pred)
    save_evaluation(name, split, df, metrics, y_true, y_pred, RESULTS_DIR, proba.tolist())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = load_split(TRAIN_PATH)
    val_df = load_split(VAL_PATH)
    test_df = load_split(TEST_PATH)
    print(f"Train: {len(train_df):,}  Validation: {len(val_df):,}  Test: {len(test_df):,}")

    model = build_model(args.C, args.seed)
    model.fit(train_df["text"], train_df["label"])

    val_metrics = evaluate(model, RUN_NAME, "validation", val_df)
    test_metrics = evaluate(model, RUN_NAME, "test", test_df)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    summary = {
        "model_alias": RUN_NAME,
        "C": args.C,
        "seed": args.seed,
        "train_path": str(TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "validation_macro_f1": val_metrics["macro_f1"],
        "test_macro_f1": test_metrics["macro_f1"],
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    with (RESULTS_DIR / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
