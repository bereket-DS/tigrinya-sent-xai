
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data/processed/train_clean.csv"
TEST_PATH = ROOT / "data/processed/test_clean.csv"
RESULTS_DIR = ROOT / "results"

POLITICAL_TERMS = ["ኢሰያስ", "ህግደፍ"]


def load_data(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    df = df[["label", "text"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def mask_terms(text):
    for term in POLITICAL_TERMS:
        text = re.sub(
            rf"(?<!\S){re.escape(term)}(?!\S)",
            " ",
            text,
        )
    return re.sub(r"\s+", " ", text).strip()


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
        )),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def report_subset(name, y_true, predictions):
    print(f"\n{name} (n={len(y_true):,})")
    print("-" * 60)
    print(f"Accuracy: {accuracy_score(y_true, predictions):.4f}")
    print(
        f"Macro-F1: "
        f"{f1_score(y_true, predictions, average='macro', zero_division=0):.4f}"
    )
    print(classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Negative (0)", "Positive (1)"],
        digits=4,
        zero_division=0,
    ))


def main():
    train = load_data(TRAIN_PATH)
    test = load_data(TEST_PATH)

    X_train = train["text"]
    y_train = train["label"]
    X_test = test["text"]
    y_test = test["label"]

    # Fit baseline on original text.
    baseline = make_model()
    baseline.fit(X_train, y_train)
    pred_original = baseline.predict(X_test)

    # Fit a separate model on text with the selected terms masked.
    X_train_masked = X_train.map(mask_terms)
    X_test_masked = X_test.map(mask_terms)

    masked_model = make_model()
    masked_model.fit(X_train_masked, y_train)
    pred_masked = masked_model.predict(X_test_masked)

    # Define the subgroup using the ORIGINAL test text.
    pattern = "|".join(re.escape(term) for term in POLITICAL_TERMS)
    subgroup = X_test.str.contains(
        rf"(?<!\S)(?:{pattern})(?!\S)",
        regex=True,
        na=False,
    )

    print(f"Total test examples: {len(test):,}")
    print(f"Political-term subgroup: {subgroup.sum():,}")
    print(f"Other test examples: {(~subgroup).sum():,}")

    report_subset(
        "Baseline — political-term subgroup",
        y_test[subgroup],
        pred_original[subgroup],
    )
    report_subset(
        "Masked model — same political-term subgroup",
        y_test[subgroup],
        pred_masked[subgroup],
    )

    report_subset(
        "Baseline — other examples",
        y_test[~subgroup],
        pred_original[~subgroup],
    )
    report_subset(
        "Masked model — other examples",
        y_test[~subgroup],
        pred_masked[~subgroup],
    )

    changed = pred_original != pred_masked
    print("\nPrediction changes")
    print("-" * 60)
    print(f"All test examples: {changed.mean():.2%} ({changed.sum():,})")
    print(
        "Political-term subgroup: "
        f"{changed[subgroup].mean():.2%} "
        f"({changed[subgroup].sum():,}/{subgroup.sum():,})"
        if subgroup.any() else "Political-term subgroup is empty."
    )
    print(
        "Other examples: "
        f"{changed[~subgroup].mean():.2%} "
        f"({changed[~subgroup].sum():,}/{(~subgroup).sum():,})"
        if (~subgroup).any() else "Other subgroup is empty."
    )

    # Save per-example results for further error analysis.
    output = pd.DataFrame({
        "text": X_test,
        "true_label": y_test,
        "baseline_prediction": pred_original,
        "masked_prediction": pred_masked,
        "contains_political_term": subgroup,
        "prediction_changed": changed,
    })
    output_path = RESULTS_DIR / "political_subgroup_predictions.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, sep=";", index=False)

    print(f"\nPer-example results saved to: {output_path}")


if __name__ == "__main__":
    main()
