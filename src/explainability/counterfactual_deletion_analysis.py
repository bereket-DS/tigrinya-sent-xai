
import re
from pathlib import Path
import numpy as np
import joblib
import pandas as pd


MODEL_PATH = Path("models/tfidf_logistic_regression.joblib")
TEST_PATH = Path("data/processed/test_clean.csv")

TERMS = ["ኢሰያስ", "ህግደፍ"]


def delete_terms(text):
    for term in TERMS:
        pattern = rf"(?<!\S){re.escape(term)}(?!\S)"
        text = re.sub(pattern, "", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    model = joblib.load(MODEL_PATH)

    test = pd.read_csv(
        TEST_PATH, sep=";", encoding="utf-8-sig"
    )
    test["text"] = test["text"].fillna("").astype(str)

    pattern = r"(?<!\S)(?:ኢሰያስ|ህግደፍ)(?!\S)"
    subset = test[
        test["text"].str.contains(pattern, regex=True)
    ].copy()

    original = subset["text"].tolist()
    deleted = [delete_terms(text) for text in original]

    positive_index = list(model.classes_).index(1)
    p_original = model.predict_proba(original)[:, positive_index]
    p_deleted = model.predict_proba(deleted)[:, positive_index]

    change = p_deleted - p_original

    print(f"Political-term sentences: {len(subset)}")
    print(f"Increased: {(change > 1e-12).sum()}")
    print(f"Decreased: {(change < -1e-12).sum()}")
    print(f"Unchanged: {(np.abs(change) <= 1e-12).sum()}")
    print(f"Mean probability change: {change.mean():+.4f}")
   
    print(f"Mean absolute change: {np.abs(change).mean():.4f}")
    print("\nMean change by true label:")
    summary = pd.DataFrame({
        "true_label": subset["label"].to_numpy(),
        "probability_change": change,
    })
    print(
        summary.groupby("true_label")["probability_change"]
        .agg(["count", "mean", "median"])
        .round(4)
    )


if __name__ == "__main__":
    main()
