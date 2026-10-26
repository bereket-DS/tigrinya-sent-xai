
import re
from pathlib import Path

import joblib
import pandas as pd


# Paths
MODEL_PATH = Path("models/tfidf_logistic_regression.joblib")
TEST_PATH = Path("data/processed/test_clean.csv")
OUTPUT_PATH = Path("results/counterfactual_political_analysis.csv")

POLITICAL_TERMS = ["ኢሰያስ", "ህግደፍ"]


def mask_terms(text: str) -> str:
    """Replace selected standalone political terms with a neutral marker."""
    for term in POLITICAL_TERMS:
        pattern = rf"(?<!\S){re.escape(term)}(?!\S)"
        text = re.sub(pattern, " POLITICAL_TERM ", text)
    return text


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Train the baseline first."
        )

    model = joblib.load(MODEL_PATH)

    test_df = pd.read_csv(
        TEST_PATH,
        sep=";",
        encoding="utf-8-sig",
    )

    test_df["text"] = test_df["text"].fillna("").astype(str)

    # Select test sentences containing at least one target term.
    pattern = r"(?<!\S)(?:ኢሰያስ|ህግደፍ)(?!\S)"
    subset = test_df[
        test_df["text"].str.contains(pattern, regex=True)
    ].copy()

    if subset.empty:
        raise ValueError(
            "No political-term sentences found. Check the token-matching pattern."
        )

    original_texts = subset["text"].tolist()
    masked_texts = [mask_terms(text) for text in original_texts]

    # Find the probability column corresponding to positive label 1.
    classes = list(model.classes_)
    positive_index = classes.index(1)

    original_prob = model.predict_proba(original_texts)[:, positive_index]
    masked_prob = model.predict_proba(masked_texts)[:, positive_index]

    original_pred = model.predict(original_texts)
    masked_pred = model.predict(masked_texts)

    results = pd.DataFrame({
        "text": original_texts,
        "true_label": subset["label"].to_numpy(),
        "original_positive_probability": original_prob,
        "masked_positive_probability": masked_prob,
        "probability_change": masked_prob - original_prob,
        "original_prediction": original_pred,
        "masked_prediction": masked_pred,
        "prediction_changed": original_pred != masked_pred,
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, sep=";", index=False, encoding="utf-8-sig")

    print(f"Political-term sentences: {len(results)}")
    print(
        "Predictions changed:",
        int(results["prediction_changed"].sum()),
    )
    print(
        "Prediction change rate:",
        f"{results['prediction_changed'].mean():.2%}",
    )
    print(
        "Mean change in positive probability:",
        f"{results['probability_change'].mean():+.4f}",
    )
    print(
        "Mean absolute probability change:",
        f"{results['probability_change'].abs().mean():.4f}",
    )

    print("\nMean probability change by true label:")
    print(
        results.groupby("true_label")["probability_change"]
        .agg(["count", "mean", "median"])
        .round(4)
    )

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
