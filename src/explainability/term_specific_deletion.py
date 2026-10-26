
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/tfidf_logistic_regression.joblib")
TEST_PATH = Path("data/processed/test_clean.csv")
OUTPUT_DIR = Path("results")

TERMS = {
    "isaias_only": ["ኢሰያስ"],
    "higdef_only": ["ህግደፍ"],
    "both_terms": ["ኢሰያስ", "ህግደፍ"],
}


def delete_terms(text, terms):
    """Delete exact whitespace-delimited terms."""
    for term in terms:
        pattern = rf"(?<!\S){re.escape(term)}(?!\S)"
        text = re.sub(pattern, "", text)

    return re.sub(r"\s+", " ", text).strip()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)

    test = pd.read_csv(
        TEST_PATH,
        sep=";",
        encoding="utf-8-sig",
    )

    # Verify the expected columns.
    required = {"text", "label"}
    missing = required - set(test.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            f"Actual columns: {test.columns.tolist()}"
        )

    test["text"] = test["text"].fillna("").astype(str)
    test["label"] = pd.to_numeric(
        test["label"], errors="raise"
    ).astype(int)

    if not set(test["label"].unique()).issubset({0, 1}):
        raise ValueError("Expected binary labels 0 and 1.")

    positive_index = list(model.classes_).index(1)

    # Use one consistent original probability for all experiments.
    original_texts = test["text"].tolist()
    original_labels = test["label"].to_numpy()

    original_probs = model.predict_proba(
        original_texts
    )[:, positive_index]

    original_preds = model.predict(original_texts)

    detail_rows = []
    summary_rows = []

    for experiment, terms in TERMS.items():

        # Include sentences containing at least one term
        # relevant to this experiment.
        mask = test["text"].apply(
            lambda text: any(
                re.search(
                    rf"(?<!\S){re.escape(term)}(?!\S)",
                    text,
                )
                for term in terms
            )
        ).to_numpy()

        indices = np.flatnonzero(mask)

        if len(indices) == 0:
            print(f"\n{experiment}: no matching sentences")
            continue

        texts = test.iloc[indices]["text"].tolist()
        labels = original_labels[indices]

        modified_texts = [
            delete_terms(text, terms) for text in texts
        ]

        modified_probs = model.predict_proba(
            modified_texts
        )[:, positive_index]

        modified_preds = model.predict(modified_texts)

        p_original = original_probs[indices]
        original_pred = original_preds[indices]

        changes = modified_probs - p_original

        for i, idx in enumerate(indices):
            detail_rows.append({
                "experiment": experiment,
                "test_index": int(idx),
                "text": texts[i],
                "true_label": int(labels[i]),
                "original_probability": p_original[i],
                "modified_probability": modified_probs[i],
                "probability_change": changes[i],
                "original_prediction": int(original_pred[i]),
                "modified_prediction": int(modified_preds[i]),
                "prediction_changed": (
                    original_pred[i] != modified_preds[i]
                ),
                "original_correct": (
                    original_pred[i] == labels[i]
                ),
                "modified_correct": (
                    modified_preds[i] == labels[i]
                ),
            })

        for label in [0, 1]:
            group = changes[labels == label]

            if len(group) == 0:
                continue

            summary_rows.append({
                "experiment": experiment,
                "true_label": label,
                "n": len(group),
                "mean_change": group.mean(),
                "median_change": np.median(group),
                "std_change": (
                    group.std(ddof=1)
                    if len(group) > 1 else 0.0
                ),
                "mean_absolute_change": np.abs(group).mean(),
                "increased": int((group > 1e-12).sum()),
                "decreased": int((group < -1e-12).sum()),
                "unchanged": int(
                    (np.abs(group) <= 1e-12).sum()
                ),
            })

        print(f"\nExperiment: {experiment}")
        print(f"Matching sentences: {len(indices)}")
        print(f"Probability increased: {(changes > 1e-12).sum()}")
        print(f"Probability decreased: {(changes < -1e-12).sum()}")
        print(
            "Probability unchanged: "
            f"{(np.abs(changes) <= 1e-12).sum()}"
        )
        print(f"Mean probability change: {changes.mean():+.4f}")
        print(
            "Mean absolute change: "
            f"{np.abs(changes).mean():.4f}"
        )
        print(
            "Predicted class changed: "
            f"{(original_pred != modified_preds).sum()}"
        )

    details = pd.DataFrame(detail_rows)
    summary = pd.DataFrame(summary_rows)

    details.to_csv(
        OUTPUT_DIR / "term_specific_deletion_details.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUTPUT_DIR / "term_specific_deletion_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSummary by experiment and true label:")
    print(summary.to_string(index=False))

    print("\nSaved results:")
    print(OUTPUT_DIR / "term_specific_deletion_details.csv")
    print(OUTPUT_DIR / "term_specific_deletion_summary.csv")


if __name__ == "__main__":
    main()
