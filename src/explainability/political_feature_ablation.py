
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
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data/processed/train_clean.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test_clean.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Terms selected from the earlier coefficient/context analysis.
# This is a diagnostic list, not a claim that these terms are inherently biased.
POLITICAL_TERMS = ["ኢሰያስ", "ህግደፍ"]
NUMERIC_ARTIFACTS = ["00"]


def load_data(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()

    required = {"label", "text"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{path.name}: expected columns {required}; "
            f"found {list(df.columns)}"
        )

    df = df[["label", "text"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def mask_terms(text, terms):
    """Replace whole-token matches without changing other text."""
    for term in terms:
        text = re.sub(
            rf"(?<!\S){re.escape(term)}(?!\S)",
            " ",
            text,
        )
    return re.sub(r"\s+", " ", text).strip()


def make_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=False,
                ngram_range=(1, 2),
                min_df=2,
            ),
        ),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def evaluate(name, train_text, y_train, test_text, y_test):
    model = make_model()
    model.fit(train_text, y_train)
    predictions = model.predict(test_text)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print(f"Accuracy:   {accuracy_score(y_test, predictions):.4f}")
    print(f"Macro-F1:   {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"Weighted-F1:{f1_score(y_test, predictions, average='weighted'):.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Negative (0)", "Positive (1)"],
        digits=4,
        zero_division=0,
    ))

    print("Confusion matrix (rows=true, columns=predicted; labels 0, 1):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    return {
        "experiment": name,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "weighted_f1": f1_score(y_test, predictions, average="weighted"),
    }


def main():
    train_df = load_data(TRAIN_PATH)
    test_df = load_data(TEST_PATH)

    print(f"Training samples: {len(train_df):,}")
    print(f"Test samples:     {len(test_df):,}")
    print("\nLabel distribution:")
    print("Train:", train_df["label"].value_counts(normalize=True).sort_index().round(3).to_dict())
    print("Test: ", test_df["label"].value_counts(normalize=True).sort_index().round(3).to_dict())

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    results = []

    # Experiment 1: reproduce the current baseline settings.
    results.append(evaluate(
        "Baseline: original text",
        X_train, y_train, X_test, y_test,
    ))

    # Experiment 2: mask selected political terms in BOTH splits.
    # This tests how much predictive signal depends on these exact terms.
    political_train = X_train.map(lambda x: mask_terms(x, POLITICAL_TERMS))
    political_test = X_test.map(lambda x: mask_terms(x, POLITICAL_TERMS))
    results.append(evaluate(
        "Ablation: political terms masked",
        political_train, y_train, political_test, y_test,
    ))

    # Experiment 3: mask the exact standalone token "00" in BOTH splits.
    numeric_train = X_train.map(lambda x: mask_terms(x, NUMERIC_ARTIFACTS))
    numeric_test = X_test.map(lambda x: mask_terms(x, NUMERIC_ARTIFACTS))
    results.append(evaluate(
        'Ablation: standalone "00" masked',
        numeric_train, y_train, numeric_test, y_test,
    ))

    # Experiment 4: mask political terms and "00" together.
    all_terms = POLITICAL_TERMS + NUMERIC_ARTIFACTS
    combined_train = X_train.map(lambda x: mask_terms(x, all_terms))
    combined_test = X_test.map(lambda x: mask_terms(x, all_terms))
    results.append(evaluate(
        'Ablation: political terms + "00" masked',
        combined_train, y_train, combined_test, y_test,
    ))

    results_df = pd.DataFrame(results)
    output_path = RESULTS_DIR / "political_feature_ablation.csv"
    results_df.to_csv(output_path, index=False)

    print("\nSummary:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
