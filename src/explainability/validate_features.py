from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

TRAIN_PATH = PROJECT_ROOT / "data/processed/train_clean.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test_clean.csv"

# Features selected from the existing coefficient analysis.
FEATURES = [
    "ሽኮር", "ደስ", "ጅግና", "ስራሕ", "ቀጽሎ",
    "ኣጆኻ", "ኣጆካ", "ኬፍ", "ብጣዕሚ", "ዋው",
    "ረሳሕ", "ከልቢ", "ኢሰያስ", "ሓሳዊ", "ህግደፍ",
    "ኪድ", "ሸርሙጣ", "ደንቆሮ", "ሓሶት", "ዓገብ",
    "00",
]

# These are investigation flags, not automatic judgments.
TOPIC_OR_ARTIFACT_TERMS = {
    "ኢሰያስ": "political/person-related",
    "ህግደፍ": "political/organization-related",
    "00": "numeric/artifact candidate",
}




def load_dataset(path: Path) -> pd.DataFrame:
    """Load a semicolon-separated CSV with a label;text header."""
    df = pd.read_csv(
        path,
        sep=";",
        header=0,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        quoting=3,
    )

    # Normalize column names in case of surrounding whitespace.
    df.columns = df.columns.str.strip().str.lower()

    if not {"label", "text"}.issubset(df.columns):
        raise ValueError(
            f"Expected 'label' and 'text' columns in {path}; "
            f"found: {list(df.columns)}"
        )

    df = df[["label", "text"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""].copy()

    labels = set(df["label"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Unexpected labels in {path}: {sorted(labels)}")

    return df




def validate_features(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    rows = []

    for feature in FEATURES:
        # Exact substring matching is an initial diagnostic, not
        # morphological or word-boundary-aware linguistic analysis.
        contains = df["text"].str.contains(feature, regex=False, na=False)
        matching = df.loc[contains]

        count_0 = int((matching["label"] == 0).sum())
        count_1 = int((matching["label"] == 1).sum())
        total = count_0 + count_1

        positive_rate = count_1 / total if total else float("nan")
        negative_rate = count_0 / total if total else float("nan")

        rows.append({
            "split": split_name,
            "feature": feature,
            "sentences_containing_feature": total,
            "label_0_count": count_0,
            "label_1_count": count_1,
            "label_1_rate": positive_rate,
            "label_0_rate": negative_rate,
            "investigation_flag": TOPIC_OR_ARTIFACT_TERMS.get(
                feature, "review in context"
            ),
        })

    return pd.DataFrame(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_dataset(TRAIN_PATH)
    test = load_dataset(TEST_PATH)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows:     {len(test):,}")
    print("\nLabel distribution (train):")
    print(train["label"].value_counts(normalize=True).sort_index().round(4))
    print("\nLabel distribution (test):")
    print(test["label"].value_counts(normalize=True).sort_index().round(4))

    results = pd.concat(
        [
            validate_features(train, "train"),
            validate_features(test, "test"),
        ],
        ignore_index=True,
    )

    output_path = RESULTS_DIR / "feature_validation.csv"
    results.to_csv(output_path, index=False, encoding="utf-8-sig")

    train_results = results[results["split"] == "train"].copy()
    train_results = train_results.sort_values(
        "sentences_containing_feature", ascending=False
    )

    print("\nFeature occurrence and label association (training data):")
    print(
        train_results[
            [
                "feature",
                "sentences_containing_feature",
                "label_0_count",
                "label_1_count",
                "label_1_rate",
                "investigation_flag",
            ]
        ].to_string(
            index=False,
            formatters={"label_1_rate": lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"},
        )
    )

    print(f"\nSaved validation results to:\n{output_path}")
    print(
        "\nInterpretation caution: label association does not establish causation. "
        "Rare features and substring matches require manual review."
    )


if __name__ == "__main__":
    main()
