from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data/processed/train_clean.csv"
OUTPUT_PATH = ROOT / "results/feature_context_examples.txt"

FEATURES = [
    "ሽኮር",
    "ደስ",
    "ረሳሕ",
    "ሓሳዊ",
    "ኢሰያስ",
    "ህግደፍ",
    "00",
]

SAMPLES_PER_LABEL = 3


def load_dataset(path):
    df = pd.read_csv(
        path,
        sep=";",
        header=0,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        quoting=3,
    )

    df.columns = df.columns.str.strip().str.lower()
    df = df[["label", "text"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["text"] = df["text"].str.strip()

    return df[df["text"] != ""].copy()


def main():
    df = load_dataset(TRAIN_PATH)
    output = []

    output.append("FEATURE CONTEXT INSPECTION")
    output.append("=" * 70)
    output.append("Label 0 and label 1 examples are shown separately.")
    output.append("Review examples for topic bias, negation, and context.")
    output.append("")

    for feature in FEATURES:
        matches = df[
            df["text"].str.contains(feature, regex=False, na=False)
        ]

        output.append("=" * 70)
        output.append(f"FEATURE: {feature}")
        output.append(f"Total matching sentences: {len(matches)}")

        for label in [0, 1]:
            subset = matches[matches["label"] == label]
            output.append("")
            output.append(
                f"LABEL {label}: {len(subset)} matching sentences"
            )

            examples = subset.sample(
                n=min(SAMPLES_PER_LABEL, len(subset)),
                random_state=42,
            )

            if examples.empty:
                output.append("  No examples found.")
            else:
                for i, sentence in enumerate(examples["text"], start=1):
                    output.append(f"  {i}. {sentence}")

        output.append("")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(output), encoding="utf-8")

    print(f"Saved examples to: {OUTPUT_PATH}")
    print("\nPreview:")
    print("\n".join(output[:35]))


if __name__ == "__main__":
    main()
