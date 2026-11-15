"""
Split the human-labeled test set into a gold DEV set (20%, for model selection) and a
gold TEST set (80%, held out, reported once at the end).

Why: train/validation are machine-labeled, so validation scores reward reproducing the
auto-labeler's errors. Model selection should use human labels, but never the final test.

Output (data/processed/gold/):
    gold_dev.csv, gold_test.csv   text;label;test_row
`test_row` is the 0-based row position in data/processed/test_clean.csv after the standard
loading (src/training/evaluation.py::load_split), so saved *_test_predictions.csv files can
be re-scored on each part without retraining.

    python src/data/make_gold_dev_split.py
"""

import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/training"))
from evaluation import load_split  # noqa: E402

TEST_PATH = ROOT / "data/processed/test_clean.csv"
OUT = ROOT / "data/processed/gold"
DEV_FRACTION = 0.20
SEED = 42


def main():
    df = load_split(TEST_PATH)
    df["test_row"] = range(len(df))

    test_df, dev_df = train_test_split(
        df, test_size=DEV_FRACTION, random_state=SEED, stratify=df["label"]
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("gold_dev", dev_df), ("gold_test", test_df)):
        part = part.sort_values("test_row")
        part.to_csv(OUT / f"{name}.csv", sep=";", index=False, encoding="utf-8-sig")
        print(f"{name}: {len(part):,} rows, labels {part['label'].value_counts().sort_index().to_dict()}")

    assert not set(dev_df["test_row"]) & set(test_df["test_row"])
    print(f"Saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
