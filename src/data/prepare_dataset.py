import csv
from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load raw datasets
# ============================================================

def read_dataset(path):
    return pd.read_csv(
        path,
        sep=";",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
    )


train_df = read_dataset(RAW_DIR / "train.csv")
test_df = read_dataset(RAW_DIR / "test.csv")

print("Original training shape:", train_df.shape)
print("Original test shape:", test_df.shape)


# ============================================================
# 1. Find conflicting duplicates inside training set
# ============================================================

label_counts = (
    train_df.groupby("text")["label"]
    .nunique()
)

conflicting_texts = label_counts[label_counts > 1].index

train_conflicts = train_df[
    train_df["text"].isin(conflicting_texts)
].copy()

# Clean training data = remove all rows belonging to
# texts with conflicting labels
train_clean = train_df[
    ~train_df["text"].isin(conflicting_texts)
].copy()

print("\nTraining label conflicts")
print("------------------------")
print("Unique conflicting texts:", len(conflicting_texts))
print("Rows removed:", len(train_conflicts))
print("Clean training shape:", train_clean.shape)


# ============================================================
# 2. Find exact train/test overlap
# ============================================================

train_texts = set(train_df["text"])

test_overlap_mask = test_df["text"].isin(train_texts)

test_duplicates = test_df[test_overlap_mask].copy()

# Clean test set = remove every text that also appears in train
test_clean = test_df[~test_overlap_mask].copy()

print("\nTrain/test overlap")
print("------------------")
print("Overlapping test rows:", len(test_duplicates))
print("Clean test shape:", test_clean.shape)


# ============================================================
# 3. Save conflicting training examples
# ============================================================

train_conflicts.to_csv(
    PROCESSED_DIR / "train_conflicts_to_correct.csv",
    index=False,
    encoding="utf-8",
    sep=";",
    quoting=csv.QUOTE_NONE,
)

print(
    "\nSaved:",
    PROCESSED_DIR / "train_conflicts_to_correct.csv"
)


# ============================================================
# 4. Save clean training dataset
# ============================================================

train_clean.to_csv(
    PROCESSED_DIR / "train_clean.csv",
    index=False,
    encoding="utf-8",
    sep=";",
    quoting=csv.QUOTE_NONE,
)

print(
    "Saved:",
    PROCESSED_DIR / "train_clean.csv"
)


# ============================================================
# 5. Save clean test dataset
# ============================================================

test_clean.to_csv(
    PROCESSED_DIR / "test_clean.csv",
    index=False,
    encoding="utf-8",
    sep=";",
    quoting=csv.QUOTE_NONE,
)

print(
    "Saved:",
    PROCESSED_DIR / "test_clean.csv"
)


# ============================================================
# 6. Save train/test duplicate cases separately
# ============================================================

test_duplicates.to_csv(
    PROCESSED_DIR / "train_test_duplicates.csv",
    index=False,
    encoding="utf-8",
    sep=";",
    quoting=csv.QUOTE_NONE,
)

print(
    "Saved:",
    PROCESSED_DIR / "train_test_duplicates.csv"
)


# ============================================================
# Final verification
# ============================================================

remaining_overlap = set(train_clean["text"]).intersection(
    set(test_clean["text"])
)

remaining_train_conflicts = (
    train_clean.groupby("text")["label"]
    .nunique()
)

remaining_train_conflicts = remaining_train_conflicts[
    remaining_train_conflicts > 1
]

print("\nFinal verification")
print("------------------")
print("Remaining train/test overlap:", len(remaining_overlap))
print(
    "Remaining conflicting training texts:",
    len(remaining_train_conflicts),
)
print("Final training samples:", len(train_clean))
print("Final test samples:", len(test_clean))