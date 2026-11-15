from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path("data/processed")
OUT = DATA / "transformer"
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(
    DATA / "train_clean.csv", sep=";", encoding="utf-8-sig"
)
test = pd.read_csv(
    DATA / "test_clean.csv", sep=";", encoding="utf-8-sig"
)

# Normalize whitespace only; preserve original text otherwise.
train["text"] = train["text"].astype(str).str.strip()
test["text"] = test["text"].astype(str).str.strip()

# Exclude training texts also present in the test set.
test_texts = set(test["text"])
overlap_mask = train["text"].isin(test_texts)

excluded = train.loc[overlap_mask].copy()
clean_train = train.loc[~overlap_mask].copy()

excluded.to_csv(
    OUT / "excluded_train_test_overlaps.csv",
    sep=";", index=False, encoding="utf-8-sig"
)

# Create validation data from the remaining training data.
train_df, val_df = train_test_split(
    clean_train,
    test_size=0.10,
    random_state=42,
    stratify=clean_train["label"],
)

train_df.to_csv(
    OUT / "train.csv", sep=";", index=False, encoding="utf-8-sig"
)
val_df.to_csv(
    OUT / "validation.csv", sep=";", index=False, encoding="utf-8-sig"
)

print("Original training rows:", len(train))
print("Excluded overlapping rows:", len(excluded))
print("Clean training split:", len(train_df))
print("Validation split:", len(val_df))
print("Test rows (unchanged):", len(test))
print("Remaining train-test overlap:",
      len(set(train_df["text"]) & set(test["text"])))
print("\nExcluded label counts:")
print(excluded["label"].value_counts().to_dict())
print("\nSaved files to:", OUT)