import pandas as pd

train_df = pd.read_csv("./data/raw/train.csv")
test_df = pd.read_csv("./data/raw/test.csv")

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nTraining columns:")
print(train_df.columns.tolist())

print("\nTraining labels:")
print(train_df["label"].value_counts())

print("\nTesting labels:")
print(test_df["label"].value_counts())

print("\nMissing values:")
print(train_df.isnull().sum())

print("\nDuplicates:")
print("Train:", train_df.duplicated().sum())
print("Test:", test_df.duplicated().sum())

print("\nExamples:")
print(train_df.head())