# src/models/train_baseline.py

from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_clean.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test_clean.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "tfidf_logistic_regression.joblib"


# ============================================================
# Load data
# ============================================================

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH,sep=";")
test_df = pd.read_csv(TEST_PATH,sep=";")

print(f"Training samples: {len(train_df):,}")
print(f"Test samples:     {len(test_df):,}")


# ============================================================
# Separate features and labels
# ============================================================

X_train = train_df["text"]
y_train = train_df["label"]

X_test = test_df["text"]
y_test = test_df["label"]


# ============================================================
# Build TF-IDF + Logistic Regression pipeline
# ============================================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
        ),
    ),
])


# ============================================================
# Train
# ============================================================

print("\nTraining TF-IDF + Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed.")


# ============================================================
# Predict
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# Evaluation
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0,
)


print("\n" + "=" * 60)
print("BASELINE RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")


# ============================================================
# Classification report
# ============================================================

print("\nClassification Report")
print("-" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        digits=4,
        zero_division=0,
    )
)


# ============================================================
# Confusion matrix
# ============================================================

print("Confusion Matrix")
print("-" * 60)

cm = confusion_matrix(y_test, y_pred)

print(cm)


# ============================================================
# Save model
# ============================================================

joblib.dump(model, MODEL_PATH)

print("\nModel saved to:")
print(MODEL_PATH)