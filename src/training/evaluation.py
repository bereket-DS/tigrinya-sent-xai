"""Shared metrics and result-saving helpers so every model reports in the same format."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABEL_NAMES = {0: "negative", 1: "positive"}


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} must contain columns {sorted(required)}. "
            f"Found: {list(df.columns)}"
        )

    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df = df[df["text"] != ""].reset_index(drop=True)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels in {path}: {df['label'].unique()}")

    return df


def calculate_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "negative_precision": float(precision[0]),
        "negative_recall": float(recall[0]),
        "positive_precision": float(precision[1]),
        "positive_recall": float(recall[1]),
    }


def save_evaluation(
    name: str,
    split: str,
    df: pd.DataFrame,
    metrics: dict,
    y_true: list[int],
    y_pred: list[int],
    results_dir: Path,
    positive_proba: list[float] | None = None,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    output = {
        "model": name,
        "split": split,
        "label_mapping": LABEL_NAMES,
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

    with (results_dir / f"{name}_{split}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    predictions = df[["text", "label"]].copy()
    predictions["true_label"] = y_true
    predictions["predicted_label"] = y_pred
    predictions["true_sentiment"] = predictions["true_label"].map(LABEL_NAMES)
    predictions["predicted_sentiment"] = predictions["predicted_label"].map(LABEL_NAMES)
    if positive_proba is not None:
        predictions["positive_proba"] = positive_proba

    predictions.to_csv(
        results_dir / f"{name}_{split}_predictions.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    if split == "test":
        # The test file contains gold_test; keep its numbers out of logs while selecting models.
        print(f"\nSaved {split} predictions (metrics not printed; see compare_models.py --show-test).")
        return

    print(f"\n{split.upper()} metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["negative", "positive"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
