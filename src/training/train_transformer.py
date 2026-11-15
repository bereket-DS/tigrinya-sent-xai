
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data/processed/transformer/train.csv"
VAL_PATH = PROJECT_ROOT / "data/processed/transformer/validation.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test_clean.csv"

OUTPUT_ROOT = PROJECT_ROOT / "models/transformer"
RESULTS_ROOT = PROJECT_ROOT / "results/transformer"

MODEL_CHOICES = {
    "tiroberta": "fgaim/tiroberta-base",
    "mbert": "bert-base-multilingual-cased",
}

LABEL_NAMES = {0: "negative", 1: "positive"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path: Path) -> pd.DataFrame:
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


class SentimentDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )

        item = {
            key: value.squeeze(0)
            for key, value in encoded.items()
        }
        item["labels"] = torch.tensor(
            self.labels[index], dtype=torch.long
        )
        return item


def make_collate_fn(tokenizer):
    def collate_fn(items):
        labels = torch.stack([item.pop("labels") for item in items])
        batch = tokenizer.pad(
            items,
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = labels
        return batch

    return collate_fn


def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict:
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "negative_precision": float(precision[0]),
        "negative_recall": float(recall[0]),
        "positive_precision": float(precision[1]),
        "positive_recall": float(recall[1]),
    }


def run_evaluation(model, loader, device):
    model.eval()
    all_labels = []
    all_predictions = []
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(**batch)

            batch_size = labels.size(0)
            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

            predictions = outputs.logits.argmax(dim=-1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    metrics = calculate_metrics(all_labels, all_predictions)
    metrics["loss"] = total_loss / max(total_examples, 1)

    return metrics, all_labels, all_predictions


def save_evaluation(
    name: str,
    split: str,
    df: pd.DataFrame,
    metrics: dict,
    y_true: list[int],
    y_pred: list[int],
    results_dir: Path,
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
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }

    with (results_dir / f"{name}_{split}_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    predictions = df[["text", "label"]].copy()
    predictions["true_label"] = y_true
    predictions["predicted_label"] = y_pred
    predictions["true_sentiment"] = predictions["true_label"].map(
        LABEL_NAMES
    )
    predictions["predicted_sentiment"] = predictions[
        "predicted_label"
    ].map(LABEL_NAMES)

    predictions.to_csv(
        results_dir / f"{name}_{split}_predictions.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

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


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a transformer for Tigrinya sentiment analysis."
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES.keys(),
        default="tiroberta",
        help="Model to train: tiroberta or mbert.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the test set after training. "
             "Use only after model selection is complete.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1:
        raise ValueError("Epochs, batch size, and max length must be positive.")

    set_seed(args.seed)

    model_name = MODEL_CHOICES[args.model]
    run_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.model)
    model_dir = OUTPUT_ROOT / run_name
    results_dir = RESULTS_ROOT / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"FP16 mixed precision: enabled")

    train_df = load_data(TRAIN_PATH)
    val_df = load_data(VAL_PATH)

    print(f"Training examples: {len(train_df):,}")
    print(f"Validation examples: {len(val_df):,}")
    print("Training label counts:")
    print(train_df["label"].value_counts().sort_index().to_dict())
    print("Validation label counts:")
    print(val_df["label"].value_counts().sort_index().to_dict())

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=LABEL_NAMES,
        label2id={"negative": 0, "positive": 1},
    )
    model.to(device)

    train_dataset = SentimentDataset(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        tokenizer,
        args.max_length,
    )
    val_dataset = SentimentDataset(
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        tokenizer,
        args.max_length,
    )

    collate_fn = make_collate_fn(tokenizer)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        print(f"\nEpoch {epoch}/{args.epochs}")

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            batch_size = batch["labels"].size(0)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(**batch)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * batch_size
            seen += batch_size

            if step % 250 == 0 or step == len(train_loader):
                print(
                    f"  step {step}/{len(train_loader)} "
                    f"train_loss={running_loss / max(seen, 1):.4f}"
                )

        train_loss = running_loss / max(seen, 1)
        val_metrics, y_true, y_pred = run_evaluation(
            model, val_loader, device
        )
        val_metrics["train_loss"] = train_loss
        val_metrics["epoch"] = epoch
        history.append(val_metrics)

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, "
            f"val_accuracy={val_metrics['accuracy']:.4f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0

            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

            save_evaluation(
                run_name,
                "validation",
                val_df,
                val_metrics,
                y_true,
                y_pred,
                results_dir,
            )
            print(f"Saved best checkpoint to: {model_dir}")
        else:
            epochs_without_improvement += 1
            print(
                "No validation macro-F1 improvement: "
                f"{epochs_without_improvement}/{args.patience}"
            )

        pd.DataFrame(history).to_csv(
            results_dir / "training_history.csv",
            index=False,
            encoding="utf-8-sig",
        )

        if epochs_without_improvement >= args.patience:
            print("Early stopping: validation macro-F1 did not improve.")
            break

    summary = {
        "model_alias": args.model,
        "pretrained_model": model_name,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "label_mapping": LABEL_NAMES,
        "best_checkpoint": str(model_dir),
    }

    with (results_dir / "run_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.evaluate_test:
        print(
            "\nEvaluating the selected checkpoint on the test set. "
            "Do not use these results to tune hyperparameters."
        )

        test_df = load_data(TEST_PATH)
        test_dataset = SentimentDataset(
            test_df["text"].tolist(),
            test_df["label"].tolist(),
            tokenizer,
            args.max_length,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            num_workers=0,
        )

        best_model = AutoModelForSequenceClassification.from_pretrained(
            model_dir
        ).to(device)

        test_metrics, test_true, test_pred = run_evaluation(
            best_model, test_loader, device
        )
        save_evaluation(
            run_name,
            "test",
            test_df,
            test_metrics,
            test_true,
            test_pred,
            results_dir,
        )


if __name__ == "__main__":
    main()

