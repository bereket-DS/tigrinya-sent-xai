"""
Fine-tune a transformer for Tigrinya sentiment classification.

Data:
    train / validation: data/processed/transformer/*.csv  (machine-labeled, noisy)
    gold dev:           data/processed/gold/gold_dev.csv  (human-labeled, model selection)
    test:               data/processed/test_clean.csv     (human-labeled; the gold_test
                        part of it is the held-out final evaluation)

Validation scores reward reproducing the auto-labeler, including its mistakes; in our
experiments, better validation fit went with WORSE gold performance. The default is
therefore to select checkpoints by gold-dev macro-F1, evaluated several times per epoch.

    python src/training/train_transformer.py --model tiroberta --run-name tiroberta_D \
        --epochs 2 --eval-every-steps 1000 --evaluate-test
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from evaluation import LABEL_NAMES, calculate_metrics, load_split, save_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data/processed/transformer/train.csv"
VAL_PATH = PROJECT_ROOT / "data/processed/transformer/validation.csv"
GOLD_DEV_PATH = PROJECT_ROOT / "data/processed/gold/gold_dev.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test_clean.csv"

OUTPUT_ROOT = PROJECT_ROOT / "models/transformer"
RESULTS_ROOT = PROJECT_ROOT / "results/transformer"

MODEL_CHOICES = {
    "tiroberta": "fgaim/tiroberta-base",
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
}

SELECT_METRICS = {
    # name: (which eval set, metric key, higher is better)
    "gold_dev_macro_f1": ("gold_dev", "macro_f1", True),
    "val_loss": ("validation", "loss", False),
    "val_macro_f1": ("validation", "macro_f1", True),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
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
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def make_collate_fn(tokenizer):
    def collate_fn(items):
        labels = torch.stack([item.pop("labels") for item in items])
        batch = tokenizer.pad(items, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    return collate_fn


def make_loader(df, tokenizer, args, shuffle: bool, pin_memory: bool, batch_size=None) -> DataLoader:
    dataset = SentimentDataset(
        df["text"].tolist(), df["label"].tolist(), tokenizer, args.max_length
    )
    return DataLoader(
        dataset,
        batch_size=batch_size or args.batch_size,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer),
        pin_memory=pin_memory,
        num_workers=0,
    )


def run_evaluation(model, loader, device):
    """Return metrics (with plain, unsmoothed cross-entropy loss), labels, predictions, P(positive)."""
    was_training = model.training
    model.eval()
    all_labels, all_predictions, all_proba = [], [], []
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]

            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")
            ):
                outputs = model(**batch)

            batch_size = labels.size(0)
            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

            logits = outputs.logits.float()
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            all_proba.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())

    if was_training:
        model.train()

    metrics = calculate_metrics(all_labels, all_predictions)
    metrics["loss"] = total_loss / max(total_examples, 1)
    return metrics, all_labels, all_predictions, all_proba


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a transformer for Tigrinya sentiment analysis."
    )
    parser.add_argument("--model", choices=MODEL_CHOICES.keys(), default="tiroberta")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name for the output folders (default: the model alias). "
             "Use a distinct name per experiment to avoid overwriting.",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing for the training loss.",
    )
    parser.add_argument(
        "--select-metric",
        choices=SELECT_METRICS.keys(),
        default="gold_dev_macro_f1",
        help="Metric for checkpoint selection and early stopping.",
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=1000,
        help="Also evaluate every N optimizer steps within an epoch (0 = end of epoch only).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="Stop after this many evaluations without improvement.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Predict the full human-labeled test file with the selected checkpoint "
             "(gold_test is scored from it by src/evaluation/compare_models.py). "
             "Never use gold_test results to choose hyperparameters.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1:
        raise ValueError("Epochs, batch size, and max length must be positive.")

    set_seed(args.seed)

    model_name = MODEL_CHOICES[args.model]
    run_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.run_name or args.model)
    model_dir = OUTPUT_ROOT / run_name
    results_dir = RESULTS_ROOT / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model: {model_name}  Run: {run_name}  Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} (FP16 mixed precision)")

    train_df = load_split(TRAIN_PATH)
    eval_sets = {"validation": load_split(VAL_PATH), "gold_dev": load_split(GOLD_DEV_PATH)}
    print(
        f"Train: {len(train_df):,}  Validation: {len(eval_sets['validation']):,}  "
        f"Gold dev: {len(eval_sets['gold_dev']):,}  Select by: {args.select_metric}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=LABEL_NAMES,
        label2id={"negative": 0, "positive": 1},
    )
    model.to(device)

    pin_memory = device.type == "cuda"
    train_loader = make_loader(train_df, tokenizer, args, shuffle=True, pin_memory=pin_memory)
    eval_loaders = {
        name: make_loader(df, tokenizer, args, shuffle=False, pin_memory=pin_memory, batch_size=32)
        for name, df in eval_sets.items()
    }

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    train_loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    select_set, select_key, higher_is_better = SELECT_METRICS[args.select_metric]
    state = {"best": None, "best_row": None, "stale": 0}
    history = []

    def evaluate_and_maybe_save(epoch: int, global_step: int, train_loss: float) -> bool:
        """Evaluate all sets, save checkpoint if improved. Returns True if training should stop."""
        row = {"epoch": epoch, "global_step": global_step, "train_loss": train_loss}
        outputs = {}
        for name, loader in eval_loaders.items():
            metrics, y_true, y_pred, y_proba = run_evaluation(model, loader, device)
            outputs[name] = (metrics, y_true, y_pred, y_proba)
            for k, v in metrics.items():
                row[f"{name}_{k}"] = v
        history.append(row)
        pd.DataFrame(history).to_csv(
            results_dir / "training_history.csv", index=False, encoding="utf-8-sig"
        )

        value = outputs[select_set][0][select_key]
        print(
            f"[epoch {epoch} step {global_step}] train_loss={train_loss:.4f} "
            f"val_loss={row['validation_loss']:.4f} val_f1={row['validation_macro_f1']:.4f} "
            f"gold_dev_f1={row['gold_dev_macro_f1']:.4f}",
            flush=True,
        )

        best = state["best"]
        improved = best is None or (value > best if higher_is_better else value < best)
        if improved:
            state.update(best=value, best_row=row, stale=0)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            for name, (metrics, y_true, y_pred, y_proba) in outputs.items():
                save_evaluation(
                    run_name, name, eval_sets[name], metrics, y_true, y_pred, results_dir, y_proba
                )
            print(f"Saved best checkpoint ({args.select_metric}={value:.4f})", flush=True)
            return False

        state["stale"] += 1
        print(f"No {args.select_metric} improvement: {state['stale']}/{args.patience}", flush=True)
        return state["stale"] >= args.patience

    global_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        print(f"\nEpoch {epoch}/{args.epochs}", flush=True)

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            batch_size = labels.size(0)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")
            ):
                logits = model(**batch).logits
            loss = train_loss_fn(logits.float(), labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * batch_size
            seen += batch_size
            global_step += 1

            end_of_epoch = step == len(train_loader)
            mid_epoch_eval = args.eval_every_steps and global_step % args.eval_every_steps == 0
            if end_of_epoch or mid_epoch_eval:
                stop = evaluate_and_maybe_save(epoch, global_step, running_loss / max(seen, 1))
                if stop:
                    break

        if stop:
            print(f"Early stopping: {args.select_metric} did not improve.")
            break

    best_row = state["best_row"]
    summary = {
        "model_alias": args.model,
        "run_name": run_name,
        "pretrained_model": model_name,
        "best_epoch": best_row["epoch"],
        "best_global_step": best_row["global_step"],
        "steps_per_epoch": len(train_loader),
        "select_metric": args.select_metric,
        "best_selection_value": state["best"],
        "best_validation_macro_f1": best_row["validation_macro_f1"],
        "best_gold_dev_macro_f1": best_row["gold_dev_macro_f1"],
        "epochs_requested": args.epochs,
        "eval_every_steps": args.eval_every_steps,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "label_smoothing": args.label_smoothing,
        "seed": args.seed,
        "label_mapping": LABEL_NAMES,
        "best_checkpoint": str(model_dir.relative_to(PROJECT_ROOT)),
    }

    if args.evaluate_test:
        print("\nPredicting the human-labeled test file with the selected checkpoint.")
        test_df = load_split(TEST_PATH)
        test_loader = make_loader(test_df, tokenizer, args, shuffle=False, pin_memory=pin_memory, batch_size=32)
        best_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        test_metrics, test_true, test_pred, test_proba = run_evaluation(best_model, test_loader, device)
        save_evaluation(run_name, "test", test_df, test_metrics, test_true, test_pred, results_dir, test_proba)

    with (results_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
