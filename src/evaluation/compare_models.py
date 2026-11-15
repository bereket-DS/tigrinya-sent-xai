"""
Collect metrics for every trained model into one table: results/model_comparison.csv

Columns per run:
    val_*       machine-labeled validation (noisy; shows fit to the auto-labeler)
    gold_dev_*  20% of the human-labeled test set -> USE THIS FOR MODEL SELECTION
    gold_test_* 80% held-out human-labeled test   -> report for the chosen model only

Gold scores are computed from each run's saved *_test_predictions.csv using the fixed
split in data/processed/gold/ (src/data/make_gold_dev_split.py).

    python src/evaluation/compare_models.py              # selection view (no gold_test)
    python src/evaluation/compare_models.py --show-test  # final report only
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/training"))
from evaluation import calculate_metrics  # noqa: E402

SEARCH_DIRS = [ROOT / "results/baseline", ROOT / "results/transformer", ROOT / "results/ensemble"]
GOLD_DIR = ROOT / "data/processed/gold"
OUT = ROOT / "results/model_comparison.csv"

KEYS = ["macro_f1", "accuracy", "negative_recall", "positive_recall"]
SUMMARY_KEYS = ("best_epoch", "best_global_step", "select_metric", "learning_rate", "max_length", "label_smoothing", "seed")


def load_gold_rows():
    parts = {}
    for name in ("gold_dev", "gold_test"):
        path = GOLD_DIR / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run src/data/make_gold_dev_split.py first.")
        parts[name] = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    return parts


def gold_scores(pred_path: Path, gold_parts: dict) -> dict:
    preds = pd.read_csv(pred_path, sep=";", encoding="utf-8-sig")
    out = {}
    for name, part in gold_parts.items():
        rows = preds.iloc[part["test_row"].to_numpy()]
        # Guard against a prediction file whose row order differs from the split.
        if not (rows["text"].astype(str).str.strip().to_numpy() == part["text"].astype(str).to_numpy()).all():
            raise ValueError(f"Row alignment mismatch between {pred_path} and {name}.csv")
        m = calculate_metrics(rows["true_label"].tolist(), rows["predicted_label"].tolist())
        for k in KEYS:
            out[f"{name}_{k}"] = round(m[k], 4)
    return out


def main():
    show_test = "--show-test" in sys.argv
    gold_parts = load_gold_rows()
    rows = []
    for base in SEARCH_DIRS:
        for run_dir in sorted(p for p in base.glob("*") if p.is_dir() and p.name != "logs"):
            row = {"family": base.name, "run": run_dir.name}
            summary = run_dir / "run_summary.json"
            if summary.exists():
                s = json.loads(summary.read_text())
                row.update({k: s[k] for k in SUMMARY_KEYS if k in s})

            val_files = list(run_dir.glob("*_validation_metrics.json"))
            if val_files:
                m = json.loads(val_files[0].read_text())["metrics"]
                row.update({f"val_{k}": round(m[k], 4) for k in KEYS})

            pred_files = list(run_dir.glob("*_test_predictions.csv"))
            if pred_files:
                row.update(gold_scores(pred_files[0], gold_parts))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    # gold_test is hidden from the printout by default so it can't steer model choices.
    # It is always written to the CSV; pass --show-test only for the final report.
    wanted = ["run", "best_epoch", "val_macro_f1", "gold_dev_macro_f1",
              "gold_dev_negative_recall", "gold_dev_positive_recall"]
    if show_test:
        wanted.insert(4, "gold_test_macro_f1")
    cols = [c for c in wanted if c in df]
    shown = df[cols].sort_values("gold_dev_macro_f1", ascending=False) if "gold_dev_macro_f1" in df else df[cols]
    print(shown.to_string(index=False))
    print("\nSelect by gold_dev_macro_f1; report gold_test only for the selected model.")
    print(f"Saved: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
