"""
Probability-averaging ensemble of the TF-IDF baseline and one or more transformer runs.

    P(positive) = w * P_tfidf + (1 - w) * mean_over_runs(P_transformer)

The weight w is chosen on gold_dev ONLY (grid 0.00..1.00, step 0.05). The ensemble's
predictions for the full human-labeled test file are saved in the same format as every
other model, so src/evaluation/compare_models.py scores it on gold_dev / gold_test.

    python src/evaluation/ensemble.py \
        --transformer-runs tiroberta_E_golddev_lr1e5_len256 tiroberta_E_seed13 tiroberta_E_seed7 \
        --name tfidf_tiroberta_E3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/training"))
from evaluation import calculate_metrics, save_evaluation  # noqa: E402

BASELINE_DIR = ROOT / "results/baseline"
TRANSFORMER_DIR = ROOT / "results/transformer"
OUT_ROOT = ROOT / "results/ensemble"
GOLD_DEV = ROOT / "data/processed/gold/gold_dev.csv"


def load_test_predictions(run_dir: Path) -> pd.DataFrame:
    files = list(run_dir.glob("*_test_predictions.csv"))
    if not files:
        raise SystemExit(f"No test predictions in {run_dir} (train with --evaluate-test).")
    df = pd.read_csv(files[0], sep=";", encoding="utf-8-sig")
    if "positive_proba" not in df:
        raise SystemExit(f"{files[0]} has no positive_proba column; retrain with the current scripts.")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline-run", default="tfidf_lr")
    parser.add_argument("--transformer-runs", nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args()

    base = load_test_predictions(BASELINE_DIR / args.baseline_run)
    trans = [load_test_predictions(TRANSFORMER_DIR / r) for r in args.transformer_runs]

    for run, df in zip(args.transformer_runs, trans):
        if len(df) != len(base) or not (df["text"].to_numpy() == base["text"].to_numpy()).all():
            raise ValueError(f"Row alignment mismatch between {args.baseline_run} and {run}")
        if not (df["true_label"].to_numpy() == base["true_label"].to_numpy()).all():
            raise ValueError(f"Label mismatch between {args.baseline_run} and {run}")

    p_base = base["positive_proba"].to_numpy()
    p_trans = np.mean([df["positive_proba"].to_numpy() for df in trans], axis=0)
    y = base["true_label"].to_numpy()

    dev_rows = pd.read_csv(GOLD_DEV, sep=";", encoding="utf-8-sig")["test_row"].to_numpy()

    curve = []
    for w in np.round(np.arange(0, 1 + 1e-9, args.step), 4):
        p = w * p_base + (1 - w) * p_trans
        pred = (p[dev_rows] >= 0.5).astype(int)
        curve.append({"w_baseline": float(w), "gold_dev_macro_f1": calculate_metrics(y[dev_rows], pred)["macro_f1"]})

    best = max(curve, key=lambda r: r["gold_dev_macro_f1"])
    w = best["w_baseline"]
    print("Weight sweep on gold_dev (w = baseline weight):")
    for r in curve:
        mark = "  <- chosen" if r is best else ""
        print(f"  w={r['w_baseline']:.2f}  macro-F1={r['gold_dev_macro_f1']:.4f}{mark}")

    p_final = w * p_base + (1 - w) * p_trans
    y_pred = (p_final >= 0.5).astype(int)

    out_dir = OUT_ROOT / args.name
    test_df = base[["text"]].copy()
    test_df["label"] = y
    # Metrics on the FULL test file are written for format compatibility only;
    # use compare_models.py for the gold_dev / gold_test breakdown.
    save_evaluation(
        args.name, "test", test_df, calculate_metrics(y.tolist(), y_pred.tolist()),
        y.tolist(), y_pred.tolist(), out_dir, p_final.tolist(),
    )

    summary = {
        "model_alias": "ensemble",
        "run_name": args.name,
        "baseline_run": args.baseline_run,
        "transformer_runs": args.transformer_runs,
        "w_baseline": w,
        "selected_on": "gold_dev_macro_f1",
        "best_gold_dev_macro_f1": best["gold_dev_macro_f1"],
        "weight_curve": curve,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nChosen w_baseline={w:.2f} (gold_dev macro-F1 {best['gold_dev_macro_f1']:.4f}). Saved to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
