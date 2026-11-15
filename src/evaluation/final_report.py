"""
FINAL, ONE-TIME evaluation on gold_test (3,185 human-labeled rows).

Run this only after every modelling decision has been made on gold_dev. It writes
results/final/ and a marker file; a second run is refused unless --force is given
(re-running after changing models defeats the purpose of a held-out test set).

Reports, for each candidate:
  * gold_dev and gold_test macro-F1 (+ accuracy, per-class recall)
  * 95 % paired-bootstrap CI of gold_test macro-F1, and of the difference vs. the reference model
  * for seed groups: mean ± std across seeds, plus each seed

    python src/evaluation/final_report.py \
        --reference baseline/tfidf_lr \
        --candidates transformer/tiroberta_E_golddev_lr1e5_len256 ensemble/tfidf_tiroberta_E3 \
        --seed-group "TiRoBERTa E (3 seeds)=transformer/tiroberta_E_golddev_lr1e5_len256,transformer/tiroberta_E_seed13,transformer/tiroberta_E_seed7"
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/training"))
from evaluation import calculate_metrics  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

RESULTS = ROOT / "results"
GOLD_DIR = ROOT / "data/processed/gold"
OUT = RESULTS / "final"
MARKER = OUT / "GOLD_TEST_USED.json"
N_BOOT = 2000
SEED = 0


def load_preds(run: str) -> pd.DataFrame:
    files = list((RESULTS / run).glob("*_test_predictions.csv"))
    if not files:
        raise SystemExit(f"No test predictions for {run}")
    return pd.read_csv(files[0], sep=";", encoding="utf-8-sig")


def split_rows(name: str) -> np.ndarray:
    return pd.read_csv(GOLD_DIR / f"{name}.csv", sep=";", encoding="utf-8-sig")["test_row"].to_numpy()


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def bootstrap(y, preds: dict, ref: str, rng):
    n = len(y)
    scores = {k: [] for k in preds}
    diffs = {k: [] for k in preds if k != ref}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        s = {k: macro_f1(y[idx], p[idx]) for k, p in preds.items()}
        for k in preds:
            scores[k].append(s[k])
        for k in diffs:
            diffs[k].append(s[k] - s[ref])
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {k: ci(v) for k, v in scores.items()}, {k: (ci(v), float(np.mean(np.array(v) <= 0))) for k, v in diffs.items()}


def main():
    parser = argparse.ArgumentParser(description="One-time final evaluation on gold_test.")
    parser.add_argument("--reference", required=True, help="e.g. baseline/tfidf_lr")
    parser.add_argument("--candidates", nargs="*", default=[])
    parser.add_argument("--seed-group", action="append", default=[],
                        help='"Label=run1,run2,run3" (paths relative to results/)')
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dev-only", action="store_true",
                        help="Dry run: evaluate gold_dev in place of gold_test, write nothing.")
    args = parser.parse_args()

    if MARKER.exists() and not args.force and not args.dev_only:
        raise SystemExit(f"gold_test was already used ({MARKER}). Refusing to re-run without --force.")

    groups = {}
    for g in args.seed_group:
        label, runs = g.split("=", 1)
        groups[label] = [r.strip() for r in runs.split(",")]

    runs = [args.reference] + args.candidates + [r for rs in groups.values() for r in rs]
    runs = list(dict.fromkeys(runs))
    preds = {r: load_preds(r) for r in runs}

    ref_df = preds[args.reference]
    for r, df in preds.items():
        if not (df["text"].to_numpy() == ref_df["text"].to_numpy()).all():
            raise ValueError(f"Row alignment mismatch: {r}")

    y_all = ref_df["true_label"].to_numpy()
    dev, test = split_rows("gold_dev"), split_rows("gold_test")
    if args.dev_only:
        test = dev
        print("DRY RUN (--dev-only): 'gold_test' columns below are gold_dev. Nothing is saved.\n")

    rows = []
    for r, df in preds.items():
        p = df["predicted_label"].to_numpy()
        m_dev = calculate_metrics(y_all[dev], p[dev])
        m_test = calculate_metrics(y_all[test], p[test])
        rows.append({
            "run": r,
            "gold_dev_macro_f1": m_dev["macro_f1"],
            "gold_test_macro_f1": m_test["macro_f1"],
            "gold_test_accuracy": m_test["accuracy"],
            "gold_test_negative_recall": m_test["negative_recall"],
            "gold_test_positive_recall": m_test["positive_recall"],
        })
    table = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    y_test = y_all[test]
    test_preds = {r: preds[r]["predicted_label"].to_numpy()[test] for r in runs}
    cis, diffs = bootstrap(y_test, test_preds, args.reference, rng)
    table["gold_test_ci_low"] = table["run"].map(lambda r: cis[r][0])
    table["gold_test_ci_high"] = table["run"].map(lambda r: cis[r][1])
    table["diff_vs_ref_ci_low"] = table["run"].map(lambda r: diffs[r][0][0] if r in diffs else np.nan)
    table["diff_vs_ref_ci_high"] = table["run"].map(lambda r: diffs[r][0][1] if r in diffs else np.nan)
    table["p_diff_le_0"] = table["run"].map(lambda r: diffs[r][1] if r in diffs else np.nan)

    group_rows = []
    for label, rs in groups.items():
        sub = table[table["run"].isin(rs)]
        group_rows.append({
            "group": label,
            "n_seeds": len(rs),
            "gold_dev_mean": sub["gold_dev_macro_f1"].mean(),
            "gold_dev_std": sub["gold_dev_macro_f1"].std(ddof=1),
            "gold_test_mean": sub["gold_test_macro_f1"].mean(),
            "gold_test_std": sub["gold_test_macro_f1"].std(ddof=1),
        })
    groups_df = pd.DataFrame(group_rows)

    pd.set_option("display.width", 200)
    if args.dev_only:
        print(table.round(4).to_string(index=False))
        if not groups_df.empty:
            print(groups_df.round(4).to_string(index=False))
        return

    OUT.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(OUT / "final_gold_test.csv", index=False)
    if not groups_df.empty:
        groups_df.round(4).to_csv(OUT / "final_seed_groups.csv", index=False)

    print(f"gold_test: {len(test)} rows · reference: {args.reference} · {N_BOOT} paired bootstrap resamples\n")
    print(table.round(4).to_string(index=False))
    if not groups_df.empty:
        print("\nSeed groups:")
        print(groups_df.round(4).to_string(index=False))

    MARKER.write_text(json.dumps({
        "used_at": datetime.now().isoformat(timespec="seconds"),
        "reference": args.reference,
        "candidates": args.candidates,
        "seed_groups": groups,
    }, indent=2))
    print(f"\nSaved to {OUT.relative_to(ROOT)}; marker written ({MARKER.name}).")


if __name__ == "__main__":
    main()
