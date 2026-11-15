"""
Faithfulness of word explanations (ERASER-style; DeYoung et al., 2020).

For each text, the model's predicted class c and its probability p_c(x):
    comprehensiveness(k) = p_c(x) - p_c(x without its top-k words)   higher = more faithful
    sufficiency(k)       = p_c(x) - p_c(only its top-k words)        lower  = more faithful
"Top-k words" = the words that most SUPPORT the prediction according to an explanation
(attributions are toward positive, so they are sign-flipped when c = negative).
k = ceil(fraction * n_words) for fractions 10/20/30/50 %; scores are averaged over the
fractions (AOPC). A random word order (5 shuffles per text) is the control.

Caveat: deletion is the same perturbation SHAP used to compute its values, which gives
SHAP a "home advantage" over IG on these metrics.

Input:  results/explainability/shap_compare/words.csv  (SHAP TF-IDF, SHAP + IG TiRoBERTa)
Output: results/explainability/faithfulness/{scores.csv, summary.csv, curves.png}

    python src/explainability/faithfulness.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shap_compare import TFIDF_PATH, make_tfidf_fn, make_tiroberta_fn  # noqa: E402
from transformer_utils import DEFAULT_RUN, ROOT, load_model  # noqa: E402

FRACTIONS = [0.1, 0.2, 0.3, 0.5]
N_RANDOM = 5
N_BOOT = 1000
OUT = ROOT / "results/explainability/faithfulness"

# model -> {method name: column in words.csv}
METHODS = {
    "TF-IDF": {"SHAP": "shap_tfidf"},
    "TiRoBERTa": {"SHAP": "shap_tiroberta", "IG": "ig_tiroberta"},
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def build_jobs(words_df, model_name, logodds, min_words, rng, placeholder=None):
    """Create all perturbed texts for one model. Returns list of (meta, text).

    placeholder=None deletes words; a string (e.g. "<mask>") replaces each word instead.
    """
    jobs = []
    for row, g in words_df.groupby("test_row", sort=False):
        g = g.sort_values("word_index")
        words = g["word"].tolist()
        n = len(words)
        if n < min_words:
            continue
        pred_pos = logodds[row] > 0
        orderings = {}
        for method, col in METHODS[model_name].items():
            support = g[col].to_numpy(dtype=float) * (1 if pred_pos else -1)
            support = np.where(np.isnan(support), -np.inf, support)  # truncated words: least important
            orderings[method] = [np.argsort(-support, kind="stable")]
        orderings["Random"] = [rng.permutation(n) for _ in range(N_RANDOM)]

        for method, orders in orderings.items():
            for rep, order in enumerate(orders):
                for frac in FRACTIONS:
                    k = max(1, math.ceil(frac * n))
                    top = set(order[:k].tolist())
                    if placeholder is None:
                        removed = " ".join(w for i, w in enumerate(words) if i not in top)
                        kept = " ".join(w for i, w in enumerate(words) if i in top)
                    else:
                        removed = " ".join(placeholder if i in top else w for i, w in enumerate(words))
                        kept = " ".join(w if i in top else placeholder for i, w in enumerate(words))
                    meta = dict(test_row=row, model=model_name, method=method, rep=rep, fraction=frac, k=k, n_words=n)
                    jobs.append(({**meta, "kind": "removed"}, removed))
                    jobs.append(({**meta, "kind": "kept"}, kept))
    return jobs


def score_model(model_name, f, words_df, texts, min_words, rng, placeholder=None, label=None):
    full = dict(zip(texts.test_row, f(texts.text.tolist())))
    jobs = build_jobs(words_df, model_name, full, min_words, rng, placeholder)
    if label:
        for meta, _ in jobs:
            meta["model"] = label
    print(f"  {model_name}: {len(jobs):,} perturbed texts", flush=True)
    z = f([t for _, t in jobs])
    rows = []
    for (meta, _), zi in zip(jobs, z):
        pred_pos = full[meta["test_row"]] > 0
        p_full = sigmoid(full[meta["test_row"]])
        p_new = sigmoid(zi)
        if not pred_pos:  # probability of the predicted class
            p_full, p_new = 1 - p_full, 1 - p_new
        rows.append({**meta, "drop": p_full - p_new})
    df = pd.DataFrame(rows)
    # Average random shuffles, then pivot removed/kept into the two metrics.
    df = df.groupby(["test_row", "model", "method", "fraction", "k", "n_words", "kind"], as_index=False)["drop"].mean()
    df = df.pivot_table(index=["test_row", "model", "method", "fraction", "k", "n_words"], columns="kind",
                        values="drop").reset_index()
    return df.rename(columns={"removed": "comprehensiveness", "kept": "sufficiency"})


def bootstrap_ci(values, rng):
    values = np.asarray(values)
    idx = rng.integers(0, len(values), (N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(scores, rng):
    aopc = scores.groupby(["test_row", "model", "method"], as_index=False)[["comprehensiveness", "sufficiency"]].mean()
    rows = []
    for (model, method), g in aopc.groupby(["model", "method"]):
        g = g.sort_values("test_row")
        r = {"model": model, "method": method, "n_texts": len(g)}
        for m in ("comprehensiveness", "sufficiency"):
            r[m] = g[m].mean()
            r[f"{m}_ci_low"], r[f"{m}_ci_high"] = bootstrap_ci(g[m], rng)
        rows.append(r)
    summary = pd.DataFrame(rows)

    # Paired differences between methods within a model (same texts).
    diffs = []
    for model, g in aopc.groupby("model"):
        wide = g.pivot(index="test_row", columns="method", values=["comprehensiveness", "sufficiency"])
        methods = [m for m in wide["comprehensiveness"].columns if m != "Random"] + ["Random"]
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                for m in ("comprehensiveness", "sufficiency"):
                    d = (wide[m][a] - wide[m][b]).to_numpy()
                    lo, hi = bootstrap_ci(d, rng)
                    diffs.append({"model": model, "metric": m, "comparison": f"{a} - {b}",
                                  "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi})
    return summary, pd.DataFrame(diffs)


def plot_curves(scores, path):
    curves = scores.groupby(["model", "method", "fraction"], as_index=False)[["comprehensiveness", "sufficiency"]].mean()
    colors = {"SHAP": "#2471a3", "IG": "#d68910", "Random": "#7f8c8d"}
    styles = {"TiRoBERTa": "-", "TF-IDF": "--", "TiRoBERTa (mask)": ":"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (model, method), g in curves.groupby(["model", "method"]):
        for ax, metric in zip(axes, ("comprehensiveness", "sufficiency")):
            ax.plot(g.fraction * 100, g[metric], styles[model], marker="o", color=colors[method],
                    label=f"{model} · {method}")
    axes[0].set_title("Comprehensiveness: delete top words\n(higher = more faithful)")
    axes[1].set_title("Sufficiency: keep only top words\n(lower = more faithful)")
    for ax in axes:
        ax.set_xlabel("% of words (top-k)")
        ax.set_ylabel("drop in P(predicted class)")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="ERASER-style faithfulness of IG / SHAP explanations.")
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    words_df = pd.read_csv(ROOT / "results/explainability/shap_compare/words.csv", encoding="utf-8-sig")
    texts = (words_df.sort_values(["test_row", "word_index"]).groupby("test_row", sort=False)["word"]
             .apply(" ".join).reset_index().rename(columns={"word": "text"}))

    model, tokenizer, device = load_model(args.run)
    fns = {"TF-IDF": make_tfidf_fn(joblib.load(TFIDF_PATH)),
           "TiRoBERTa": make_tiroberta_fn(model, tokenizer, device, batch_size=128)}

    scores = pd.concat(
        [score_model(name, f, words_df, texts, args.min_words, rng) for name, f in fns.items()]
        # Robustness check: replace words with <mask> instead of deleting them. Deletion is
        # SHAP's own perturbation; <mask> replacement is closer to IG's token-baseline view.
        + [score_model("TiRoBERTa", fns["TiRoBERTa"], words_df, texts, args.min_words, rng,
                       placeholder=tokenizer.mask_token, label="TiRoBERTa (mask)")]
    )
    scores.to_csv(OUT / "scores.csv", index=False)

    summary, diffs = summarise(scores, rng)
    summary.round(4).to_csv(OUT / "summary.csv", index=False)
    diffs.round(4).to_csv(OUT / "method_differences.csv", index=False)
    plot_curves(scores, OUT / "curves.png")

    pd.set_option("display.width", 200)
    print("\nAOPC over fractions", FRACTIONS, "(95 % bootstrap CI)\n")
    print(summary.round(3).to_string(index=False))
    print("\nPaired differences:\n")
    print(diffs.round(3).to_string(index=False))
    print(f"\nSaved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
