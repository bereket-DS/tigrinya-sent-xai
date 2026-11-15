"""
Word-level SHAP for TiRoBERTa AND the fair TF-IDF baseline on the same gold-dev texts,
plus a comparison with Integrated Gradients (run ig_tiroberta.py first).

Both models explain the same quantity: the log-odds of POSITIVE
    TF-IDF:    decision_function (logistic regression log-odds)
    TiRoBERTa: logit_pos - logit_neg
Words = whitespace-separated tokens (identical to the IG word split). A "masked" word is
REMOVED from the text, so the method is the same for both models and matches the earlier
word-deletion experiments. SHAP values of a text sum to f(text) - f(empty text).

Outputs (results/explainability/shap_compare/):
    words.csv     test_row, word_index, word, shap_tfidf, shap_tiroberta, ig_tiroberta
    texts.csv     per text: predictions, agreement of explanations (Spearman, top-3 overlap)
    global_words.csv, summary.json, global_scatter.png

    python src/explainability/shap_compare.py              # all 797 gold-dev texts
    python src/explainability/shap_compare.py --limit 20   # quick test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_utils import DEFAULT_RUN, MAX_LENGTH, ROOT, load_model  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]

GOLD_DEV = ROOT / "data/processed/gold/gold_dev.csv"
TFIDF_PATH = ROOT / "models/baseline/tfidf_lr.joblib"
OUT = ROOT / "results/explainability/shap_compare"


MASK = "__MASKED__"  # SHAP needs a non-empty mask token; we delete it before the model sees the text


def normalise(texts):
    # Drop masked words entirely and collapse the leftover spaces.
    return [" ".join(w for w in str(t).split() if w != MASK) for t in texts]


def make_tfidf_fn(pipeline):
    def f(texts):
        return pipeline.decision_function(normalise(texts))
    return f


def make_tiroberta_fn(model, tokenizer, device, batch_size=64):
    @torch.no_grad()
    def f(texts):
        texts = normalise(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=MAX_LENGTH,
                            padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).logits.float()
            out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        return np.concatenate(out)
    return f


def run_shap(f, texts, max_evals, label):
    masker = shap.maskers.Text(r"\s+", mask_token=MASK, collapse_mask_token=True)
    explainer = shap.Explainer(f, masker, algorithm="partition")
    start = time.time()
    values, words, base, fx = [], [], [], []
    f_empty = float(f([""])[0])
    for i, t in enumerate(texts, start=1):
        if len(t.split()) == 1:
            # SHAP's word clustering needs >= 2 words; for one word the value is exact.
            values.append(np.array([float(f([t])[0]) - f_empty]))
            words.append([t])
            base.append(f_empty)
        else:
            sv = explainer([t], max_evals=max_evals, silent=True)
            values.append(np.asarray(sv.values[0], dtype=float))
            words.append([w.strip() for w in sv.data[0]])
            base.append(float(np.ravel(sv.base_values)[0]))
        if i % 100 == 0 or i == len(texts):
            print(f"  [{label}] {i}/{len(texts)} texts ({time.time() - start:.0f}s)", flush=True)
    fx = f(texts)
    return values, words, np.array(base), np.asarray(fx)


def top_k(v, k=3):
    v = np.nan_to_num(np.abs(v), nan=-1)
    return set(np.argsort(-v)[:k])


def safe_spearman(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return spearmanr(a[m], b[m]).statistic


def main():
    parser = argparse.ArgumentParser(description="SHAP for TF-IDF and TiRoBERTa + comparison with IG.")
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-count", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(GOLD_DEV, sep=";", encoding="utf-8-sig")
    if args.limit:
        data = data.head(args.limit)
    texts = normalise(data["text"])

    f_tfidf = make_tfidf_fn(joblib.load(TFIDF_PATH))
    model, tokenizer, device = load_model(args.run)
    f_tiro = make_tiroberta_fn(model, tokenizer, device)

    v_tf, w_tf, b_tf, fx_tf = run_shap(f_tfidf, texts, args.max_evals, "tfidf")
    v_tr, w_tr, b_tr, fx_tr = run_shap(f_tiro, texts, args.max_evals, "tiroberta")

    ig_path = ROOT / "results/explainability" / f"ig_{args.run}" / "words.csv"
    ig = pd.read_csv(ig_path, encoding="utf-8-sig") if ig_path.exists() else None

    word_rows, text_rows = [], []
    for k, r in enumerate(data.itertuples()):
        if w_tf[k] != w_tr[k]:
            raise ValueError(f"Word split differs between models for test_row {r.test_row}")
        words = w_tf[k]
        ig_vals = np.full(len(words), np.nan)
        if ig is not None:
            g = ig[ig.test_row == r.test_row].sort_values("word_index")
            if g["word"].tolist() == words:
                ig_vals = g["attribution"].to_numpy(dtype=float)
        for j, w in enumerate(words):
            word_rows.append({"test_row": r.test_row, "word_index": j, "word": w,
                              "shap_tfidf": v_tf[k][j], "shap_tiroberta": v_tr[k][j], "ig_tiroberta": ig_vals[j]})
        text_rows.append({
            "test_row": r.test_row, "true_label": r.label, "n_words": len(words),
            "pred_tfidf": int(fx_tf[k] > 0), "pred_tiroberta": int(fx_tr[k] > 0),
            "logodds_tfidf": fx_tf[k], "logodds_tiroberta": fx_tr[k],
            "additivity_err_tfidf": abs(v_tf[k].sum() - (fx_tf[k] - b_tf[k])),
            "additivity_err_tiroberta": abs(v_tr[k].sum() - (fx_tr[k] - b_tr[k])),
            "spearman_tfidf_vs_tiroberta": safe_spearman(v_tf[k], v_tr[k]),
            "spearman_ig_vs_shap_tiroberta": safe_spearman(ig_vals, v_tr[k]),
            "top3_overlap_tfidf_vs_tiroberta": len(top_k(v_tf[k]) & top_k(v_tr[k])) / min(3, len(words)),
            "top3_overlap_ig_vs_shap_tiroberta": (len(top_k(ig_vals) & top_k(v_tr[k])) / min(3, len(words))
                                                  if not np.isnan(ig_vals).all() else np.nan),
            "top1_same_tfidf_vs_tiroberta": int(np.argmax(np.abs(v_tf[k])) == np.argmax(np.abs(v_tr[k]))),
        })

    words_df, texts_df = pd.DataFrame(word_rows), pd.DataFrame(text_rows)
    texts_df["models_disagree"] = (texts_df.pred_tfidf != texts_df.pred_tiroberta).astype(int)
    words_df.to_csv(OUT / "words.csv", index=False, encoding="utf-8-sig")
    texts_df.to_csv(OUT / "texts.csv", index=False, encoding="utf-8-sig")

    # Global: mean attribution per word type (summed within a text first).
    cols = ["shap_tfidf", "shap_tiroberta", "ig_tiroberta"]
    per_text = words_df.groupby(["word", "test_row"])[cols].sum(min_count=1).reset_index()
    g = per_text.groupby("word").agg(n_texts=("test_row", "count"), **{f"mean_{c}": (c, "mean") for c in cols})
    g = g[g.n_texts >= args.min_count].reset_index()
    g.to_csv(OUT / "global_words.csv", index=False, encoding="utf-8-sig")

    def overlap(a, b, n=15, positive=True):
        ka = set(g.nlargest(n, a).word) if positive else set(g.nsmallest(n, a).word)
        kb = set(g.nlargest(n, b).word) if positive else set(g.nsmallest(n, b).word)
        return len(ka & kb) / n

    agree, disagree = texts_df[texts_df.models_disagree == 0], texts_df[texts_df.models_disagree == 1]
    summary = {
        "n_texts": len(texts_df), "max_evals": args.max_evals, "global_word_types": len(g),
        "median_additivity_err": {"tfidf": float(texts_df.additivity_err_tfidf.median()),
                                  "tiroberta": float(texts_df.additivity_err_tiroberta.median())},
        "prediction_disagreement_rate": float(texts_df.models_disagree.mean()),
        "per_text_median_spearman": {
            "tfidf_vs_tiroberta (SHAP)": float(texts_df.spearman_tfidf_vs_tiroberta.median()),
            "tfidf_vs_tiroberta, models agree": float(agree.spearman_tfidf_vs_tiroberta.median()),
            "tfidf_vs_tiroberta, models disagree": float(disagree.spearman_tfidf_vs_tiroberta.median()),
            "ig_vs_shap (TiRoBERTa)": float(texts_df.spearman_ig_vs_shap_tiroberta.median()),
        },
        "mean_top3_overlap": {
            "tfidf_vs_tiroberta (SHAP)": float(texts_df.top3_overlap_tfidf_vs_tiroberta.mean()),
            "ig_vs_shap (TiRoBERTa)": float(texts_df.top3_overlap_ig_vs_shap_tiroberta.mean()),
        },
        "top1_word_same_tfidf_vs_tiroberta": float(texts_df.top1_same_tfidf_vs_tiroberta.mean()),
        "global_spearman_word_means": {
            "tfidf_vs_tiroberta (SHAP)": float(spearmanr(g.mean_shap_tfidf, g.mean_shap_tiroberta).statistic),
            "ig_vs_shap (TiRoBERTa)": float(spearmanr(g.mean_ig_tiroberta, g.mean_shap_tiroberta, nan_policy="omit").statistic),
        },
        "top15_overlap_tfidf_vs_tiroberta": {"positive": overlap("mean_shap_tfidf", "mean_shap_tiroberta"),
                                             "negative": overlap("mean_shap_tfidf", "mean_shap_tiroberta", positive=False)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # Figure: each dot = a word type; x = TF-IDF, y = TiRoBERTa mean SHAP.
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8)
    ax.scatter(g.mean_shap_tfidf, g.mean_shap_tiroberta, s=12 + 2 * g.n_texts, alpha=0.5, color="#2471a3")
    label = pd.concat([g.nlargest(8, "mean_shap_tiroberta"), g.nsmallest(8, "mean_shap_tiroberta"),
                       g.nlargest(5, "mean_shap_tfidf"), g.nsmallest(5, "mean_shap_tfidf")]).drop_duplicates("word")
    for r in label.itertuples():
        ax.annotate(r.word, (r.mean_shap_tfidf, r.mean_shap_tiroberta), fontsize=9, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("TF-IDF: mean SHAP (log-odds)")
    ax.set_ylabel("TiRoBERTa: mean SHAP (log-odds)")
    ax.set_title(f"Do the two models rely on the same words?  (gold-dev, words in ≥ {args.min_count} texts)\n"
                 f"Spearman ρ = {summary['global_spearman_word_means']['tfidf_vs_tiroberta (SHAP)']:.2f}")
    fig.tight_layout(); fig.savefig(OUT / "global_scatter.png", dpi=150); plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
