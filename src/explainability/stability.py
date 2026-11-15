"""
Stability of explanations under small, meaning-preserving edits typical of Tigrinya
social-media text.

Edits (word positions are kept, so explanations can be compared word by word):
    spelling     swap the homophone letter series ጸ <-> ፀ in every word (e.g. ቀጽሎ -> ቀፅሎ)
    punctuation  append " !" at the end (the appended token is ignored when comparing)
    elongation   repeat the last letter of the last word twice (ቀጽሎ -> ቀጽሎሎሎ)

For each model / method we compare the explanation of the original and the edited text:
    flip rate          share of texts whose predicted class changes
    Spearman ρ         rank correlation of word attributions (original words)
    top-1 same         is the most important word unchanged?
    top-3 overlap      overlap of the 3 most important words
Methods: SHAP (TF-IDF, TiRoBERTa) and IG (TiRoBERTa).

    python src/explainability/stability.py              # 250 texts per edit
    python src/explainability/stability.py --n 20       # quick test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from captum.attr import LayerIntegratedGradients

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ig_tiroberta import explain_text, make_forward  # noqa: E402
from shap_compare import TFIDF_PATH, make_tfidf_fn, make_tiroberta_fn, run_shap, safe_spearman, top_k  # noqa: E402
from transformer_utils import DEFAULT_RUN, ROOT, load_model  # noqa: E402

GOLD_DEV = ROOT / "data/processed/gold/gold_dev.csv"
OUT = ROOT / "results/explainability/stability"

TSA = "ጸጹጺጻጼጽጾ"  # U+1338..U+133E
TZA = "ፀፁፂፃፄፅፆ"  # U+1340..U+1346
SWAP = str.maketrans(TSA + TZA, TZA + TSA)


def edit_spelling(text):
    return text.translate(SWAP)


def edit_punctuation(text):
    return text + " !"


def edit_elongation(text):
    words = text.split()
    words[-1] = words[-1] + words[-1][-1] * 2
    return " ".join(words)


EDITS = {
    "spelling": (edit_spelling, lambda t: any(c in t for c in TSA + TZA)),
    "punctuation": (edit_punctuation, lambda t: True),
    "elongation": (edit_elongation, lambda t: True),
}


def compare(orig, new, n_words):
    orig, new = np.asarray(orig[:n_words], float), np.asarray(new[:n_words], float)
    return {
        "spearman": safe_spearman(orig, new),
        "top1_same": float(np.nanargmax(np.abs(orig)) == np.nanargmax(np.abs(new))),
        "top3_overlap": len(top_k(orig) & top_k(new)) / min(3, n_words),
    }


def main():
    parser = argparse.ArgumentParser(description="Stability of SHAP / IG explanations under small edits.")
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--n", type=int, default=250, help="Texts per edit.")
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(GOLD_DEV, sep=";", encoding="utf-8-sig")
    data["text"] = data["text"].map(lambda t: " ".join(str(t).split()))
    data = data[data.text.str.split().str.len() >= 3]

    f_tfidf = make_tfidf_fn(joblib.load(TFIDF_PATH))
    model, tokenizer, device = load_model(args.run)
    f_tiro = make_tiroberta_fn(model, tokenizer, device)
    forward = make_forward(model)
    lig = LayerIntegratedGradients(forward, model.get_input_embeddings())

    def ig_values(texts):
        return [explain_text(t, lig, forward, tokenizer, device, 50)[2] for t in texts]

    rows = []
    for edit, (fn, eligible) in EDITS.items():
        sample = data[data.text.map(eligible)]
        sample = sample.sample(n=min(args.n, len(sample)), random_state=args.seed)
        orig, new = sample.text.tolist(), [fn(t) for t in sample.text]
        n_words = [len(t.split()) for t in orig]
        print(f"\n[{edit}] {len(orig)} texts, e.g.  {orig[0]}  ->  {new[0]}", flush=True)

        explanations = {
            ("TF-IDF", "SHAP"): (run_shap(f_tfidf, orig, args.max_evals, f"{edit}/tfidf orig"),
                                 run_shap(f_tfidf, new, args.max_evals, f"{edit}/tfidf edit")),
            ("TiRoBERTa", "SHAP"): (run_shap(f_tiro, orig, args.max_evals, f"{edit}/tiro orig"),
                                    run_shap(f_tiro, new, args.max_evals, f"{edit}/tiro edit")),
        }
        ig_orig, ig_new = ig_values(orig), ig_values(new)
        z_tiro_orig, z_tiro_new = f_tiro(orig), f_tiro(new)

        for i, row in enumerate(sample.itertuples()):
            for (mdl, method), (o, e) in explanations.items():
                z_o, z_e = o[3][i], e[3][i]
                rows.append({"edit": edit, "test_row": row.test_row, "model": mdl, "method": method,
                             "flip": int((z_o > 0) != (z_e > 0)),
                             **compare(o[0][i], e[0][i], n_words[i])})
            rows.append({"edit": edit, "test_row": row.test_row, "model": "TiRoBERTa", "method": "IG",
                         "flip": int((z_tiro_orig[i] > 0) != (z_tiro_new[i] > 0)),
                         **compare(ig_orig[i], ig_new[i], n_words[i])})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_text.csv", index=False)
    summary = (df.groupby(["edit", "model", "method"])
                 .agg(n=("flip", "size"), flip_rate=("flip", "mean"), median_spearman=("spearman", "median"),
                      top1_same=("top1_same", "mean"), top3_overlap=("top3_overlap", "mean"))
                 .reset_index())
    summary.round(3).to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nSaved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
